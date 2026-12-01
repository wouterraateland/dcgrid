// Port of uniformgrid/fluid_simulation_uniform.cu
import { createPipelines, Runner, storageLayoutEntries } from "./gpu";
import { PARAMS_SIZE, type SimParams } from "./params";
import { LightVolume, pipelineLayoutFor, type FluidSimulation, type RenderLayouts } from "./simulation";
import common from "./shaders/common.wgsl?raw";
import raymarch from "./shaders/raymarch.wgsl?raw";
import uniform from "./shaders/uniform.wgsl?raw";

function mipmapCells(w: number, h: number, d: number) {
  let n = 0;
  for (let s = 1; w % s === 0 && h % s === 0 && d % s === 0; s *= 2) n += (w * h * d) / (s * s * s);
  return n;
}

const ENTRY_POINTS = [
  "set_fluidity",
  "advect_velocity",
  "advect_density",
  "calc_divergence",
  "restrict_divergence",
  "jacobi",
  "prolongate",
  "apply_pressure",
  "render",
  "light_density",
  "light_volume",
  "brick_extinction",
  "superbrick_extinction",
];

export class UniformGridSimulation implements FluidSimulation {
  readonly name = "Uniform grid";
  readonly paramsBuffer: GPUBuffer;
  private buffers: GPUBuffer[] = [];
  private bindGroup!: GPUBindGroup;
  private pipelines!: Record<string, GPUComputePipeline>;
  private runner: Runner;
  private numCells: number;
  private numMipCells: number;
  private mipmapLevels: number;
  private gx: number;
  private gy: number;
  private gz: number;

  private constructor(private device: GPUDevice, private params: SimParams) {
    this.runner = new Runner(device);
    this.gx = params.gx;
    this.gy = params.gy;
    this.gz = params.gz;
    this.numCells = this.gx * this.gy * this.gz;
    this.numMipCells = mipmapCells(this.gx, this.gy, this.gz);

    const minDim = Math.min(this.gx, this.gy, this.gz);
    let cellSize = 2;
    this.mipmapLevels = 1;
    while (this.gx % cellSize === 0 && this.gy % cellSize === 0 && this.gz % cellSize === 0 && cellSize * 4 <= minDim) {
      this.mipmapLevels++;
      cellSize *= 2;
    }

    this.paramsBuffer = device.createBuffer({ size: PARAMS_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const sizes = [
      this.numCells, // density
      3 * this.numCells, // velocity
      this.numMipCells, // fluidity
      this.numMipCells, // pressure
      Math.max(3 * this.numCells, 2 * this.numMipCells), // temporary
    ];
    this.buffers = sizes.map((n, i) =>
      device.createBuffer({
        label: ["density", "velocity", "fluidity", "pressure", "temporary"][i],
        size: 4 * n,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      }),
    );
  }

  static async create(device: GPUDevice, params: SimParams, layouts: RenderLayouts) {
    const sim = new UniformGridSimulation(device, params);
    await sim.build(layouts);
    return sim;
  }

  private async build(layouts: RenderLayouts) {
    const layout = this.device.createBindGroupLayout({ entries: storageLayoutEntries([0, 1, 2, 3, 4, 5]) });
    const pipelineLayout = pipelineLayoutFor(this.device, layout, this.runner.argsLayout, layouts);
    this.light = new LightVolume(this.device, layouts, [this.params.gx, this.params.gy, this.params.gz]);
    const code = `const N: u32 = ${this.numCells}u;\nconst MIP: u32 = ${this.numMipCells}u;\n${common}\n${uniform}\n${raymarch}`;
    this.pipelines = await createPipelines(this.device, code, pipelineLayout, ENTRY_POINTS, "uniform");
    this.bindGroup = this.device.createBindGroup({
      layout,
      entries: [this.paramsBuffer, ...this.buffers].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
  }

  private wg(level = 0): [number, number, number] {
    return [Math.ceil((this.gx >> level) / 8), Math.ceil((this.gy >> level) / 8), Math.ceil((this.gz >> level) / 4)];
  }

  private run(name: string, level = 0, args: number[] = [level]) {
    this.runner.dispatch(this.pipelines[name], this.bindGroup, this.wg(level), args);
  }

  async reset() {
    this.light.dirty = true;
    for (const b of this.buffers) this.runner.clear(b);
    this.adaptTopology();
    this.runner.submit();
  }

  private adaptTopology() {
    for (let level = 0; level < this.mipmapLevels; level++) this.run("set_fluidity", level);
  }

  private advectVelocity() {
    this.run("advect_velocity");
    this.runner.copy(this.buffers[4], 0, this.buffers[1], 0, 12 * this.numCells);
  }

  private project() {
    const top = this.mipmapLevels - 1;
    this.run("calc_divergence");
    for (let level = 1; level < this.mipmapLevels; level++) this.run("restrict_divergence", level);
    for (let i = 0; i < 2; i++) {
      this.run("jacobi", top, [top, 0]);
      this.run("jacobi", top, [top, 1]);
    }
    for (let level = this.mipmapLevels - 2; level >= 0; level--) {
      this.run("prolongate", level);
      this.run("jacobi", level, [level, 0]);
      this.run("jacobi", level, [level, 1]);
    }
    this.run("apply_pressure");
  }

  private advectDensity() {
    this.run("advect_density");
    this.runner.copy(this.buffers[4], 0, this.buffers[0], 0, 4 * this.numCells);
  }

  async step() {
    this.light.dirty = true;
    this.advectVelocity();
    this.adaptTopology();
    this.project();
    this.advectDensity();
    this.runner.submit();
    await this.device.queue.onSubmittedWorkDone();
  }

  private light!: LightVolume;

  invalidateLight() {
    this.light.dirty = true;
  }

  /** Extinction bounds per 8³ brick and per 4³ bricks for empty-space skipping (see uniform.wgsl). */
  private prepareEmptySpace() {
    const up = (a: number, b: number) => Math.ceil(a / b);
    const b = [up(this.gx, 8), up(this.gy, 8), up(this.gz, 8)];
    const dispatch = (name: string, n: number[]) =>
      this.runner.dispatch(this.pipelines[name], this.bindGroup, [up(n[0], 4), up(n[1], 4), up(n[2], 4)], []);
    dispatch("brick_extinction", b);
    dispatch("superbrick_extinction", b.map((x) => up(x, 4)));
  }

  render(out: GPUTextureView, width: number, height: number) {
    // The bounds depend on the simulation state, which only changes in steps (and steps invalidate light)
    if (this.light.dirty) this.prepareEmptySpace();
    this.light.update((entry, wg, args, group) =>
      this.runner.dispatch(this.pipelines[entry], this.bindGroup, wg, args, [group]),
    );
    const group = this.light.renderGroup(out);
    this.runner.dispatch(this.pipelines.render, this.bindGroup, [Math.ceil(width / 8), Math.ceil(height / 8)], [], [group]);
    this.runner.submit();
  }

  stats() {
    return [
      `Cells: ${this.gx}×${this.gy}×${this.gz} = ${(this.numCells / 1e6).toFixed(2)}M`,
      `Multigrid levels: ${this.mipmapLevels}`,
    ];
  }

  destroy() {
    this.buffers.forEach((b) => b.destroy());
    this.paramsBuffer.destroy();
    this.runner.argsBuffer.destroy();
    this.light.destroy();
  }
}
