// Port of dcgrid/fluid_simulation_dcgrid.cu
import { createPipelines, Runner, storageLayoutEntries, wg1d } from "./gpu";
import { Criterion, PARAMS_SIZE, SCENES, type GridTables, type SimParams, type WeatherSettings } from "./params";
import { LightVolume, pipelineLayoutFor, type FluidSimulation, type RenderLayouts } from "./simulation";
import common from "./shaders/common.wgsl?raw";
import dcgridAtomic from "./shaders/dcgrid_atomic.wgsl?raw";
import dcgridCommon from "./shaders/dcgrid_common.wgsl?raw";
import dcgrid from "./shaders/dcgrid.wgsl?raw";
import raymarch from "./shaders/raymarch.wgsl?raw";
import weatherCode from "./shaders/weather.wgsl?raw";
import { buildSurface, mipmapCells2d, S_FIELDS } from "./weather";

const BW = 4;
const BV = 64;
const AV = 216;
const NOT_FOUND = 0xffffffff;
const MAX_LEVELS = 8;

const iDivUp = (a: number, b: number) => Math.ceil(a / b);

const PLAIN_ENTRY_POINTS = [
  "init_apron_indices",
  "activate_level",
  "refresh_apron_indices",
  "advect_velocity",
  "advect_density",
  "calc_divergence",
  "apply_pressure",
  "jacobi",
  "prolongate",
  "accumulate",
  "calc_subblock_scores",
  "accumulate_subblock_scores",
  "propagate_values",
  "fill_hash",
  "calc_vorticity",
  // weather.wgsl
  "apply_emission",
  "apply_buoyancy",
  "apply_vorticity",
  "advect_quantities",
  "calc_precipitation_transport",
  "apply_precipitation_transport",
  "apply_state_transitions",
  "gather_slice",
  "surface_advect",
  "surface_flush",
  "surface_diffuse",
  "surface_state",
  "surface_mip",
  "render",
  "light_density",
  "light_volume",
  "block_extinction",
  "block_extinction_apron",
  "block_extinction_up",
];
const ATOMIC_ENTRY_POINTS = ["refine_subblocks", "refill_hash_table", "move_blocks"];

/**
 * Indices in [start, start + count) whose score passes `valid`, the best `k` of them in order
 * (ascending or descending). Uses quickselect like std::nth_element before sorting the k best.
 */
function selectBest(
  scores: Float32Array,
  start: number,
  count: number,
  k: number,
  valid: (s: number) => boolean,
  ascending: boolean,
): Uint32Array {
  let idx = new Uint32Array(count);
  let n = 0;
  for (let i = start; i < start + count; i++) if (valid(scores[i])) idx[n++] = i;
  idx = idx.subarray(0, n);
  const key = ascending ? (i: number) => scores[i] : (i: number) => -scores[i];
  if (n > k) {
    // Quickselect: move the k smallest keys to the front
    let lo = 0;
    let hi = n - 1;
    while (lo < hi) {
      const pivot = key(idx[(lo + hi) >> 1]);
      let i = lo;
      let j = hi;
      while (i <= j) {
        while (key(idx[i]) < pivot) i++;
        while (key(idx[j]) > pivot) j--;
        if (i <= j) {
          const t = idx[i];
          idx[i] = idx[j];
          idx[j] = t;
          i++;
          j--;
        }
      }
      if (k - 1 <= j) hi = j;
      else if (k - 1 >= i) lo = i;
      else break;
    }
    idx = idx.subarray(0, k);
  }
  return idx.sort((a, b) => key(a) - key(b));
}

type Phase = "move" | "refine";

interface ScoreSnapshot {
  subblockScores: Float32Array;
  blockScores: Float32Array;
  loads: number[];
}

interface PendingScores {
  generation: number;
  staging: GPUBuffer;
  result: ScoreSnapshot | null;
  done: Promise<void> | null;
}



export class DCGridSimulation implements FluidSimulation {
  readonly name = "DCGrid (adaptive)";
  readonly tables: GridTables;
  readonly paramsBuffer: GPUBuffer;
  private runner: Runner;
  private pipelines!: Record<string, GPUComputePipeline>;
  private bindGroup!: GPUBindGroup;

  private M: number;
  private levels: number;
  private sparseLevels: number;
  private fullBlocksLevel: number[] = [];
  private maxNumBlocksLevel: number[] = [];
  private levelOffsets: number[] = [];
  private blockLoads: number[] = [];
  private moveLimit: number[] = [];
  private size: [number, number, number];

  private cellData: GPUBuffer;
  private apron: GPUBuffer;
  private blockPos: GPUBuffer;
  private links: GPUBuffer;
  private hash: GPUBuffer;
  private meta: GPUBuffer;
  private scores: GPUBuffer;
  private work: GPUBuffer;
  private surface: GPUBuffer;
  private weather?: WeatherSettings;
  private mip2: number;

  private lastMoved = 0;
  private lastRefined = 0;
  private phase: Phase = "move";
  private pending: PendingScores | null = null;
  private generation = 0;

  private constructor(private device: GPUDevice, private params: SimParams, maxNumBlocks: number) {
    this.runner = new Runner(device);
    const size: [number, number, number] = [params.gx, params.gy, params.gz];
    this.size = size;
    const minDim = Math.min(...size);

    let cellSize = 2;
    let levels = 1;
    while (size.every((s) => s % cellSize === 0) && cellSize * BW <= minDim) {
      levels++;
      cellSize *= 2;
    }
    if (levels > MAX_LEVELS) throw new Error(`Too many levels (${levels})`);
    this.levels = levels;

    for (let level = 0, cs = 1; level < levels; level++, cs *= 2)
      this.fullBlocksLevel[level] = size.map((s) => iDivUp(s, cs * BW)).reduce((a, b) => a * b, 1);

    if (maxNumBlocks < this.fullBlocksLevel[levels - 1])
      throw new Error(`Too few blocks to fill lowest resolution (${maxNumBlocks} / ${this.fullBlocksLevel[levels - 1]}).`);

    this.maxNumBlocksLevel[levels - 1] = this.fullBlocksLevel[levels - 1];
    let blocksLeft = maxNumBlocks - this.maxNumBlocksLevel[levels - 1];
    for (let level = levels - 2; level >= 0; level--) {
      this.maxNumBlocksLevel[level] = Math.min(Math.floor(blocksLeft / (level + 1)), this.fullBlocksLevel[level]);
      blocksLeft -= this.maxNumBlocksLevel[level];
    }
    if (this.maxNumBlocksLevel[0] === 0) throw new Error("Too few blocks to reach highest resolution.");

    // Only allocate the blocks the levels can use
    this.M = this.maxNumBlocksLevel.reduce((a, b) => a + b, 0);
    this.levelOffsets[0] = 0;
    for (let level = 1; level < levels; level++)
      this.levelOffsets[level] = this.levelOffsets[level - 1] + this.maxNumBlocksLevel[level - 1];

    this.sparseLevels = 0;
    for (let level = 0; level < levels; level++)
      if (this.maxNumBlocksLevel[level] < this.fullBlocksLevel[level]) this.sparseLevels = level + 1;

    const hashTableSize = this.maxNumBlocksLevel.map((n) => 4 * n);
    const hashTableOffset = [0];
    for (let level = 1; level < levels; level++) hashTableOffset[level] = hashTableOffset[level - 1] + hashTableSize[level - 1];

    const pad = (a: number[]) => [...a, ...new Array(MAX_LEVELS - a.length).fill(0)];
    this.tables = {
      maxNumBlocks: this.M,
      levels,
      sparseLevels: this.sparseLevels,
      levelOffsets: pad(this.levelOffsets),
      maxNumBlocksLevel: pad(this.maxNumBlocksLevel),
      fullBlocksLevel: pad(this.fullBlocksLevel),
      hashTableSize: pad(hashTableSize),
      hashTableOffset: pad(hashTableOffset),
    };

    const M = this.M;
    const storage = (label: string, words: number) =>
      device.createBuffer({
        label,
        size: 4 * words,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
    this.paramsBuffer = device.createBuffer({ size: PARAMS_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.weather = SCENES[params.scene].weather;
    this.mip2 = mipmapCells2d(params.gx, params.gz);
    // 8 floats per cell, plus 6 weather fields in weather scenes
    this.cellData = storage("cellData", (this.weather ? 14 : 8) * M * BV);
    this.surface = storage("surface", this.weather ? S_FIELDS * this.mip2 : 4);
    this.apron = storage("apron", M * AV);
    this.blockPos = storage("blockPos", 4 * M);
    this.links = storage("links", 10 * M);
    this.hash = storage("hash", 8 * M);
    this.meta = storage("meta", 8 + M);
    this.scores = storage("scores", 9 * M);
    this.work = storage("work", 10 * M);
  }

  static async create(device: GPUDevice, params: SimParams, maxNumBlocks: number, layouts: RenderLayouts) {
    const sim = new DCGridSimulation(device, params, maxNumBlocks);
    await sim.build(layouts);
    return sim;
  }

  private async build(layouts: RenderLayouts) {
    const layout = this.device.createBindGroupLayout({ entries: storageLayoutEntries([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]) });
    const pipelineLayout = pipelineLayoutFor(this.device, layout, this.runner.argsLayout, layouts);
    this.light = new LightVolume(this.device, layouts, [this.params.gx, this.params.gy, this.params.gz]);
    const prefix = `const M: u32 = ${this.M}u;\nconst MIP2: u32 = ${this.mip2}u;\n${common}\n${dcgridCommon}\n`;
    const [plain, atomic] = await Promise.all([
      createPipelines(this.device, `${prefix}${dcgrid}\n${weatherCode}\n${raymarch}`, pipelineLayout, PLAIN_ENTRY_POINTS, "dcgrid"),
      createPipelines(this.device, `${prefix}${dcgridAtomic}`, pipelineLayout, ATOMIC_ENTRY_POINTS, "dcgrid_atomic"),
    ]);
    this.pipelines = { ...plain, ...atomic };
    const buffers = [this.paramsBuffer, this.cellData, this.apron, this.blockPos, this.links, this.hash, this.meta, this.scores, this.work, this.surface];
    this.bindGroup = this.device.createBindGroup({
      layout,
      entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
  }

  private run(name: string, workgroups: number | [number, number, number], args: number[] = []) {
    const wg: [number, number?, number?] = typeof workgroups === "number" ? wg1d(workgroups) : workgroups;
    this.runner.dispatch(this.pipelines[name], this.bindGroup, wg, args);
  }

  async reset() {
    this.light.dirty = true;
    this.generation++;
    this.pending = null;
    this.phase = "move";
    const M = this.M;
    const q = this.device.queue;
    q.writeBuffer(this.hash, 0, new Uint32Array(8 * M).fill(0xffffffff));
    const pos = new Int32Array(4 * M);
    for (let i = 0; i < M; i++) pos[4 * i + 3] = 255;
    q.writeBuffer(this.blockPos, 0, pos);
    const links = new Uint32Array(10 * M).fill(NOT_FOUND);
    links.fill(0, 9 * M); // flags
    q.writeBuffer(this.links, 0, links);

    this.blockLoads = this.maxNumBlocksLevel.map((max, l) => (max === this.fullBlocksLevel[l] ? max : 0));
    this.moveLimit = new Array(this.levels).fill(0);
    const meta = new Uint32Array(8 + M);
    this.blockLoads.forEach((n, l) => (meta[l] = n));
    for (let i = 0; i < M; i++) meta[8 + i] = i;
    q.writeBuffer(this.meta, 0, meta);

    this.runner.clear(this.cellData);
    this.runner.clear(this.apron);
    if (this.weather)
      q.writeBuffer(this.surface, 0, buildSurface(this.weather, this.params.gx, this.params.gz, this.params.gz));
    this.runner.submit();
    await this.init();
  }

  private async init() {
    this.run("init_apron_indices", iDivUp(this.M, 64));
    // Allocate fully allocatable levels in ordered fashion
    for (let level = this.sparseLevels; level < this.levels; level++) {
      const extent = BW << level;
      const r = this.size.map((s) => iDivUp(iDivUp(s, extent), 4)) as [number, number, number];
      this.run("activate_level", r, [level]);
    }
    this.runner.submit();
    for (let i = 0; i < 5; i++) await this.adaptTopologySync();
  }

  /** Averages fine cells into the coarse cells of refined subblocks; velocity or a scalar field offset. */
  private accumulate(field: "velocity" | number) {
    for (let level = 0; level < this.levels - 1; level++)
      this.run(
        "accumulate",
        iDivUp(this.maxNumBlocksLevel[level] * 8, 64),
        field === "velocity" ? [level, 0, 0] : [level, 1, field],
      );
  }

  private advectVelocity() {
    this.run("advect_velocity", this.M);
    const NC = this.M * BV;
    this.runner.copy(this.cellData, 5 * NC * 4, this.cellData_tmp(), 0, 12 * NC);
    this.runner.copy(this.cellData_tmp(), 0, this.cellData, NC * 4, 12 * NC);
    this.accumulate("velocity");
  }

  private advectDensity() {
    this.run("advect_density", this.M);
    const NC = this.M * BV;
    this.runner.copy(this.cellData, 5 * NC * 4, this.cellData_tmp(), 0, 4 * NC);
    this.runner.copy(this.cellData_tmp(), 0, this.cellData, 0, 4 * NC);
    this.accumulate(0);
  }

  // copyBufferToBuffer cannot copy within one buffer, so stage through a scratch buffer
  private scratch: GPUBuffer | null = null;
  private cellData_tmp() {
    if (!this.scratch)
      this.scratch = this.device.createBuffer({
        size: 12 * this.M * BV,
        usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
    return this.scratch;
  }

  private project() {
    this.run("calc_divergence", this.M);
    this.accumulate(5 * this.M * BV); // divergence
    const top = this.levels - 1;
    for (let i = 0; i < 5; i++) {
      this.run("jacobi", this.maxNumBlocksLevel[top], [top, 0]);
      this.run("jacobi", this.maxNumBlocksLevel[top], [top, 1]);
    }
    for (let level = this.levels - 2; level >= 0; level--) {
      this.run("prolongate", this.maxNumBlocksLevel[level], [level]);
      for (let i = 0; i < 5; i++) {
        this.run("jacobi", this.maxNumBlocksLevel[level], [level, 0]);
        this.run("jacobi", this.maxNumBlocksLevel[level], [level, 1]);
      }
    }
    this.run("apply_pressure", this.M);
    this.accumulate("velocity");
  }

  // ------------------------------------------------------------ adaptation
  //
  // The CUDA version reads scores back and sorts them on the CPU twice per step (moveBlocks, then
  // refineSubblocks), blocking the GPU each time. Here the readback is asynchronous: scores are
  // requested in one step and applied in a later one. This stays valid because only the
  // adaptation changes the grid topology and at most one readback is in flight, so the scores
  // always describe the current topology (their values may be a few steps old). Moves and
  // refinements alternate.

  /** Records score kernels and a copy of the scores and block loads into a staging buffer. */
  private requestScores(): PendingScores {
    const M = this.M;
    if (this.criterion() === Criterion.Vorticity) this.run("calc_vorticity", M);
    this.run("calc_subblock_scores", iDivUp(8 * M, 64));
    this.run("accumulate_subblock_scores", iDivUp(M, 64));
    const staging = this.device.createBuffer({ size: 4 * (9 * M + 8), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.runner.copy(this.scores, 0, staging, 0, 4 * 9 * M);
    this.runner.copy(this.meta, 0, staging, 4 * 9 * M, 32);
    return { generation: this.generation, staging, result: null, done: null };
  }

  /** Starts mapping the staging buffer; call after the request was submitted. */
  private startRead(p: PendingScores) {
    const M = this.M;
    p.done = p.staging
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        if (p.generation === this.generation) {
          const data = p.staging.getMappedRange();
          const scores = new Float32Array(data.slice(0, 4 * 9 * M));
          const loads = new Uint32Array(data.slice(4 * 9 * M, 4 * 9 * M + 32));
          p.result = {
            subblockScores: scores.subarray(0, 8 * M),
            blockScores: scores.subarray(8 * M, 9 * M),
            loads: Array.from(loads.slice(0, this.levels)),
          };
        }
        p.staging.unmap();
      })
      .catch(() => {})
      .finally(() => p.staging.destroy());
  }

  private criterion(): Criterion {
    return this.params.criterion;
  }

  /** Records the topology update for a score snapshot; returns the number of touched blocks. */
  private applyScores(phase: Phase, scores: ScoreSnapshot) {
    this.blockLoads = scores.loads;
    this.runner.clear(this.links, 4 * 9 * this.M, 4 * this.M); // block flags
    let touched: number;
    if (phase === "move") {
      touched = this.moveBlocks(scores);
      this.lastMoved = touched;
      if (touched > 0) {
        this.run("fill_hash", iDivUp(8 * this.M, 64));
        this.run("refill_hash_table", iDivUp(this.M, 64));
      }
    } else {
      touched = this.refineSubblocks(scores);
      this.lastRefined = touched;
    }
    if (touched > 0) {
      this.run("refresh_apron_indices", this.M);
      for (let level = this.levels - 2; level >= 0; level--) this.run("propagate_values", touched, [level, touched]);
    }
  }

  /** Non-blocking adaptation for one simulation step. */
  private adaptTopology() {
    if (this.pending?.result) {
      this.applyScores(this.phase, this.pending.result);
      this.phase = this.phase === "move" ? "refine" : "move";
      this.pending = null;
    }
    if (!this.pending) this.pending = this.requestScores();
  }

  /** Blocking adaptation used while initializing. */
  private async adaptTopologySync() {
    for (const phase of ["move", "refine"] as const) {
      const p = this.requestScores();
      this.runner.submit();
      this.startRead(p);
      await p.done;
      if (p.result) this.applyScores(phase, p.result);
    }
    this.runner.submit();
  }

  private moveBlocks({ subblockScores, blockScores }: ScoreSnapshot): number {
    const M = this.M;
    const moveList: number[] = [];
    const destList: number[] = [];
    for (let level = 0; level < this.levels - 1; level++) {
      // Determine max blocks to move
      const d0 = this.maxNumBlocksLevel[level];
      const d1 = 8 * this.maxNumBlocksLevel[level + 1];
      let l = Math.min(d0, d1, this.blockLoads[level], this.fullBlocksLevel[level] - this.blockLoads[level]);
      if (this.moveLimit[level] > 0) l = Math.min(l, this.moveLimit[level]);
      if (l <= 0) continue;

      // l lowest scoring blocks (negative scores never move)
      const moveCandidates = selectBest(blockScores, this.levelOffsets[level], d0, l, (s) => s >= 0, true);
      // l highest scoring parent subblocks
      const destCandidates = selectBest(subblockScores, 8 * this.levelOffsets[level + 1], d1, l, (s) => s >= 0, false);

      let matches = 0;
      const n = Math.min(l, moveCandidates.length, destCandidates.length);
      while (
        matches < n &&
        blockScores[moveCandidates[matches]] >= 0 &&
        blockScores[moveCandidates[matches]] < subblockScores[destCandidates[matches]]
      ) {
        // Prevent the block containing the destination subblock from being moved
        blockScores[Math.floor(destCandidates[matches] / 8)] = -Infinity;
        moveList.push(moveCandidates[matches]);
        destList.push(destCandidates[matches]);
        matches++;
      }
      // Adjust move limit, keep some slack
      this.moveLimit[level] = Math.floor(matches * 1.2);
    }

    if (moveList.length > 0) {
      const q = this.device.queue;
      q.writeBuffer(this.work, 0, new Uint32Array(moveList));
      q.writeBuffer(this.work, 4 * M, new Uint32Array(destList));
      q.writeBuffer(this.work, 4 * 9 * M, new Uint32Array(moveList));
      this.run("move_blocks", iDivUp(moveList.length, 64), [moveList.length]);
    }
    return moveList.length;
  }

  private refineSubblocks({ subblockScores }: ScoreSnapshot): number {
    const toRefine: number[] = [];
    for (let level = 1; level < this.levels; level++) {
      const refineLimit = Math.max(
        0,
        Math.min(
          this.maxNumBlocksLevel[level - 1] - this.blockLoads[level - 1],
          8 * this.blockLoads[level] - this.blockLoads[level - 1],
        ),
      );
      if (refineLimit === 0) continue;

      const start = 8 * this.levelOffsets[level];
      const candidates = selectBest(subblockScores, start, 8 * this.maxNumBlocksLevel[level], refineLimit, (s) => s > 1e-4, false);
      for (const c of candidates) toRefine.push(c);
    }

    if (toRefine.length > 0) {
      this.device.queue.writeBuffer(this.work, 4 * this.M, new Uint32Array(toRefine));
      this.run("refine_subblocks", iDivUp(toRefine.length, 64), [toRefine.length, 0]);
    }
    return toRefine.length;
  }

  async step() {
    this.light.dirty = true;
    if (this.weather) this.weatherStep();
    else {
      this.advectVelocity();
      this.adaptTopology();
      this.project();
      this.advectDensity();
    }
    this.runner.submit();
    const p = this.pending;
    if (p && !p.done) this.startRead(p);
    await this.device.queue.onSubmittedWorkDone();
  }

  private light!: LightVolume;

  invalidateLight() {
    this.light.dirty = true;
  }

  /** Simulation::updateSimulation of the weather code (before smoke-only stripping). */
  private weatherStep() {
    const M = this.M;
    const NC = M * BV;
    const W0 = 8 * NC;
    this.run("apply_emission", M);
    this.advectVelocity();
    this.run("apply_buoyancy", M);
    if (this.params.vortConfinement > 0) {
      this.run("calc_vorticity", M);
      this.run("apply_vorticity", M);
      this.accumulate("velocity");
    }
    this.adaptTopology();
    this.project();

    // Advect temperature, vapor, cloud (3 fields), then ice and ash (2 fields) through the temporaries
    for (const [first, count] of [
      [0, 3],
      [3, 2],
    ]) {
      this.run("advect_quantities", M, [first, count]);
      this.runner.copy(this.cellData, 5 * NC * 4, this.cellData_tmp(), 0, 4 * count * NC);
      this.runner.copy(this.cellData_tmp(), 0, this.cellData, (W0 + first * NC) * 4, 4 * count * NC);
    }
    for (let f = 0; f < 5; f++) this.accumulate(W0 + f * NC);

    this.run("calc_precipitation_transport", M);
    this.run("apply_precipitation_transport", M);
    this.accumulate(W0 + 5 * NC);
    this.run("apply_state_transitions", M);

    // Terrain::update
    const [gx, , gz] = this.size;
    const wg2: [number, number, number] = [iDivUp(gx, 8), iDivUp(gz, 8), 1];
    this.run("gather_slice", wg2);
    this.run("surface_advect", wg2);
    this.run("surface_flush", wg2);
    this.run("surface_diffuse", wg2);
    this.run("surface_flush", wg2);
    this.run("surface_state", wg2);
    for (let level = 1; level < this.levels; level++)
      this.run("surface_mip", [iDivUp(gx >> level, 8), iDivUp(gz >> level, 8), 1], [level]);
  }

  /** Extinction bounds for empty-space skipping in the raymarch (see dcgrid.wgsl). */
  private prepareEmptySpace() {
    this.run("block_extinction", this.M);
    this.run("block_extinction_apron", Math.ceil(this.M / 64));
    for (let level = 1; level < this.levels; level++)
      this.run("block_extinction_up", Math.ceil(this.maxNumBlocksLevel[level] / 64), [level]);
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
    const lines = [
      `Domain: ${this.size.join("×")} (finest level)`,
      `Blocks: ${this.M.toLocaleString()} (${((this.M * BV) / 1e6).toFixed(2)}M cells)`,
      `Last moved / refined: ${this.lastMoved} / ${this.lastRefined} blocks`,
    ];
    for (let l = 0; l < this.levels; l++)
      lines.push(`L${l} (${1 << l}×): ${this.blockLoads[l]?.toLocaleString() ?? 0} / ${this.maxNumBlocksLevel[l].toLocaleString()} blocks`);
    return lines;
  }

  destroy() {
    [this.cellData, this.apron, this.blockPos, this.links, this.hash, this.meta, this.scores, this.work, this.paramsBuffer, this.runner.argsBuffer].forEach((b) =>
      b.destroy(),
    );
    this.light.destroy();
    this.scratch?.destroy();
    this.surface.destroy();
  }
}
