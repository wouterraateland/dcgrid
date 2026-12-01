import type { GridTables, Vec3 } from "./params";

export interface RenderLayouts {
  /** Output image, light volume (sampled) and its sampler. */
  render: GPUBindGroupLayout;
  /** Light volume (storage), light density (sampled) and its sampler. */
  light: GPUBindGroupLayout;
  /** Light density (storage). */
  lightDensity: GPUBindGroupLayout;
}

export interface FluidSimulation {
  readonly name: string;
  /** Grid tables written into the params uniform (DCGrid only). */
  readonly tables?: GridTables;
  readonly paramsBuffer: GPUBuffer;
  reset(): Promise<void>;
  /** advectVelocity, adaptTopology, project, advectDensity (Simulation::updateSimulation). */
  step(): Promise<void>;
  /** Recompute the light volume before the next render. */
  invalidateLight(): void;
  render(out: GPUTextureView, width: number, height: number): void;
  stats(): string[];
  destroy(): void;
}

export function createRenderLayouts(device: GPUDevice): RenderLayouts {
  return {
    render: device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: "rgba8unorm" } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "float", viewDimension: "3d" } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, sampler: { type: "filtering" } },
      ],
    }),
    light: device.createBindGroupLayout({
      entries: [
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: "write-only", format: "rgba16float", viewDimension: "3d" },
        },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "float", viewDimension: "3d" } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, sampler: { type: "filtering" } },
      ],
    }),
    lightDensity: device.createBindGroupLayout({
      entries: [
        {
          binding: 4,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: "write-only", format: "rgba16float", viewDimension: "3d" },
        },
      ],
    }),
  };
}

export function pipelineLayoutFor(
  device: GPUDevice,
  simLayout: GPUBindGroupLayout,
  argsLayout: GPUBindGroupLayout,
  layouts: RenderLayouts,
) {
  const compute = device.createPipelineLayout({ bindGroupLayouts: [simLayout, argsLayout] });
  const render = device.createPipelineLayout({ bindGroupLayouts: [simLayout, argsLayout, layouts.render] });
  const light = device.createPipelineLayout({ bindGroupLayouts: [simLayout, argsLayout, layouts.light] });
  const lightDensity = device.createPipelineLayout({ bindGroupLayouts: [simLayout, argsLayout, layouts.lightDensity] });
  return (entryPoint: string) =>
    entryPoint === "render"
      ? render
      : entryPoint === "light_volume"
        ? light
        : entryPoint === "light_density"
          ? lightDensity
          : compute;
}

/**
 * Low-resolution sun transmittance volume. Shadowing every smoke sample by marching towards the sun
 * is what made rendering slow; sampling this volume instead costs one texture fetch. It is built in
 * two passes: light_density samples the grid once per voxel into a density texture, then
 * light_volume marches towards the sun through that texture.
 */
export class LightVolume {
  readonly size: Vec3;
  readonly factor: number;
  private texture: GPUTexture;
  private density: GPUTexture;
  private sampler: GPUSampler;
  private writeGroup: GPUBindGroup;
  private densityGroup: GPUBindGroup;
  private renderGroups = new WeakMap<GPUTextureView, GPUBindGroup>();
  dirty = true;

  constructor(private device: GPUDevice, private layouts: RenderLayouts, grid: Vec3, maxVoxels = 128) {
    this.factor = Math.max(1, Math.ceil(Math.max(...grid) / maxVoxels));
    this.size = grid.map((g) => Math.max(1, Math.ceil(g / this.factor))) as Vec3;
    this.texture = device.createTexture({
      size: this.size,
      dimension: "3d",
      format: "rgba16float",
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.density = device.createTexture({
      size: this.size,
      dimension: "3d",
      format: "rgba16float",
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.sampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
    this.writeGroup = device.createBindGroup({
      layout: layouts.light,
      entries: [
        { binding: 3, resource: this.texture.createView() },
        { binding: 5, resource: this.density.createView() },
        { binding: 6, resource: this.sampler },
      ],
    });
    this.densityGroup = device.createBindGroup({
      layout: layouts.lightDensity,
      entries: [{ binding: 4, resource: this.density.createView() }],
    });
  }

  /** Dispatches light_density and light_volume when the volume is out of date. */
  update(
    dispatch: (
      entryPoint: "light_density" | "light_volume",
      wg: [number, number, number],
      args: number[],
      group: GPUBindGroup,
    ) => void,
  ) {
    if (!this.dirty) return;
    this.dirty = false;
    const [x, y, z] = this.size;
    const wg: [number, number, number] = [Math.ceil(x / 4), Math.ceil(y / 4), Math.ceil(z / 4)];
    dispatch("light_density", wg, [x, y, z, this.factor], this.densityGroup);
    dispatch("light_volume", wg, [x, y, z, this.factor], this.writeGroup);
  }

  renderGroup(out: GPUTextureView) {
    let g = this.renderGroups.get(out);
    if (!g) {
      g = this.device.createBindGroup({
        layout: this.layouts.render,
        entries: [
          { binding: 0, resource: out },
          { binding: 1, resource: this.texture.createView() },
          { binding: 2, resource: this.sampler },
        ],
      });
      this.renderGroups.set(out, g);
    }
    return g;
  }

  destroy() {
    this.texture.destroy();
    this.density.destroy();
  }
}
