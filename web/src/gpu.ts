import { entryPoints } from "./layout";

export async function initDevice(): Promise<GPUDevice> {
  if (!navigator.gpu) throw new Error("WebGPU is not available in this browser.");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("No WebGPU adapter found.");
  const device = await adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
      // DCGrid binds 9 storage buffers (most adapters support 10 or more)
      maxStorageBuffersPerShaderStage: Math.min(10, adapter.limits.maxStorageBuffersPerShaderStage),
      maxComputeInvocationsPerWorkgroup: Math.min(256, adapter.limits.maxComputeInvocationsPerWorkgroup),
      maxComputeWorkgroupSizeX: Math.min(256, adapter.limits.maxComputeWorkgroupSizeX),
    },
  });
  device.lost.then((info) => console.error("WebGPU device lost:", info.message));
  device.addEventListener("uncapturederror", (e) => console.error((e as GPUUncapturedErrorEvent).error.message));
  return device;
}

export const MAX_WORKGROUPS = 65535;

/** Splits a 1D workgroup count over x and y so it stays below the per-dimension limit. */
export function wg1d(n: number): [number, number] {
  if (n <= MAX_WORKGROUPS) return [Math.max(1, n), 1];
  return [MAX_WORKGROUPS, Math.ceil(n / MAX_WORKGROUPS)];
}

const ARGS_STRIDE = 256;
const ARGS_SLOTS = 2048;

/**
 * Records compute dispatches, each with its own small uniform (dynamic offset into one buffer),
 * mirroring CUDA kernel launches with by-value arguments.
 */
export class Runner {
  readonly argsBuffer: GPUBuffer;
  readonly argsLayout: GPUBindGroupLayout;
  readonly argsBindGroup: GPUBindGroup;
  private argsData = new Uint32Array((ARGS_SLOTS * ARGS_STRIDE) / 4);
  private slot = 0;
  private encoder: GPUCommandEncoder | null = null;
  private pass: GPUComputePassEncoder | null = null;

  constructor(private device: GPUDevice) {
    this.argsBuffer = device.createBuffer({
      size: ARGS_SLOTS * ARGS_STRIDE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.argsLayout = device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: 16 },
        },
      ],
    });
    this.argsBindGroup = device.createBindGroup({
      layout: this.argsLayout,
      entries: [{ binding: 0, resource: { buffer: this.argsBuffer, size: 16 } }],
    });
  }

  get commandEncoder(): GPUCommandEncoder {
    if (!this.encoder) this.encoder = this.device.createCommandEncoder();
    return this.encoder;
  }

  private computePass(): GPUComputePassEncoder {
    if (!this.pass) this.pass = this.commandEncoder.beginComputePass();
    return this.pass;
  }

  /** Ends the current compute pass so copy/clear commands can be recorded. */
  endPass() {
    this.pass?.end();
    this.pass = null;
  }

  dispatch(
    pipeline: GPUComputePipeline,
    bindGroup: GPUBindGroup,
    workgroups: [number, number?, number?],
    args: number[] = [],
    extra: GPUBindGroup[] = [],
  ) {
    if (this.slot >= ARGS_SLOTS) throw new Error("Too many dispatches in one submit");
    const base = (this.slot * ARGS_STRIDE) / 4;
    for (let i = 0; i < 4; i++) this.argsData[base + i] = args[i] ?? 0;
    const pass = this.computePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.setBindGroup(1, this.argsBindGroup, [this.slot * ARGS_STRIDE]);
    extra.forEach((g, i) => pass.setBindGroup(2 + i, g));
    pass.dispatchWorkgroups(workgroups[0], workgroups[1] ?? 1, workgroups[2] ?? 1);
    this.slot++;
  }

  copy(src: GPUBuffer, srcOffset: number, dst: GPUBuffer, dstOffset: number, size: number) {
    this.endPass();
    this.commandEncoder.copyBufferToBuffer(src, srcOffset, dst, dstOffset, size);
  }

  clear(buffer: GPUBuffer, offset?: number, size?: number) {
    this.endPass();
    this.commandEncoder.clearBuffer(buffer, offset, size);
  }

  submit() {
    this.endPass();
    if (!this.encoder) return;
    if (this.slot > 0) {
      this.device.queue.writeBuffer(this.argsBuffer, 0, this.argsData, 0, (this.slot * ARGS_STRIDE) / 4);
    }
    this.device.queue.submit([this.encoder.finish()]);
    this.encoder = null;
    this.slot = 0;
  }
}

export function storageLayoutEntries(bindings: number[]): GPUBindGroupLayoutEntry[] {
  return bindings.map((binding) => ({
    binding,
    visibility: GPUShaderStage.COMPUTE,
    buffer: { type: binding === 0 ? "uniform" : "storage" },
  }));
}

/** Pipelines for every `@compute` entry point of a WGSL module. */
export async function createPipelines(
  device: GPUDevice,
  code: string,
  layout: GPUPipelineLayout | ((entryPoint: string) => GPUPipelineLayout),
  label: string,
): Promise<Record<string, GPUComputePipeline>> {
  const module = device.createShaderModule({ code, label });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === "error");
  if (errors.length) {
    const msg = errors.map((m) => `${label}:${m.lineNum}:${m.linePos} ${m.message}`).join("\n");
    throw new Error(msg);
  }
  const entries = await Promise.all(
    entryPoints(code).map(
      async (entryPoint) =>
        [entryPoint, await device.createComputePipelineAsync({ layout: typeof layout === "function" ? layout(entryPoint) : layout, compute: { module, entryPoint }, label: `${label}:${entryPoint}` })] as const,
    ),
  );
  return Object.fromEntries(entries);
}

export async function readBuffer(device: GPUDevice, buffer: GPUBuffer, offset: number, size: number): Promise<ArrayBuffer> {
  const staging = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, offset, staging, 0, size);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const data = staging.getMappedRange().slice(0);
  staging.unmap();
  staging.destroy();
  return data;
}
