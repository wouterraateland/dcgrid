/**
 * DCGrid for JavaScript: the WebAssembly build of libdcgrid on a GPUDevice you own.
 *
 *   const dcgrid = await DCGrid.load();
 *   const sim = dcgrid.create(device, { size: [128, 128, 128], cellSize: 78 });
 *   await sim.whenReady();
 *   sim.step();
 *
 * Nothing blocks: creating and resetting a simulation return at once and `whenReady()` resolves once
 * the pipelines are compiled and the grid is initialized. Steps are submitted to the device queue
 * without waiting; the adaptive grid reads its refinement scores back asynchronously.
 */
import createDCGridModule from "./dcgrid.mjs";

export type Vec3 = [number, number, number];
export type FaceName = "-x" | "+x" | "-y" | "+y" | "-z" | "+z";
export const FACE_NAMES: readonly FaceName[] = ["-x", "+x", "-y", "+y", "-z", "+z"];

/**
 * no_slip: wall with zero velocity. free_slip: wall with zero normal velocity. inflow: prescribed
 * velocity and density (uniform, or per cell with setInflowMap). outflow: values continue past the face.
 */
export type FaceType = "no_slip" | "free_slip" | "inflow" | "outflow";
export interface Face {
  type: FaceType;
  /** Inflow velocity in m/s. */
  velocity?: Vec3;
  /** Inflow density. */
  density?: number;
}

/** What the adaptive grid refines towards: a fixed focus point, vorticity, or smoke density. */
export type Criterion = "static" | "vorticity" | "density";

/** Weather extension: clouds, rain, fire and ash over a terrain (adaptive grid only). */
export interface Weather {
  terrain: "hill" | "mountain";
  ignite: boolean;
  /** Wind through the sides in m/s (x, z). */
  wind: [number, number];
  vorticityConfinement: number;
  emitHeat: number;
  emitRelativeHumidity: number;
}

export interface SimulationDesc {
  /** Cells along x, y, z at the finest resolution. */
  size: Vec3;
  /** Cell size in meters. */
  cellSize: number;
  grid?: "adaptive" | "uniform";
  /** Memory budget of the adaptive grid in blocks of 4³ cells. */
  maxBlocks?: number;
  criterion?: Criterion;
  /** Static criterion: focus (fraction of the domain) and a radius without refinement (fraction of size[0]). */
  focus?: [number, number, number, number];
  /** Density at which the density criterion scores 1 per cell. */
  densityScale?: number;
  /** Time step in seconds. */
  dt?: number;
  /** Faces not listed are no-slip walls. */
  faces?: Partial<Record<FaceName, Face>>;
  weather?: Weather | null;
}

/** Settings that may change between steps. */
export interface StepParams {
  dt: number;
  criterion: Criterion;
  focus: [number, number, number, number];
  densityScale: number;
  faces: Record<FaceName, Required<Face>>;
  /** Weather extension only. */
  wind: [number, number];
  vorticityConfinement: number;
  emitHeat: number;
  emitRelativeHumidity: number;
}

/**
 * A dense volume spanning the domain, x fastest, then y, then z. Voxels lie on the domain's corners:
 * voxel 0 at the origin and voxel n - 1 at the far side along each axis.
 */
export interface Volume {
  size: Vec3;
  data: Float32Array;
  /** 1 for scalars; 3 or 4 for vectors (w ignored). Defaults to data.length / voxels. */
  channels?: number;
}

export type Field = "density" | "velocity" | "fluidity" | "cell_size";
const FIELDS: readonly Field[] = ["density", "velocity", "fluidity", "cell_size"];

export interface Stats {
  grid: "adaptive" | "uniform";
  size: Vec3;
  blocks: number;
  cells: number;
  levels: number;
  levelBlocks: number[];
  levelMaxBlocks: number[];
  moved: number;
  refined: number;
  steps: number;
}

export interface Camera {
  /** Position in meters. */
  eye: Vec3;
  right: Vec3;
  up: Vec3;
  forward: Vec3;
  /** sin of half the field of view along the longer image side. */
  fovScale: number;
  /** Direction the sunlight travels in. */
  sunDirection: Vec3;
}

export type RenderChannel = "fluid" | "density" | "velocity" | "fluidity" | "cell_size";
export interface RenderSettings {
  channel: RenderChannel;
  solids: boolean;
  shadows: boolean;
  /** Trilinear sampling (otherwise nearest). */
  precise: boolean;
  antialiasing: number;
  shadowSamples: number;
  ambient: number;
  backgroundColor: Vec3;
  floorColor: Vec3;
  smokeColor: Vec3;
  solidColor: Vec3;
  solidColorTop: Vec3;
  /** Height (fraction of the domain) at which solids reach solidColorTop; 0: no blend. */
  solidColorHeight: number;
  /** Weather extension: sunlight and skylight colors. */
  sunColor: Vec3;
  ambientColor: Vec3;
}

export interface SceneInfo {
  desc: Required<SimulationDesc>;
  /** Domain extent in units of 10 km and an orbit camera (yaw, pitch in radians; zoom). */
  view: { shape: Vec3; yaw: number; pitch: number; zoom: number };
  render: RenderSettings;
}

export type ErrorCode = "invalid_argument" | "unsupported" | "not_ready" | "device";
const CODES: Record<number, ErrorCode> = { 1: "invalid_argument", 2: "unsupported", 3: "not_ready", 4: "device" };

export class DCGridError extends Error {
  constructor(
    message: string,
    readonly code: ErrorCode,
  ) {
    super(message);
    this.name = "DCGridError";
  }
}

// The Emscripten module (dcgrid.mjs); see src/wasm.cpp and include/dcgrid/*.h
interface Module {
  HEAPF32: Float32Array;
  HEAPU8: Uint8Array;
  UTF8ToString(ptr: number): string;
  stringToNewUTF8(s: string): number;
  importDevice(device: GPUDevice, parent: number): number;
  importTexture(texture: GPUTexture, parent: number): number;
  [name: `_${string}`]: (...args: number[]) => number;
}

/** Resolves on the next animation frame (or macrotask where there are no frames). */
const nextTick = () =>
  new Promise<void>((resolve) =>
    typeof requestAnimationFrame === "function" ? requestAnimationFrame(() => resolve()) : setTimeout(resolve, 1),
  );

export class DCGrid {
  private devices = new WeakMap<GPUDevice, number>();
  /** Names of the preset scenes (sphere obstacle, open plume, wind over hills, wildfire, clouds). */
  readonly scenes: readonly string[];

  private constructor(private readonly m: Module) {
    const count = m._dcgridSceneCount();
    this.scenes = Array.from({ length: count }, (_, i) => m.UTF8ToString(m._dcgridSceneName(i)));
  }

  /**
   * Loads the WebAssembly module. `wasm` overrides where dcgrid.wasm is fetched from (by default
   * next to dcgrid.mjs) or passes its bytes.
   */
  static async load(options: { wasm?: string | URL | ArrayBuffer } = {}): Promise<DCGrid> {
    const settings: Record<string, unknown> = {};
    if (options.wasm instanceof ArrayBuffer) settings.wasmBinary = options.wasm;
    else if (options.wasm) settings.locateFile = (file: string) => (file.endsWith(".wasm") ? String(options.wasm) : file);
    return new DCGrid((await createDCGridModule(settings)) as Module);
  }

  /** Default description and render settings: 128³ cells of 78 m, adaptive, 40000 blocks, no-slip walls. */
  defaults(): { desc: Required<SimulationDesc>; render: RenderSettings } {
    return this.json(this.m._dcgridJsDefaults());
  }

  /**
   * A preset scene at `resolution` cells per 10 km. `base` keeps grid, maxBlocks, criterion and
   * densityScale (other settings come from the scene).
   */
  describeScene(scene: number, resolution: number, base: Partial<SimulationDesc> = {}): SceneInfo {
    const ptr = this.withString(JSON.stringify(base), (s) => this.m._dcgridJsDescribeScene(scene, resolution, s));
    if (!ptr) throw this.error(1);
    return this.json(ptr);
  }

  /** Creates a simulation on `device`; it builds in the background (see Simulation.whenReady). */
  create(device: GPUDevice, desc: SimulationDesc): Simulation {
    const devicePtr = this.importDevice(device);
    const ptr = this.withString(JSON.stringify(desc), (s) => this.m._dcgridJsCreate(devicePtr, s));
    if (!ptr) throw this.error(1);
    return new Simulation(this, ptr, devicePtr);
  }

  // ---------------------------------------------------------------- internals for Simulation/Renderer

  /** @internal */
  get module(): Module {
    return this.m;
  }

  /** @internal */
  importDevice(device: GPUDevice): number {
    let ptr = this.devices.get(device);
    if (!ptr) {
      ptr = this.m.importDevice(device, this.m._dcgridJsInstance());
      this.devices.set(device, ptr);
    }
    return ptr;
  }

  /** @internal Runs f with an imported texture handle. */
  withTexture<T>(texture: GPUTexture, device: number, f: (ptr: number) => T): T {
    const ptr = this.m.importTexture(texture, device);
    try {
      return f(ptr);
    } finally {
      this.m._wgpuTextureRelease(ptr);
    }
  }

  /** @internal */
  withString<T>(s: string, f: (ptr: number) => T): T {
    const ptr = this.m.stringToNewUTF8(s);
    try {
      return f(ptr);
    } finally {
      this.m._free(ptr);
    }
  }

  /** @internal Copies floats into wasm memory for the duration of f (null passes a null pointer). */
  withFloats<T>(data: Float32Array | null, f: (ptr: number) => T): T {
    if (!data) return f(0);
    const ptr = this.m._malloc(data.byteLength);
    try {
      this.m.HEAPF32.set(data, ptr >> 2);
      return f(ptr);
    } finally {
      this.m._free(ptr);
    }
  }

  /** @internal Parses and frees a JSON string the shim returned. */
  json<T>(ptr: number): T {
    try {
      return JSON.parse(this.m.UTF8ToString(ptr)) as T;
    } finally {
      this.m._free(ptr);
    }
  }

  /** @internal */
  error(code: number): DCGridError {
    return new DCGridError(this.m.UTF8ToString(this.m._dcgridJsLastError()), CODES[code] ?? "device");
  }

  /** @internal Throws unless a call succeeded. */
  check(code: number): void {
    if (code !== 0) throw this.error(code);
  }
}

export class Simulation {
  private sources: { density: Volume | null; velocity: Volume | null } = { density: null, velocity: null };
  private destroyed = false;

  /** @internal */
  constructor(
    private readonly dcgrid: DCGrid,
    /** @internal */ readonly ptr: number,
    /** @internal */ readonly device: number,
  ) {}

  private get m() {
    return this.dcgrid.module;
  }

  /** Processes finished GPU work: advances building, resetting and the adaptation. Call once per frame. */
  poll(): void {
    this.m._dcgridPoll(this.ptr);
  }

  /** Built and reset: steps can be recorded. */
  get ready(): boolean {
    return this.m._dcgridIsReady(this.ptr) !== 0;
  }

  /** The error that stopped the simulation (shader compilation, device loss), or null. */
  get error(): DCGridError | null {
    const status = this.m._dcgridGetStatus(this.ptr);
    return status === 0 || status === 3 ? null : this.dcgrid.error(status);
  }

  /** Polls until ready; rejects if the simulation fails. */
  async whenReady(): Promise<void> {
    for (;;) {
      this.poll();
      const error = this.error;
      if (error) throw error;
      if (this.ready) return;
      await nextTick();
    }
  }

  /** Back to the initial state (zero fields, coarse grid). */
  async reset(): Promise<void> {
    this.dcgrid.check(this.m._dcgridReset(this.ptr));
    await this.whenReady();
  }

  /** Records and submits one step; throws a "not_ready" DCGridError while building or resetting. */
  step(): void {
    this.dcgrid.check(this.m._dcgridStep(this.ptr));
  }

  /** Submitted steps the GPU has not finished. */
  get stepsInFlight(): number {
    return this.m._dcgridStepsInFlight(this.ptr);
  }

  /** Resolves once the GPU has finished every submitted step. */
  async idle(): Promise<void> {
    for (;;) {
      this.poll();
      if (this.stepsInFlight === 0) return;
      await nextTick();
    }
  }

  getStepParams(): StepParams {
    return this.dcgrid.json(this.m._dcgridJsDesc(this.ptr));
  }

  /** Changes settings between steps; omitted ones keep their values. */
  setStepParams(params: Partial<StepParams>): void {
    this.dcgrid.check(this.dcgrid.withString(JSON.stringify(params), (s) => this.m._dcgridJsSetStepParams(this.ptr, s)));
  }

  /** Solid signed distance in meters (negative inside); null removes solids. */
  setSolids(sdf: Volume | null): void {
    this.setVolume(0, sdf, null);
  }

  /** Density per second (scalar) and velocity in m/s² (vector) added every step; null removes one. */
  setSources(density: Volume | null, velocity: Volume | null): void {
    this.sources = { density, velocity };
    this.setVolume(1, density, velocity);
  }

  /**
   * Per-cell inflow for an inflow face: 4 floats (velocity xyz in m/s, density) per finest cell of
   * the face along its two other axes (x faces: y then z; y faces: x then z; z faces: x then y),
   * first axis fastest. null returns to the face's uniform values.
   */
  setInflowMap(face: FaceName, values: Float32Array | null): void {
    const f = FACE_NAMES.indexOf(face);
    this.dcgrid.check(this.dcgrid.withFloats(values, (p) => this.m._dcgridSetInflowMap(this.ptr, f, p)));
  }

  /** Uploads a preset scene's solids, sources and inflow maps (for a simulation described by it). */
  applyScene(scene: number): void {
    this.dcgrid.check(this.m._dcgridSceneApply(this.ptr, scene));
    this.sources = { density: null, velocity: null };
  }

  stats(): Stats {
    return this.dcgrid.json(this.m._dcgridJsStats(this.ptr));
  }

  /**
   * Resamples a field into a 3D texture (r32float, rgba16float or rgba32float with STORAGE_BINDING),
   * texel centers spanning the domain, and submits it. The first call waits for the field
   * pipelines to compile.
   */
  async sampleField(field: Field, target: GPUTexture): Promise<void> {
    const f = FIELDS.indexOf(field);
    for (;;) {
      this.poll();
      const code = this.dcgrid.withTexture(target, this.device, (t) => this.m._dcgridSampleFieldWebGPU(this.ptr, f, t));
      if (code === 0) break;
      if (code !== 3) throw this.dcgrid.error(code);
      await nextTick();
    }
    this.m._dcgridFlush(this.ptr);
  }

  /** The optional render module; its pipelines compile in the background. */
  createRenderer(): Renderer {
    const ptr = this.m._dcgridJsCreateRenderer(this.ptr);
    if (!ptr) throw this.dcgrid.error(4);
    return new Renderer(this.dcgrid, this, ptr);
  }

  /** Releases the simulation (destroy its renderers first). GPU work in flight finishes on its own. */
  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.m._dcgridDestroy(this.ptr);
  }

  private setVolume(kind: number, volume: Volume | null, other: Volume | null) {
    const shape = (v: Volume | null) => {
      if (!v) return [0, 0, 0, 0];
      const voxels = v.size[0] * v.size[1] * v.size[2];
      const channels = v.channels ?? v.data.length / voxels;
      if (!Number.isInteger(channels) || v.data.length !== voxels * channels)
        throw new DCGridError("Volume data does not match its size", "invalid_argument");
      return [...v.size, channels];
    };
    const [nx, ny, nz, channels] = shape(volume);
    const [ox, oy, oz] = shape(other);
    const code = this.dcgrid.withFloats(volume?.data ?? null, (p) =>
      this.dcgrid.withFloats(other?.data ?? null, (q) =>
        this.m._dcgridJsSetVolume(this.ptr, kind, nx, ny, nz, channels, p, q, ox, oy, oz),
      ),
    );
    this.dcgrid.check(code);
  }
}

export class Renderer {
  private destroyed = false;

  /** @internal */
  constructor(
    private readonly dcgrid: DCGrid,
    private readonly sim: Simulation,
    private readonly ptr: number,
  ) {}

  private get m() {
    return this.dcgrid.module;
  }

  get ready(): boolean {
    return this.m._dcgridRendererIsReady(this.ptr) !== 0;
  }

  async whenReady(): Promise<void> {
    await this.sim.whenReady();
    while (!this.ready) {
      this.sim.poll();
      const error = this.sim.error;
      if (error) throw error;
      await nextTick();
    }
  }

  /**
   * Records and submits a render into `target` (rgba8unorm with STORAGE_BINDING). Settings not given
   * take their defaults. Throws a "not_ready" DCGridError until the simulation and the render
   * pipelines are ready.
   */
  render(camera: Camera, settings: Partial<RenderSettings>, target: GPUTexture): void {
    const c = new Float32Array([...camera.eye, ...camera.right, ...camera.up, ...camera.forward, camera.fovScale, ...camera.sunDirection]);
    const code = this.dcgrid.withFloats(c, (cam) =>
      this.dcgrid.withString(JSON.stringify(settings), (s) =>
        this.dcgrid.withTexture(target, this.sim.device, (t) => this.m._dcgridJsRender(this.ptr, cam, s, t)),
      ),
    );
    this.dcgrid.check(code);
  }

  /** The last submitted render is still running on the GPU. */
  get busy(): boolean {
    return this.m._dcgridRendererBusy(this.ptr) !== 0;
  }

  /** Recomputes the sun transmittance volume at the next render. */
  invalidate(): void {
    this.m._dcgridRendererInvalidate(this.ptr);
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.m._dcgridRendererDestroy(this.ptr);
  }
}
