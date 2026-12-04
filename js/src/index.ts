/**
 * DCGrid for JavaScript: the WebAssembly build of libdcgrid on a GPUDevice you own.
 *
 *   const dcgrid = await DCGrid.load();
 *   const sim = dcgrid.create(device, { size: [128, 128, 128], cellSize: 78 });
 *   await sim.whenReady();
 *   sim.step();
 *
 * To draw into a canvas: `sim.createRenderer().render(orbitCamera(orbit), settings, canvasContext)`.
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
 * wind (weather extension only): the weather's horizontal wind blows through; vertical velocity and
 * density continue past the face.
 */
export type FaceType = "no_slip" | "free_slip" | "inflow" | "outflow" | "wind";
export interface Face {
  type: FaceType;
  /** Inflow velocity in m/s. */
  velocity?: Vec3;
  /** Inflow density. */
  density?: number;
  /** Inflow values of the extra scalar fields (SimulationDesc.scalarCount). */
  scalars?: number[];
}

/** Extra scalar fields (SimulationDesc.scalarCount). */
export const MAX_SCALARS = 4;
export interface ScalarSettings {
  /** Fraction that fades per second, as densityDissipation. */
  dissipation: number;
  /**
   * Upward acceleration in m/s² per unit of the field (along the domain's +y). A temperature is a field
   * with buoyancy > 0 holding the difference from the ambient air in kelvin.
   */
  buoyancy: number;
}

/**
 * semi_lagrangian: first order, stable, smooths the fields out. maccormack: a step forward and one
 * back estimate the error, which is subtracted (clamped); sharper smoke and swirls at about twice the
 * advection cost.
 */
export type Advection = "semi_lagrangian" | "maccormack";

/**
 * What the adaptive grid refines towards: a fixed focus point, vorticity, smoke density, or the
 * userScore hook of SimulationDesc.userCode.
 */
export type Criterion = "static" | "vorticity" | "density" | "user";

/**
 * Weather extension: clouds, rain, fire and ash over a terrain (adaptive grid only). The terrain joins
 * the solids; faces and sources apply as in other scenes (the presets use "wind" faces on the sides).
 */
export interface Weather {
  terrain: "hill" | "mountain";
  ignite: boolean;
  /** Wind through the sides in m/s (x, z). */
  wind: [number, number];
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
  /**
   * Static criterion with several focus points (up to 8, in place of `focus`; each like it): a
   * subblock scores by its nearest point. Empty: `focus`.
   */
  focusPoints?: [number, number, number, number][];
  /**
   * Several criteria at once (adaptive grid): the scores add up, weighted. None (or all zero):
   * `criterion` alone. The static criterion scores about size[0] / distance per subblock, density
   * density / densityScale per cell, vorticity |ω| (1/s) per cell.
   */
  criterionWeights?: Partial<Record<Criterion, number>>;
  /** Density at which the density criterion scores 1 per cell. */
  densityScale?: number;
  /** Time step in seconds. */
  dt?: number;
  /** Faces not listed are no-slip walls. */
  faces?: Partial<Record<FaceName, Face>>;
  weather?: Weather | null;
  /**
   * Pressure solver: Jacobi iteration pairs per multigrid level below the coarsest and on the
   * coarsest; 0 for the grid's default (adaptive: 5 and 5; uniform: 1 and 2).
   */
  pressureSmoothing?: number;
  pressureCoarseSmoothing?: number;
  /** Fraction of the density that fades per second (rate k: density decays as exp(-k t)). */
  densityDissipation?: number;
  /**
   * Vorticity confinement strength in m/s (0: off): adds back swirls that numerical diffusion
   * smooths out, especially in coarse adaptive regions.
   */
  vorticityConfinement?: number;
  /** Upward acceleration in m/s² per unit of density (along the domain's +y; negative sinks). */
  densityBuoyancy?: number;
  /** Advection of the velocity, density and extra scalar fields (default "semi_lagrangian"). */
  advection?: Advection;
  /**
   * WGSL hooks compiled into the simulation's shaders (copied at creation). It may define
   * `fn userForce(p: vec3f, v: vec3f, density: f32) -> vec3f`, an acceleration in m/s² added every
   * step at a cell center p in meters (domain coordinates) with velocity v, and
   * `fn userScore(p: vec3f, v: vec3f, density: f32) -> f32`, a refinement score per cell for the
   * "user" criterion (adaptive grid). Both read userParam(i) (`userParams`) and may use the `params`
   * uniform (dt, dx, gx, gy, gz). A compile error rejects whenReady() with a "device" DCGridError.
   */
  userCode?: string;
  /** 16 values the hooks read with userParam(i). */
  userParams?: number[];
  /**
   * Extra scalar fields advected besides the density (0 to MAX_SCALARS; fixed at creation): several
   * smokes, a dye, a temperature. Scalar sources add to them (setSource's `field`), inflow faces bring
   * them in (Face.scalars), walls hold 0. The renderer draws each in a color of its own
   * (RenderSettings.scalarColors); sampleField exports them ("scalar0" and on).
   */
  scalarCount?: number;
  scalars?: Partial<ScalarSettings>[];
}

/** Settings that may change between steps. */
export interface StepParams {
  dt: number;
  criterion: Criterion;
  focus: [number, number, number, number];
  focusPoints: [number, number, number, number][];
  criterionWeights: Record<Criterion, number>;
  densityScale: number;
  faces: Record<FaceName, Required<Face>>;
  /** Weather extension only. */
  wind: [number, number];
  emitHeat: number;
  emitRelativeHumidity: number;
  pressureSmoothing: number;
  pressureCoarseSmoothing: number;
  densityDissipation: number;
  vorticityConfinement: number;
  densityBuoyancy: number;
  advection: Advection;
  userParams: number[];
  /** Per extra scalar field (MAX_SCALARS entries); setStepParams takes partial ones. */
  scalars: ScalarSettings[];
}

/**
 * A dense volume, x fastest, then y, then z, filling its box (the whole domain unless placed). Voxels
 * lie on the box's corners: voxel 0 at its lower corner and voxel n - 1 at the far side along each axis.
 */
export interface Volume {
  size: Vec3;
  data: Float32Array;
  /** 1 for scalars; 3 or 4 for vectors (w ignored). Defaults to data.length / voxels. */
  channels?: number;
}

/** Solid and source slots (Simulation.setSolid, setSource). */
export const MAX_SOLIDS = 8;
export const MAX_SOURCES = 4;

/**
 * Where a volume lies in the domain: a box with its center and size in meters, rotated about its
 * center by a unit quaternion (x, y, z, w). Without a size it spans the whole domain.
 */
export interface Placement {
  center?: Vec3;
  size?: Vec3;
  rotation?: [number, number, number, number];
}

/**
 * A solid's placement and rigid motion: velocity of the box center in m/s and angular velocity in
 * rad/s about it. The fluid is pushed along where the solid moves into it; move the solid yourself
 * (placeSolid) as it goes.
 */
export interface Solid extends Placement {
  velocity?: Vec3;
  angularVelocity?: Vec3;
}

/**
 * A weather terrain: heights in meters over the domain's footprint, `size[0]` samples along x by
 * `size[1]` along z (x fastest), on the footprint's corners like volume voxels. The optional maps
 * scale the default fuel, ground humidity and ground heat.
 */
export interface TerrainMap {
  size: [number, number];
  height: Float32Array;
  fuel?: Float32Array;
  humidity?: Float32Array;
  heat?: Float32Array;
}

/** Extra scalar field i (below SimulationDesc.scalarCount). */
export type ScalarField = "scalar0" | "scalar1" | "scalar2" | "scalar3";
/** Weather extension fields: potential temperature (K), then mass fractions. */
export type WeatherField = "temperature" | "vapor" | "cloud" | "ice" | "ash" | "rain";
export type Field = "density" | "velocity" | "fluidity" | "cell_size" | ScalarField | WeatherField;
// prettier-ignore
const FIELDS: readonly Field[] = ["density", "velocity", "fluidity", "cell_size", "scalar0", "scalar1", "scalar2", "scalar3",
  "temperature", "vapor", "cloud", "ice", "ash", "rain"];
/**
 * What a scalar source adds to: the density, an extra scalar field, or the adaptive grid's
 * refinement score ("score": its value per cell adds to the criteria's scores, and nothing to the fluid).
 */
export type SourceField = "density" | ScalarField | "score";

/** What a device and a domain size allow (DCGrid.queryLimits). */
export interface Limits {
  /**
   * Levels the adaptive grid gets for the size: each level halves the cells, needs a whole number of
   * cells along every axis and a block of 4³ cells along the smallest; at most 8.
   */
  levels: number;
  /** Levels the smallest size would allow, and the smallest sizes at or above the size that get them. */
  maxLevels: number;
  paddedSize: Vec3;
  /** Adaptive grid: the blocks that cover the coarsest level, and the most the device's largest storage buffer holds. */
  minBlocks: number;
  maxBlocks: number;
  /** Uniform grid: the most cells the device's largest storage buffer holds. */
  maxCells: number;
  /** Storage buffers per shader stage the grid binds, and what the device allows. */
  storageBuffers: number;
  deviceStorageBuffers: number;
}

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

/** A camera: a position and basis (orbitCamera builds one), or a matrix. */
export type Camera = BasisCamera | MatrixCamera;

/**
 * A camera as a matrix: the inverse of projection × view, column-major (16 numbers, as WebGPU
 * applications and three.js keep matrices: `camera.projectionMatrixInverse` premultiplied by
 * `camera.matrixWorld`), mapping clip coordinates (x and y from -1 to 1, y up; depth 0 at the near
 * plane, 1 at the far plane) to world positions in meters. Each pixel's ray runs from its near-plane
 * point through its far-plane point, so orthographic, off-axis and jittered projections work.
 */
export interface MatrixCamera {
  inverseViewProjection: ArrayLike<number>;
  /** Direction towards the sun (unit length). */
  sunDirection: Vec3;
}

export interface BasisCamera {
  /** Position in meters, in world coordinates (see RenderSettings.domainPosition). */
  eye: Vec3;
  right: Vec3;
  up: Vec3;
  forward: Vec3;
  /** sin of half the field of view along the longer image side. */
  fovScale: number;
  /** Distance in meters at which rays start (default: 10 finest cells). */
  near?: number;
  /** Direction towards the sun (unit length). */
  sunDirection: Vec3;
}

/** Lights besides the sun (RenderSettings.lights). */
export const MAX_LIGHTS = 4;

export interface Light {
  type: "directional" | "point" | "spot";
  /** Linear color (default white), scaled by intensity (default 1: the sun at full strength). */
  color?: Vec3;
  intensity?: number;
  /** Point and spot lights: position in meters (world coordinates, like the camera). */
  position?: Vec3;
  /** Directional and spot lights: the direction the light shines in. */
  direction?: Vec3;
  /** Point and spot lights: distance in meters at which the light falls to half; 0: no falloff. */
  range?: number;
  /** Spot lights: half angles in radians, full inside the first, none beyond the second. */
  spotAngles?: [number, number];
  /**
   * The smoke (and solids, on surfaces) occlude it. The first two shadowed directional lights use the
   * transmittance volume as the sun does; point and spot lights march through the smoke, costing more.
   */
  shadows?: boolean;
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
  /** Raymarch step length in cells (0: half a cell); 1 to 2 for real-time use, at some blur. */
  raymarchStep: number;
  /**
   * Raymarch the light volume's density (lightResolution voxels along the longest side) instead of
   * the grid: several times cheaper on the adaptive grid, at that resolution. Smoke only (no extra
   * field colors or glow); weather scenes always sample the grid.
   */
  sampleLightVolume: boolean;
  ambient: number;
  /** Behind the scene when rendering into a canvas (texture targets get alpha instead). */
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
  /**
   * Where the domain lies in the world the camera is given in: its origin corner in meters and a
   * rotation about that corner (unit quaternion x, y, z, w; all zeros for none). The simulation
   * stays in domain coordinates, with y up.
   */
  domainPosition: Vec3;
  domainRotation: [number, number, number, number];
  /**
   * Per extra scalar field (MAX_SCALARS entries): a color (rgb) and its opacity per unit of the field
   * (like the density's 1 per unit). Opacity 0 leaves a field unseen, such as a temperature.
   */
  scalarColors: [number, number, number, number][];
  /**
   * Voxels along the longest axis of the sun transmittance volume that shades the smoke (0: 128).
   * More give sharper shadows on large or finely refined domains, at more memory and time per step.
   */
  lightResolution: number;
  /**
   * Scattering phase function: phaseBase + phaseStrength × (phaseBlend × HG(g₀) + (1 - phaseBlend) ×
   * HG(g₁)), Henyey-Greenstein lobes with anisotropies phaseAnisotropy = [g₀, g₁]. Weather scenes
   * always use it; smoke only with smokePhase.
   */
  phaseAnisotropy: [number, number];
  phaseBlend: number;
  phaseStrength: number;
  phaseBase: number;
  smokePhase: boolean;
  /** Smoke color by density: up to 4 stops [r, g, b, density] (ascending); empty: smokeColor. */
  smokeRamp: [number, number, number, number][];
  /** The floor at y = 0 (with solids on), plain or a checkerboard. */
  floor: boolean;
  floorPattern: "plain" | "checkerboard";
  /** Weather extension: colors of fire (emitted), ash, rain and clouds (lit). */
  fireColor: Vec3;
  ashColor: Vec3;
  rainColor: Vec3;
  cloudColor: Vec3;
  /** Up to MAX_LIGHTS lights besides the sun, lighting the smoke, solids, floor and weather. */
  lights: Light[];
  /**
   * Emissive smoke: a field glows in the color emissionRamp gives for its value (up to 4 stops
   * [r, g, b, value], ascending; colors may exceed 1), with emissionOpacity per unit of it. The glow
   * adds its light to the smoke's; for glowing density an opacity of at most 1 only adds light.
   */
  emissionField: "none" | "density" | ScalarField;
  emissionOpacity: number;
  emissionRamp: [number, number, number, number][];
  /** Texture targets: color premultiplied by alpha, for compositing over a scene (otherwise straight). */
  premultiplied: boolean;
  /**
   * The debug channels' slice: the axis it cuts (default "z"), its position along it (a fraction of
   * the domain, default 0.5) and the values its colors span (density, or speed in m/s; [0, 0] gives
   * 0 to 0.01 for the density and 0 to 30 m/s for the speed).
   */
  sliceAxis: "x" | "y" | "z";
  slicePosition: number;
  sliceRange: [number, number];
}

/** One simulation of DCGrid.renderMulti: its renderer and settings (placed with domainPosition and domainRotation). */
export interface RenderLayer {
  renderer: Renderer;
  settings: Partial<RenderSettings>;
}

/** Simulations one render can draw together (DCGrid.renderMulti). */
export const MAX_RENDER_LAYERS = 4;

/** Render options (Renderer.render). */
export interface RenderOptions {
  /** Canvas targets: the raymarched resolution as a fraction of the canvas (default 1). */
  scale?: number;
  /**
   * Texture targets: your scene's depth buffer (a depth format with TEXTURE_BINDING, any size). Rays
   * stop at your geometry, which then hides the smoke behind it. Needs a matrix camera with the
   * projection that wrote it.
   */
  depth?: GPUTexture;
  /**
   * Texture targets: an r32float texture (STORAGE_BINDING, the target's size) that receives the depth
   * of the first opaque surface or of half-opaque smoke: clip depth for a matrix camera (1 for none),
   * meters for a basis camera.
   */
  depthOut?: GPUTexture;
}

export interface SceneInfo {
  desc: Required<SimulationDesc>;
  /** Domain extent in units of 10 km and an orbit camera (yaw, pitch in radians; zoom). */
  /** The domain: `shape` in units of `extent` meters (the length `resolution` cells span; 10 km for most scenes). */
  view: { shape: Vec3; extent: number; yaw: number; pitch: number; zoom: number };
  render: RenderSettings;
}

/** A preset scene by index or by name (one of `DCGrid.scenes`). */
export type SceneRef = number | string;

// ------------------------------------------------------------------ cameras

/** A camera orbiting `target` (meters) at `distance`; yaw about +y and pitch above the horizon in radians. */
export interface Orbit {
  target: Vec3;
  distance: number;
  yaw: number;
  pitch: number;
}

/** The sunlight direction of the preset scenes. */
export const DEFAULT_SUN_DIRECTION: Vec3 = (() => {
  const p = -2.5,
    y = -2.1;
  return [-Math.cos(p) * Math.cos(y), -Math.sin(p), -Math.cos(p) * Math.sin(y)];
})();

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const normalize = (a: Vec3): Vec3 => {
  const l = Math.hypot(...a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};

/**
 * The render camera of an orbit. `fov` is the field of view in degrees along the longer image side
 * (default 100, as in the demo).
 */
export function orbitCamera(orbit: Orbit, options: { fov?: number; sunDirection?: Vec3 } = {}): BasisCamera {
  const { fov = 100, sunDirection = DEFAULT_SUN_DIRECTION } = options;
  const cp = Math.cos(orbit.pitch);
  const offset: Vec3 = [cp * Math.sin(orbit.yaw), Math.sin(orbit.pitch), cp * Math.cos(orbit.yaw)];
  const eye = orbit.target.map((t, i) => t + orbit.distance * offset[i]) as Vec3;
  const forward = normalize(sub(orbit.target, eye));
  const right = normalize(cross(forward, [0, 1, 0]));
  const up = cross(right, forward);
  return { eye, right, up, forward, sunDirection, fovScale: Math.sin((fov / 2) * (Math.PI / 180)) };
}

/** The orbit that frames a preset scene (`SceneInfo.view`), for a field of view of 100°. */
export function sceneOrbit(view: SceneInfo["view"]): Orbit {
  const domain = view.shape.map((s) => s * view.extent) as Vec3; // meters
  return {
    target: [domain[0] / 2, domain[1] / 2, domain[2] / 2],
    distance: (view.zoom * Math.max(domain[0], domain[1])) / Math.sin((50 * Math.PI) / 180),
    yaw: view.yaw,
    pitch: view.pitch,
  };
}

// ------------------------------------------------------------------ canvas output

/** Draws an rgba8unorm render over a background color into a canvas texture. */
const PRESENT_WGSL = /* wgsl */ `
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> background: vec4f;

struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f }

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: VOut;
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2f(p.x, 1.0 - p.y);
  return o;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4f {
  let c = textureSample(tex, samp, in.uv);
  return vec4f(c.rgb * c.a + background.rgb * (1.0 - c.a), 1.0);
}
`;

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
    // Emscripten's wasmBinary setting is ignored by this build's glue (it fetches dcgrid.wasm anyway);
    // instantiateWasm hands it the instance instead
    const bytes = options.wasm;
    // The hook cannot report a failure, so a rejected instantiation rejects load() directly
    let fail: (e: unknown) => void = () => {};
    const failed = new Promise<never>((_, reject) => (fail = reject));
    if (bytes instanceof ArrayBuffer)
      settings.instantiateWasm = (imports: WebAssembly.Imports, receive: (instance: WebAssembly.Instance) => void) => {
        WebAssembly.instantiate(bytes, imports).then((r) => receive(r.instance), fail);
        return {};
      };
    else if (options.wasm) settings.locateFile = (file: string) => (file.endsWith(".wasm") ? String(options.wasm) : file);
    return new DCGrid((await Promise.race([createDCGridModule(settings), failed])) as Module);
  }

  /**
   * Device limits to request for the largest grids the adapter can run: its storage binding size and
   * buffer size (and its storage buffers per shader stage; both grids fit WebGPU's default of 8).
   */
  static requiredLimits(adapter: GPUAdapter): Record<string, number> {
    const L = adapter.limits;
    return {
      maxStorageBuffersPerShaderStage: L.maxStorageBuffersPerShaderStage,
      maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
      maxBufferSize: L.maxBufferSize,
    };
  }

  /**
   * Requests a high-performance adapter (unless one is given) and a device with `requiredLimits`.
   * Throws an "unsupported" DCGridError without WebGPU.
   */
  static async requestDevice(adapter?: GPUAdapter): Promise<GPUDevice> {
    if (!adapter) {
      if (typeof navigator === "undefined" || !navigator.gpu) throw new DCGridError("WebGPU is not available", "unsupported");
      adapter = (await navigator.gpu.requestAdapter({ powerPreference: "high-performance" })) ?? undefined;
      if (!adapter) throw new DCGridError("No WebGPU adapter found", "unsupported");
    }
    return adapter.requestDevice({ requiredLimits: DCGrid.requiredLimits(adapter) });
  }

  /**
   * The levels a description's size gets and the largest grid `device` allows (its storage buffer
   * limits), to pick sizes and maxBlocks before creating a simulation.
   */
  /**
   * Renders up to MAX_RENDER_LAYERS simulations on one device into one texture (rgba8unorm or
   * rgba16float with STORAGE_BINDING), each placed with its settings' domainPosition and
   * domainRotation. Each raymarches into `slabs` depth slabs (default 16) shared by all, composited
   * front to back, and the domains shadow each other from the sun. The first layer's `premultiplied`
   * applies; draw the floor in one layer only. `depth` works as in Renderer.render. A canvas context
   * (configured on the simulations' device) receives the image over the first layer's
   * `backgroundColor`, at `scale` times the canvas size (default 1).
   */
  renderMulti(
    layers: RenderLayer[],
    camera: Camera,
    target: GPUTexture | GPUCanvasContext,
    options: { slabs?: number; depth?: GPUTexture; scale?: number } = {},
  ): void {
    if (layers.length === 0) throw new DCGridError("renderMulti needs a layer", "invalid_argument");
    if ("getCurrentTexture" in target) {
      const first = layers[0];
      const straight = [{ ...first, settings: { ...first.settings, premultiplied: false } }, ...layers.slice(1)];
      first.renderer.drawToCanvas(target, options.scale ?? 1, first.settings.backgroundColor, (image) =>
        this.renderMulti(straight, camera, image, { slabs: options.slabs }),
      );
      return;
    }
    const device = layers[0].renderer.simulation.device;
    const ptrs = this.m._malloc(4 * layers.length);
    try {
      new Uint32Array(this.m.HEAPU8.buffer, ptrs, layers.length).set(layers.map((l) => l.renderer.handle));
      const settings = JSON.stringify(layers.map((l) => l.settings));
      const code = this.withFloats(cameraFloats(camera), (cam) =>
        this.withString(settings, (s) =>
          this.withTexture(target, device, (t) => {
            const render = (d: number) => this.m._dcgridJsRenderMulti(ptrs, layers.length, s, cam, t, d, options.slabs ?? 0);
            return options.depth ? this.withTexture(options.depth, device, render) : render(0);
          }),
        ),
      );
      this.check(code);
    } finally {
      this.m._free(ptrs);
    }
  }

  queryLimits(device: GPUDevice, desc: SimulationDesc): Limits {
    const devicePtr = this.importDevice(device);
    const ptr = this.withString(JSON.stringify(desc), (s) => this.m._dcgridJsQueryLimits(devicePtr, s));
    if (!ptr) throw this.error(1);
    return this.json(ptr);
  }

  /** Default description and render settings: 128³ cells of 78 m, adaptive, 40000 blocks, no-slip walls. */
  defaults(): { desc: Required<SimulationDesc>; render: RenderSettings } {
    return this.json(this.m._dcgridJsDefaults());
  }

  /**
   * A preset scene (index or name) at `resolution` cells per the scene's reference length (10 km for
   * most). Every field of `base` overrides the scene's; objects such as `faces` and `weather` merge
   * field by field, so `{ weather: { ignite: false } }` keeps the rest of the scene's weather.
   */
  describeScene(scene: SceneRef, resolution: number, base: Partial<SimulationDesc> = {}): SceneInfo {
    const index = this.sceneIndex(scene);
    const ptr = this.withString(JSON.stringify(base), (s) => this.m._dcgridJsDescribeScene(index, resolution, s));
    if (!ptr) throw this.error(1);
    return this.json(ptr);
  }

  /** Creates a simulation on `device`; it builds in the background (see Simulation.whenReady). */
  create(device: GPUDevice, desc: SimulationDesc): Simulation {
    const devicePtr = this.importDevice(device);
    const ptr = this.withString(JSON.stringify(desc), (s) => this.m._dcgridJsCreate(devicePtr, s));
    if (!ptr) throw this.error(1);
    return new Simulation(this, ptr, devicePtr, device, desc.cellSize);
  }

  /** The index of a preset scene; throws an "invalid_argument" DCGridError for unknown ones. */
  sceneIndex(scene: SceneRef): number {
    const index = typeof scene === "number" ? scene : this.scenes.indexOf(scene);
    if (!Number.isInteger(index) || index < 0 || index >= this.scenes.length)
      throw new DCGridError(`Unknown scene ${JSON.stringify(scene)} (scenes: ${this.scenes.join(", ")})`, "invalid_argument");
    return index;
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

  /**
   * A triangle mesh's signed distance volume, for Simulation.setSolid: positions in meters (xyz per
   * vertex) and optional indices (3 per triangle; without them every 3 vertices are a triangle).
   * Without a `thickness` the mesh must be closed and the solid is its inside; with one, the solid is a
   * shell that many meters thick around the surface, for open or thin surfaces (to block the flow, at
   * least about a finest cell thick).
   * The volume spans the mesh's bounds grown by half the thickness and `padding` meters on each side
   * (default two voxels),
   * with `size` voxels, or `resolution` voxels (default 64) along the longest side and the others in
   * proportion. Returns the volume (meters, negative inside) and the placement where it lies in the
   * mesh's coordinates; move it with the placement's center. Distances are exact near the surface;
   * for a closed mesh, a voxel is inside where rays along at least two axes cross it an odd number of
   * times.
   * Runs on the CPU and needs no simulation.
   */
  meshToSdf(
    mesh: { positions: Float32Array; indices?: Uint32Array },
    options: { size?: Vec3; resolution?: number; padding?: number; thickness?: number } = {},
  ): { volume: Volume; placement: Placement } {
    const { positions, indices } = mesh;
    const vertexCount = Math.floor(positions.length / 3);
    const triangleCount = indices ? Math.floor(indices.length / 3) : Math.floor(vertexCount / 3);
    let size = options.size;
    if (!size) {
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (let i = 0; i < vertexCount * 3; i++) {
        lo[i % 3] = Math.min(lo[i % 3], positions[i]);
        hi[i % 3] = Math.max(hi[i % 3], positions[i]);
      }
      const ext = hi.map((h, k) => Math.max(h - lo[k], 0) + (options.thickness ?? 0));
      const longest = Math.max(...ext) || 1, res = options.resolution ?? 64;
      size = ext.map((e) => Math.max(2, Math.round((res * e) / longest))) as Vec3;
    }
    const voxels = size[0] * size[1] * size[2];
    const pos = this.m._malloc(positions.byteLength), idx = indices ? this.m._malloc(indices.byteLength) : 0;
    const out = this.m._malloc(4 * voxels), box = this.m._malloc(24);
    try {
      this.m.HEAPF32.set(positions, pos >> 2);
      if (indices) new Uint32Array(this.m.HEAPU8.buffer, idx, indices.length).set(indices);
      this.check(
        this.m._dcgridJsMeshToSdf(pos, vertexCount, idx, triangleCount, size[0], size[1], size[2], options.padding ?? -1, options.thickness ?? 0, out, box),
      );
      const p = this.m.HEAPF32.slice(box >> 2, (box >> 2) + 6);
      return {
        volume: { size: [...size] as Vec3, data: this.m.HEAPF32.slice(out >> 2, (out >> 2) + voxels), channels: 1 },
        placement: { center: [p[0], p[1], p[2]], size: [p[3], p[4], p[5]] },
      };
    } finally {
      for (const ptr of [pos, idx, out, box]) if (ptr) this.m._free(ptr);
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
    /** The device the simulation records into. */ readonly gpuDevice: GPUDevice,
    /** @internal */ private readonly cellSize: number,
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

  /** Removes every solid and sets solid 0 to a signed distance in meters (negative inside) over the whole domain; null: no solids. */
  setSolids(sdf: Volume | null): void {
    this.setVolume(0, sdf, null);
  }

  /**
   * Removes every source and sets source 0 to density per second (scalar) and source 1 to velocity
   * in m/s² (vector) over the whole domain; null leaves a slot empty.
   */
  setSources(density: Volume | null, velocity: Volume | null): void {
    this.sources = { density, velocity };
    this.setVolume(1, density, velocity);
  }

  /**
   * Solid `index` (below MAX_SOLIDS): a signed distance volume in meters (negative inside) filling
   * its placement (by default the whole domain), with an optional rigid motion; null removes it.
   * Solids combine as their union.
   *
   * A 3D GPUTexture of yours (r16float, or r32float with the float32-filterable feature; TEXTURE_BINDING)
   * is referenced instead of copied: write into it with your own passes, then call `placeSolid` so
   * the cells' fluidity follows. Do not destroy it while it is set.
   */
  setSolid(index: number, sdf: Volume | GPUTexture | null, solid?: Solid): void {
    this.setSlot(1, index, sdf, solid);
  }

  /** Overwrites part of a solid set from a Volume: `region` at voxel `offset`. */
  updateSolid(index: number, offset: Vec3, region: Volume): void {
    this.updateSlot(1, index, offset, region);
  }

  /** Moves a solid that is set (placement and motion), without uploading its volume again. */
  placeSolid(index: number, solid: Solid): void {
    this.placeSlot(1, index, solid);
  }

  /**
   * Source `index` (below MAX_SOURCES), added every step: density per second (scalar volume) or
   * velocity in m/s² (vector volume) filling `placement` (by default the whole domain); null removes it.
   * A scalar source adds to `field`: the density, or an extra scalar field.
   * A 3D GPUTexture of yours is referenced instead: r16float or r32float for density, rgba16float or
   * rgba32float for velocity (32-bit formats need the float32-filterable feature).
   */
  setSource(index: number, volume: Volume | GPUTexture | null, placement?: Placement, field: SourceField = "density"): void {
    const f = field === "density" ? 0 : field === "score" ? 255 : field.startsWith("scalar") ? FIELDS.indexOf(field) - 3 : -1;
    if (f < 0) throw new DCGridError(`Unknown source field "${field}"`, "invalid_argument");
    // The field first (checked against the scalar fields), so a bad one leaves the slot as it was
    if (volume) this.dcgrid.check(this.m._dcgridSetSourceField(this.ptr, index, f));
    this.setSlot(0, index, volume, placement);
  }

  /** Overwrites part of a source set from a Volume: `region` at voxel `offset`. */
  updateSource(index: number, offset: Vec3, region: Volume): void {
    this.updateSlot(0, index, offset, region);
  }

  /** Moves a source that is set, without uploading its volume again. */
  placeSource(index: number, placement: Placement): void {
    this.placeSlot(0, index, placement);
  }

  /**
   * Per-cell inflow for an inflow face: 4 floats (velocity xyz in m/s, density) per finest cell of
   * the face along its two other axes (x faces: y then z; y faces: x then z; z faces: x then y),
   * first axis fastest. null returns to the face's uniform values.
   */
  setInflowMap(face: FaceName, values: Float32Array | null): void {
    const f = FACE_NAMES.indexOf(face);
    if (f < 0) throw new DCGridError(`Unknown face ${face}`, "invalid_argument");
    if (values) {
      const size = this.stats().size;
      const cells = size.reduce((n, s, a) => (a === f >> 1 ? n : n * s), 1);
      // The library reads 4 floats per cell whatever the array holds
      if (values.length !== 4 * cells)
        throw new DCGridError(`An inflow map of face ${face} holds 4 floats (velocity xyz, density) for each of its ${cells} cells: ${4 * cells} values, not ${values.length}`, "invalid_argument");
    }
    this.dcgrid.check(this.dcgrid.withFloats(values, (p) => this.m._dcgridSetInflowMap(this.ptr, f, p)));
  }

  /**
   * Replaces the weather terrain (null: back to the description's `weather.terrain`). The ground
   * starts over; the air keeps its state. Kept across resets.
   */
  setTerrain(terrain: TerrainMap | null): void {
    if (!terrain) {
      this.dcgrid.check(this.m._dcgridJsSetTerrain(this.ptr, 0, 0, 0, 0, 0, 0));
      return;
    }
    const n = terrain.size[0] * terrain.size[1];
    for (const map of [terrain.height, terrain.fuel, terrain.humidity, terrain.heat])
      if (map && map.length !== n) throw new DCGridError("Terrain maps need size[0] × size[1] values", "invalid_argument");
    const w = this.dcgrid.withFloats.bind(this.dcgrid);
    const code = w(terrain.height, (h) =>
      w(terrain.fuel ?? null, (f) =>
        w(terrain.humidity ?? null, (u) =>
          w(terrain.heat ?? null, (q) => this.m._dcgridJsSetTerrain(this.ptr, terrain.size[0], terrain.size[1], h, f, u, q)),
        ),
      ),
    );
    this.dcgrid.check(code);
  }

  /**
   * Uploads a preset scene's solids, sources and inflow maps (for a simulation described by it).
   * The scene's inflow maps follow later changes to their faces' velocity and density.
   */
  applyScene(scene: SceneRef): void {
    this.dcgrid.check(this.m._dcgridSceneApply(this.ptr, this.dcgrid.sceneIndex(scene)));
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

  /**
   * Resamples a field to `size` texels (default: the grid's cells; texel centers spanning the domain)
   * and reads it back, after the steps submitted before: x fastest, then y, then z, with 1 float per
   * texel (4 for the velocity: xyz and 0). Waits for the simulation to be ready.
   */
  async readField(field: Field, size?: [number, number, number]): Promise<Float32Array> {
    const [nx, ny, nz] = size ?? this.stats().size;
    const id = this.m._dcgridJsReadField(this.ptr, FIELDS.indexOf(field), nx, ny, nz);
    if (!id) throw this.dcgrid.error(1);
    try {
      for (;;) {
        if (!this.destroyed) this.poll();
        const status = this.m._dcgridJsReadStatus(id);
        if (status === 0) {
          const ptr = this.m._dcgridJsReadData(id), length = this.m._dcgridJsReadLength(id);
          return this.m.HEAPF32.slice(ptr >> 2, (ptr >> 2) + length);
        }
        if (status > 0)
          throw (!this.destroyed && this.error) || new DCGridError(this.destroyed ? "The simulation was destroyed" : "The field could not be read back", "device");
        await nextTick();
      }
    } finally {
      this.m._dcgridJsReadFree(id);
    }
  }

  /**
   * Fields as an OpenVDB file (.vdb), a grid per field named after it, at `size` voxels (by default
   * the grid's resolution): in meters in the domain's frame (y up), with voxel centers where readField
   * samples. The velocity is a vec3s grid; densities, extra scalars, cloud, ice, ash and rain are fog
   * volumes whose voxels of at most 1e-6 are inactive and left out. Opens in Blender (set the volume's
   * clipping to 0 to see velocity where its x component is small) and other OpenVDB readers.
   */
  async exportVdb(fields: Field[], size?: [number, number, number]): Promise<Uint8Array> {
    const volumes: Float32Array[] = [];
    for (const field of fields) volumes.push(await this.readField(field, size));
    const shape = size ?? this.stats().size;
    const voxels = shape[0] * shape[1] * shape[2];
    const json = fields.map((name, i) => ({ name, size: shape, stride: volumes[i].length / voxels }));
    const pointers = this.m._malloc(4 * fields.length), length = this.m._malloc(4);
    const data = volumes.map((v) => {
      const ptr = this.m._malloc(v.byteLength);
      this.m.HEAPF32.set(v, ptr >> 2);
      return ptr;
    });
    try {
      new Uint32Array(this.m.HEAPU8.buffer, pointers, fields.length).set(data);
      const out = this.dcgrid.withString(JSON.stringify(json), (s) =>
        this.m._dcgridJsEncodeVdb(this.ptr, this.cellSize, s, pointers, length),
      );
      if (!out) throw this.dcgrid.error(1);
      const bytes = this.m.HEAPU8.slice(out, out + new Uint32Array(this.m.HEAPU8.buffer, length, 1)[0]);
      this.m._free(out);
      return bytes;
    } finally {
      for (const ptr of data) this.m._free(ptr);
      this.m._free(pointers);
      this.m._free(length);
    }
  }

  /**
   * Initial conditions: overwrites the density and the velocity in m/s (each optional) from volumes
   * over the whole domain, sampled at each cell's center. The adaptive grid first adapts to them
   * (refining where they are nonzero); resolves once the simulation is ready again.
   */
  async setFields(fields: { density?: Volume; velocity?: Volume }): Promise<void> {
    const d = fields.density ?? null, v = fields.velocity ?? null;
    const [dx, dy, dz] = volumeShape(d);
    const [vx, vy, vz, vc] = volumeShape(v);
    const code = this.dcgrid.withFloats(d?.data ?? null, (p) =>
      this.dcgrid.withFloats(v?.data ?? null, (q) => this.m._dcgridJsSetFields(this.ptr, dx, dy, dz, p, vx, vy, vz, vc, q)),
    );
    this.dcgrid.check(code);
    await this.whenReady();
  }

  /**
   * Serializes the state (fields, the adaptive grid's topology and pending adaptation, the step
   * count), after the steps submitted before; steps throw "not_ready" until it is recorded. The scene
   * (solids, sources, inflow maps, terrain) and the settings are not part of it.
   */
  async saveState(): Promise<Uint8Array> {
    const id = this.m._dcgridJsSaveState(this.ptr);
    if (!id) throw this.dcgrid.error(1);
    try {
      for (;;) {
        if (!this.destroyed) this.poll();
        const status = this.m._dcgridJsSaveStatus(id);
        if (status === 0) {
          const ptr = this.m._dcgridJsSaveData(id);
          return this.m.HEAPU8.slice(ptr, ptr + this.m._dcgridJsSaveLength(id));
        }
        if (status > 0)
          throw (!this.destroyed && this.error) || new DCGridError(this.destroyed ? "The simulation was destroyed" : "The state could not be saved", "device");
        await nextTick();
      }
    } finally {
      this.m._dcgridJsSaveFree(id);
    }
  }

  /**
   * Restores a saved state into a ready simulation with the same grid, size, block budget, scalar
   * fields and extensions; with the same scene and settings it continues as the saved run did.
   */
  async loadState(state: Uint8Array): Promise<void> {
    const ptr = this.m._malloc(state.byteLength);
    try {
      this.m.HEAPU8.set(state, ptr);
      this.dcgrid.check(this.m._dcgridJsLoadState(this.ptr, ptr, state.byteLength));
    } finally {
      this.m._free(ptr);
    }
    await this.whenReady();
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

  private setSlot(solid: number, index: number, volume: Volume | GPUTexture | null, placement: Placement | undefined) {
    if (volume && "createView" in volume) {
      const texture = volume;
      const code = this.dcgrid.withString(JSON.stringify(placement ?? null), (s) =>
        this.dcgrid.withTexture(texture, this.device, (t) => this.m._dcgridJsSetSlotTexture(this.ptr, solid, index, t, s)),
      );
      this.dcgrid.check(code);
      return;
    }
    const [nx, ny, nz, channels] = volumeShape(volume);
    const code = this.dcgrid.withFloats(volume?.data ?? null, (p) =>
      this.dcgrid.withString(JSON.stringify(placement ?? null), (s) =>
        this.m._dcgridJsSetSlot(this.ptr, solid, index, nx, ny, nz, channels, p, s),
      ),
    );
    this.dcgrid.check(code);
  }

  private updateSlot(solid: number, index: number, offset: Vec3, region: Volume) {
    const [nx, ny, nz, channels] = volumeShape(region);
    const code = this.dcgrid.withFloats(region.data, (p) =>
      this.m._dcgridJsUpdateSlot(this.ptr, solid, index, ...offset, nx, ny, nz, channels, p),
    );
    this.dcgrid.check(code);
  }

  private placeSlot(solid: number, index: number, placement: Placement) {
    this.dcgrid.check(
      this.dcgrid.withString(JSON.stringify(placement), (s) => this.m._dcgridJsPlaceSlot(this.ptr, solid, index, s)),
    );
  }

  private setVolume(kind: number, volume: Volume | null, other: Volume | null) {
    const [nx, ny, nz, channels] = volumeShape(volume);
    const [ox, oy, oz] = volumeShape(other);
    const code = this.dcgrid.withFloats(volume?.data ?? null, (p) =>
      this.dcgrid.withFloats(other?.data ?? null, (q) =>
        this.m._dcgridJsSetVolume(this.ptr, kind, nx, ny, nz, channels, p, q, ox, oy, oz),
      ),
    );
    this.dcgrid.check(code);
  }
}

/** A camera as the 34 floats the shim reads. */
function cameraFloats(camera: Camera): Float32Array {
  const c = new Float32Array(34);
  if ("near" in camera && camera.near) c[33] = camera.near;
  if ("inverseViewProjection" in camera) {
    if (camera.inverseViewProjection.length !== 16) throw new DCGridError("inverseViewProjection needs 16 numbers", "invalid_argument");
    c.set(camera.sunDirection, 13);
    c.set(Array.from(camera.inverseViewProjection), 16);
    c[32] = 1;
  } else {
    c.set([...camera.eye, ...camera.right, ...camera.up, ...camera.forward, camera.fovScale, ...camera.sunDirection]);
  }
  return c;
}

/** Size and channels of a volume (zeros for null); throws if its data does not match. */
function volumeShape(v: Volume | null): number[] {
  if (!v) return [0, 0, 0, 0];
  const voxels = v.size[0] * v.size[1] * v.size[2];
  const channels = v.channels ?? v.data.length / voxels;
  if (!Number.isInteger(channels) || v.data.length !== voxels * channels)
    throw new DCGridError("Volume data does not match its size", "invalid_argument");
  return [...v.size, channels];
}

export class Renderer {
  private destroyed = false;
  /** Canvas output: the raymarched image and the pipeline drawing it, per canvas format. */
  private image: GPUTexture | null = null;
  private present: { format: GPUTextureFormat; pipeline: GPURenderPipeline; bindGroup: GPUBindGroup | null } | null = null;
  private presentResources: { sampler: GPUSampler; background: GPUBuffer } | null = null;
  private defaultBackground: Vec3 | null = null;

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
   * Records and submits a render. Settings not given take their defaults. Throws a "not_ready"
   * DCGridError until the simulation and the render pipelines are ready.
   *
   * - A texture target (rgba8unorm, or rgba16float for HDR, with STORAGE_BINDING) receives the image
   *   with alpha: 0 where the view sees only background (`backgroundColor` does not apply);
   *   `settings.premultiplied` premultiplies it. options.depth and depthOut composite with a scene.
   * - A canvas context (configured on the simulation's device) receives the image over
   *   `backgroundColor`, raymarched at `scale` times the canvas size (default 1) and scaled up.
   */
  render(camera: Camera, settings: Partial<RenderSettings>, target: GPUTexture | GPUCanvasContext, options: RenderOptions = {}): void {
    if ("getCurrentTexture" in target) {
      this.renderToCanvas(camera, settings, target, options.scale ?? 1);
      return;
    }
    const c = cameraFloats(camera);
    const device = this.sim.device;
    const optional = <T>(texture: GPUTexture | undefined, f: (ptr: number) => T) =>
      texture ? this.dcgrid.withTexture(texture, device, f) : f(0);
    const code = this.dcgrid.withFloats(c, (cam) =>
      this.dcgrid.withString(JSON.stringify(settings), (s) =>
        this.dcgrid.withTexture(target, device, (t) =>
          optional(options.depth, (d) => optional(options.depthOut, (o) => this.m._dcgridJsRender(this.ptr, cam, s, t, d, o))),
        ),
      ),
    );
    this.dcgrid.check(code);
  }

  /** @internal The shim's renderer (DCGrid.renderMulti). */
  get handle(): number {
    return this.ptr;
  }

  /** @internal */
  get simulation(): Simulation {
    return this.sim;
  }

  /** The last submitted render is still running on the GPU. */
  get busy(): boolean {
    return this.m._dcgridRendererBusy(this.ptr) !== 0;
  }

  /**
   * Renders submitted that the GPU has not finished. Renders may overlap (the GPU runs them in order):
   * drawing on animation frames, render while fewer than 2 are in flight, so one finishing just after
   * a frame does not skip the next, and Firefox (which reports finished work every 100 ms) keeps up.
   */
  get inFlight(): number {
    return this.m._dcgridRendererInFlight(this.ptr);
  }

  /** Recomputes the sun transmittance volume at the next render. */
  invalidate(): void {
    this.m._dcgridRendererInvalidate(this.ptr);
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.m._dcgridRendererDestroy(this.ptr);
    this.image?.destroy();
    this.presentResources?.background.destroy();
  }

  private renderToCanvas(camera: Camera, settings: Partial<RenderSettings>, context: GPUCanvasContext, scale: number) {
    this.drawToCanvas(context, scale, settings.backgroundColor, (image) => this.render(camera, settings, image));
  }

  /**
   * @internal Renders with `draw` into an image at `scale` times the canvas size and draws it over
   * `background` into the canvas (Renderer.render and DCGrid.renderMulti with a canvas).
   */
  drawToCanvas(context: GPUCanvasContext, scale: number, background: Vec3 | undefined, draw: (image: GPUTexture) => void) {
    const device = this.sim.gpuDevice;
    const canvas = context.canvas;
    const w = Math.max(1, Math.round(canvas.width * scale));
    const h = Math.max(1, Math.round(canvas.height * scale));
    const format = context.getConfiguration?.()?.format ?? navigator.gpu.getPreferredCanvasFormat();
    if (!this.image || this.image.width !== w || this.image.height !== h) {
      this.image?.destroy();
      this.image = device.createTexture({
        label: "dcgrid render",
        size: [w, h],
        format: "rgba8unorm",
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
      });
      if (this.present) this.present.bindGroup = null;
    }
    draw(this.image);

    if (!this.presentResources)
      this.presentResources = {
        sampler: device.createSampler({ magFilter: "linear", minFilter: "linear" }),
        background: device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
      };
    if (this.present?.format !== format) {
      const module = device.createShaderModule({ code: PRESENT_WGSL });
      this.present = {
        format,
        pipeline: device.createRenderPipeline({
          label: "dcgrid present",
          layout: "auto",
          vertex: { module, entryPoint: "vs" },
          fragment: { module, entryPoint: "fs", targets: [{ format }] },
        }),
        bindGroup: null,
      };
    }
    const present = this.present;
    present.bindGroup ??= device.createBindGroup({
      layout: present.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.image.createView() },
        { binding: 1, resource: this.presentResources.sampler },
        { binding: 2, resource: { buffer: this.presentResources.background } },
      ],
    });
    this.defaultBackground ??= this.dcgrid.defaults().render.backgroundColor;
    device.queue.writeBuffer(this.presentResources.background, 0, new Float32Array([...(background ?? this.defaultBackground), 1]));
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: context.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 1] }],
    });
    pass.setPipeline(present.pipeline);
    pass.setBindGroup(0, present.bindGroup);
    pass.draw(3);
    pass.end();
    device.queue.submit([encoder.finish()]);
  }
}
