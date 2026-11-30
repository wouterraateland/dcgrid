// Port of sim_params.h / sim_params.cpp / scenes.h

export enum RenderChannel {
  Fluid = 0,
  Density = 1,
  Velocity = 2,
  Fluidity = 3,
  Resolution = 4,
}

export type Vec3 = [number, number, number];

export enum Criterion {
  Static = 0,
  Vorticity = 1,
  Smoke = 2,
}

export interface Scene {
  id: number;
  name: string;
  /** Grid dimensions for a base resolution d; dx = 10 km / d in every scene. */
  shape: (d: number) => Vec3;
  solids: boolean;
  emissionVelocity: number;
  /** Static refinement focus (fraction of the domain) and no-refinement radius (fraction of gx). */
  focus: [number, number, number, number];
  camera: { yaw: number; pitch: number; zoom: number };
  /** Weather scenes from the original weather code (DCGrid only). */
  weather?: WeatherSettings;
}

export interface WeatherSettings {
  terrain: "hill" | "mountain";
  ignite: boolean;
  dt: number;
  wind: [number, number];
  vortConfinement: number;
  emitHeat: number;
  emitRelativeHumidity: number;
  sunColor: Vec3;
  ambientColor: Vec3;
}

const rgb = (r: number, g: number, b: number, d = 255): Vec3 => [r / d, g / d, b / d];

export const SCENES: Scene[] = [
  {
    id: 0,
    name: "Sphere obstacle",
    shape: (d) => [d, 2 * d, d],
    solids: true,
    emissionVelocity: 150,
    focus: [0.5, 0.45, 0.5, 0.2],
    camera: { yaw: 0, pitch: 0, zoom: 1 },
  },
  {
    id: 1,
    name: "Open plume",
    shape: (d) => [d, d, d],
    solids: false,
    emissionVelocity: 150,
    focus: [0.5, 0.3, 0.5, 0],
    camera: { yaw: 0.5, pitch: 0.25, zoom: 1.1 },
  },
  {
    id: 2,
    name: "Wind over hills",
    shape: (d) => [2 * d, d / 2, d],
    solids: true,
    emissionVelocity: 40,
    focus: [0.35, 0.15, 0.5, 0],
    camera: { yaw: 0.75, pitch: 0.45, zoom: 0.85 },
  },
  {
    // Scenes::Wildfire in the weather repository
    id: 3,
    name: "Wildfire",
    shape: (d) => [d, d, d],
    solids: false,
    emissionVelocity: 0,
    focus: [0.25, 0.15, 0.5, 0],
    camera: { yaw: 0.6, pitch: 0.35, zoom: 0.9 },
    weather: {
      terrain: "hill",
      ignite: true,
      dt: 1,
      wind: [2, 0],
      vortConfinement: 10,
      emitHeat: 2,
      emitRelativeHumidity: 0.1,
      sunColor: rgb(239, 164, 59),
      ambientColor: rgb(115, 115, 118),
    },
  },
  {
    // Scenes::Mountain in the weather repository: moist air lifted over mountains forms clouds and rain
    id: 4,
    name: "Clouds over mountains",
    shape: (d) => [4 * d, d, d],
    solids: false,
    emissionVelocity: 0,
    focus: [0.5, 0.2, 0.5, 0],
    camera: { yaw: 0.55, pitch: 0.4, zoom: 0.6 },
    weather: {
      terrain: "mountain",
      ignite: false,
      dt: 10,
      wind: [5, 0],
      vortConfinement: 2,
      emitHeat: 4,
      emitRelativeHumidity: 0.7,
      sunColor: rgb(255, 217, 162, 180),
      ambientColor: rgb(65, 76, 100),
    },
  },
];

export interface SimParams {
  dt: number;
  gx: number;
  gy: number;
  gz: number;
  dx: number;
  rdx: number;
  velocityEmissionRate: number;
  densityEmissionRate: number;
  emissionRadius: number;
  enableAdditionalSolids: boolean;
  renderSolids: boolean;
  renderShadows: boolean;
  renderPrecise: boolean;
  renderChannel: RenderChannel;
  scene: number;
  criterion: Criterion;
  windX: number;
  windZ: number;
  vortConfinement: number;
  emitHeat: number;
  emitRelativeHumidity: number;
  sunColor: Vec3;
  ambientColor: Vec3;
  aaSamples: number;
  shadowSamples: number;
  ambient: number;
  backgroundColor: Vec3;
  floorColor: Vec3;
  smokeColor: Vec3;
  sceneColor: Vec3;
}

export function defaultParams(): SimParams {
  return {
    gx: 128,
    gy: 128,
    gz: 128,
    dx: 10000 / 128,
    rdx: 128 / 10000,
    dt: 3,
    velocityEmissionRate: 150,
    densityEmissionRate: 0.002,
    emissionRadius: 750,
    enableAdditionalSolids: false,
    renderSolids: true,
    renderShadows: true,
    renderPrecise: true,
    renderChannel: RenderChannel.Fluid,
    scene: 0,
    criterion: Criterion.Vorticity,
    windX: 0,
    windZ: 0,
    vortConfinement: 0,
    emitHeat: 2,
    emitRelativeHumidity: 1,
    sunColor: [1, 1, 1],
    ambientColor: [0.3, 0.3, 0.3],
    aaSamples: 1,
    shadowSamples: 100,
    ambient: 0.3,
    backgroundColor: [0, 0, 0],
    floorColor: [178 / 255, 158 / 255, 135 / 255],
    smokeColor: [0.9, 0.9, 0.9],
    sceneColor: [107 / 255, 163 / 255, 204 / 255],
  };
}

/** Sets the grid for a scene; d cells span 10 km. */
export function setDomain(params: SimParams, scene: Scene, d: number) {
  [params.gx, params.gy, params.gz] = scene.shape(d);
  params.scene = scene.id;
  const w = scene.weather;
  if (w) {
    params.dt = w.dt;
    [params.windX, params.windZ] = w.wind;
    params.vortConfinement = w.vortConfinement;
    params.emitHeat = w.emitHeat;
    params.emitRelativeHumidity = w.emitRelativeHumidity;
    params.sunColor = w.sunColor;
    params.ambientColor = w.ambientColor;
  }
  params.dx = 10000 / d;
  params.rdx = 1 / params.dx;
}

export interface CameraState {
  eye: Vec3;
  right: Vec3;
  up: Vec3;
  forward: Vec3;
  sunDir: Vec3;
  resolution: [number, number];
  fovScale: number;
}

export interface GridTables {
  maxNumBlocks: number;
  levels: number;
  sparseLevels: number;
  levelOffsets: number[];
  maxNumBlocksLevel: number[];
  fullBlocksLevel: number[];
  hashTableSize: number[];
  hashTableOffset: number[];
}

export const PARAMS_SIZE = 496;

/** Packs params into the WGSL `Params` uniform layout (see common.wgsl). */
export function packParams(p: SimParams, cam: CameraState, tables?: GridTables): ArrayBuffer {
  const buf = new ArrayBuffer(PARAMS_SIZE);
  const v = new DataView(buf);
  const i32 = (o: number, x: number) => v.setInt32(o, x, true);
  const u32 = (o: number, x: number) => v.setUint32(o, x >>> 0, true);
  const f32 = (o: number, x: number) => v.setFloat32(o, x, true);
  const vec = (o: number, x: Vec3) => x.forEach((c, i) => f32(o + 4 * i, c));

  i32(0, p.gx);
  i32(4, p.gy);
  i32(8, p.gz);
  f32(12, p.dt);
  f32(16, p.dx);
  f32(20, p.rdx);
  f32(24, p.velocityEmissionRate);
  f32(28, p.densityEmissionRate);
  f32(32, p.emissionRadius);
  u32(36, +p.enableAdditionalSolids);
  u32(40, +p.renderSolids);
  u32(44, +p.renderShadows);
  u32(48, +p.renderPrecise);
  u32(52, p.renderChannel);
  f32(56, p.aaSamples);
  f32(60, p.ambient);
  vec(64, p.backgroundColor);
  vec(80, p.floorColor);
  vec(96, p.smokeColor);
  vec(112, p.sceneColor);
  vec(128, cam.eye);
  vec(144, cam.right);
  vec(160, cam.up);
  vec(176, cam.forward);
  vec(192, cam.sunDir);
  u32(208, cam.resolution[0]);
  u32(212, cam.resolution[1]);
  f32(216, cam.fovScale);
  u32(220, p.shadowSamples);
  u32(236, p.scene);
  SCENES[p.scene].focus.forEach((x, i) => f32(400 + 4 * i, x));
  u32(416, p.criterion);
  [p.windX, p.windZ, p.vortConfinement, p.emitHeat].forEach((x, i) => f32(432 + 4 * i, x));
  f32(448, p.emitRelativeHumidity);
  vec(464, p.sunColor);
  vec(480, p.ambientColor);
  if (tables) {
    u32(224, tables.maxNumBlocks);
    u32(228, tables.levels);
    u32(232, tables.sparseLevels);
    const tbl = (o: number, values: number[]) => values.forEach((x, i) => u32(o + 4 * i, x));
    tbl(240, tables.levelOffsets);
    tbl(272, tables.maxNumBlocksLevel);
    tbl(304, tables.fullBlocksLevel);
    tbl(336, tables.hashTableSize);
    tbl(368, tables.hashTableOffset);
  }
  return buf;
}
