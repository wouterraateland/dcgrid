// Port of sim_params.h / sim_params.cpp / scenes.h. Scenes are defined in scenes.json, shared with
// the native port.
import { packStruct, structLayout, wgslEnum } from "./layout";
import scenesJson from "./scenes.json";
import common from "./shaders/common.wgsl?raw";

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

/** A scene from scenes.json. */
export interface Scene {
  id: number;
  name: string;
  /** Domain size in units of 10 km; the grid is shape × d cells for a base resolution d. */
  shape: Vec3;
  /** Obstacle and boundary conditions: GEOMETRY_* and BOUNDARY_* constants in common.wgsl. */
  geometry: number;
  boundary: number;
  solids: boolean;
  emissionVelocity: number;
  /** Static refinement focus (fraction of the domain) and no-refinement radius (fraction of gx). */
  focus: [number, number, number, number];
  camera: { yaw: number; pitch: number; zoom: number };
  /** Weather scenes from the original weather code (DCGrid only). */
  weather?: WeatherSettings;
}

type SceneJson = Omit<Scene, "id" | "geometry" | "boundary"> & { geometry: string; boundary: string };

const GEOMETRY = wgslEnum(common, "GEOMETRY");
const BOUNDARY = wgslEnum(common, "BOUNDARY");

function loadScene(s: SceneJson, id: number): Scene {
  const lookup = (table: Record<string, number>, kind: string, name: string) => {
    if (!(name in table)) throw new Error(`Scene "${s.name}": unknown ${kind} "${name}" (see common.wgsl)`);
    return table[name];
  };
  const geometry = lookup(GEOMETRY, "geometry", s.geometry);
  const boundary = lookup(BOUNDARY, "boundary", s.boundary);
  // The terrain and its boundary conditions live in the weather state
  if ((geometry === GEOMETRY.terrain || boundary === BOUNDARY.atmosphere) !== !!s.weather)
    throw new Error(`Scene "${s.name}": terrain geometry and atmosphere boundary go with weather settings`);
  return { ...s, id, geometry, boundary };
}

export const SCENES: Scene[] = (scenesJson as SceneJson[]).map(loadScene);

/** Grid dimensions of a scene for a base resolution d (cells per 10 km). */
export function sceneGrid(scene: Scene, d: number): Vec3 {
  return scene.shape.map((k) => Math.round(k * d)) as Vec3;
}

export interface SimParams {
  dt: number;
  gx: number;
  gy: number;
  gz: number;
  dx: number;
  rdx: number;
  /** Base resolution: cells per 10 km. */
  d: number;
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
    d: 128,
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

/** Sets the grid for a scene; d cells span 10 km. Keeps every other setting. */
export function setDomain(params: SimParams, scene: Scene, d: number) {
  [params.gx, params.gy, params.gz] = sceneGrid(scene, d);
  params.scene = scene.id;
  params.d = d;
  params.dx = 10000 / d;
  params.rdx = 1 / params.dx;
}

/** Resets the settings a scene defines (emission, solids, time step and weather) to its values. */
export function applySceneDefaults(params: SimParams, scene: Scene) {
  const base = defaultParams();
  const w = scene.weather;
  params.enableAdditionalSolids = scene.solids;
  params.velocityEmissionRate = scene.emissionVelocity;
  params.dt = w?.dt ?? base.dt;
  [params.windX, params.windZ] = w?.wind ?? [base.windX, base.windZ];
  params.vortConfinement = w?.vortConfinement ?? base.vortConfinement;
  params.emitHeat = w?.emitHeat ?? base.emitHeat;
  params.emitRelativeHumidity = w?.emitRelativeHumidity ?? base.emitRelativeHumidity;
  params.sunColor = w?.sunColor ?? base.sunColor;
  params.ambientColor = w?.ambientColor ?? base.ambientColor;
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

/** Layout of the WGSL `Params` uniform, read from common.wgsl. */
const PARAMS_LAYOUT = structLayout(common, "Params");
export const PARAMS_SIZE = PARAMS_LAYOUT.size;
const TABLE_FIELDS = ["maxNumBlocks", "levels", "sparseLevels", "levelOffsets", "maxNumBlocksLevel", "fullBlocksLevel", "hashTableSize", "hashTableOffset"];

/** Packs params into the WGSL `Params` uniform (see common.wgsl). */
export function packParams(p: SimParams, cam: CameraState, tables?: GridTables): ArrayBuffer {
  const scene = SCENES[p.scene];
  return packStruct(
    PARAMS_LAYOUT,
    {
      gx: p.gx,
      gy: p.gy,
      gz: p.gz,
      dt: p.dt,
      dx: p.dx,
      rdx: p.rdx,
      velocityEmission: p.velocityEmissionRate,
      densityEmission: p.densityEmissionRate,
      emissionRadius: p.emissionRadius,
      additionalSolids: p.enableAdditionalSolids,
      renderSolids: p.renderSolids,
      renderShadows: p.renderShadows,
      renderPrecise: p.renderPrecise,
      renderChannel: p.renderChannel,
      aaSamples: p.aaSamples,
      ambient: p.ambient,
      backgroundColor: p.backgroundColor,
      floorColor: p.floorColor,
      smokeColor: p.smokeColor,
      sceneColor: p.sceneColor,
      eye: cam.eye,
      right: cam.right,
      up: cam.up,
      forward: cam.forward,
      sunDir: cam.sunDir,
      resolution: cam.resolution,
      fovScale: cam.fovScale,
      shadowSamples: p.shadowSamples,
      ...tables,
      geometry: scene.geometry,
      boundary: scene.boundary,
      weather: !!scene.weather,
      criterion: p.criterion,
      focus: scene.focus,
      wind: [p.windX, p.windZ],
      vortConfinement: p.vortConfinement,
      emitHeat: p.emitHeat,
      emitRelativeHumidity: p.emitRelativeHumidity,
      sunColor: p.sunColor,
      ambientColor: p.ambientColor,
    },
    TABLE_FIELDS,
  );
}
