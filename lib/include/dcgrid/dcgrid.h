/*
 * DCGrid: adaptive-grid smoke simulation on the GPU.
 *
 * The library records into a device the caller owns (WebGPU, or CUDA where built with it) and never
 * blocks: creating and resetting a simulation return at once, and dcgridPoll advances them until
 * dcgridIsReady. Steps are submitted without waiting for the GPU; the grid adapts from scores it
 * reads back asynchronously.
 *
 * Scenes are described with volumes and per-face boundaries:
 *   - solids: up to DCGRID_MAX_SOLIDS signed distance volumes in meters (negative inside a solid);
 *   - sources: up to DCGRID_MAX_SOURCES volumes of density or velocity rates per second, added
 *     every step;
 *   - the six domain faces: no-slip, free-slip, inflow (uniform or per cell) or outflow;
 *   - up to DCGRID_MAX_SCALARS extra scalar fields advected besides the density (DCGridDesc.scalarCount).
 * Each volume fills a box placed in the domain (DCGridPlacement; by default the whole domain), at
 * any resolution, with voxels on the box's corners: voxel (0, 0, 0) at its lower corner and voxel
 * (n - 1) at the far side along each axis. They are sampled with trilinear filtering (in half
 * precision on WebGPU).
 *
 * Output: dcgridSampleField resamples a field into a 3D texture for any renderer, and dcgridReadField
 * reads one back to host memory. The optional
 * render module (dcgrid/render.h) raymarches the simulation into a 2D texture.
 *
 * Errors: functions return a DCGridResult; dcgridGetLastError describes the last failure on the
 * calling thread.
 */
#ifndef DCGRID_H_
#define DCGRID_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DCGRID_VERSION_MAJOR 0
#define DCGRID_VERSION_MINOR 3
#define DCGRID_VERSION_PATCH 0

typedef enum DCGridResult {
  DCGRID_SUCCESS = 0,
  DCGRID_ERROR_INVALID_ARGUMENT = 1,
  /** The backend does not implement this (for example the weather extension on CUDA). */
  DCGRID_ERROR_UNSUPPORTED = 2,
  /** Still building or resetting: call dcgridPoll until dcgridIsReady. */
  DCGRID_ERROR_NOT_READY = 3,
  /** Shader compilation or a device error; the simulation cannot continue. */
  DCGRID_ERROR_DEVICE = 4,
} DCGridResult;

typedef enum DCGridGrid {
  /** DCGrid: blocks of 4³ cells on up to 8 levels, refined where the criterion scores highest. */
  DCGRID_GRID_ADAPTIVE = 0,
  /** One uniform grid at the finest resolution. */
  DCGRID_GRID_UNIFORM = 1,
} DCGridGrid;

typedef enum DCGridCriterion {
  /** Refine towards a fixed focus point (DCGridDesc.focus). */
  DCGRID_CRITERION_STATIC = 0,
  DCGRID_CRITERION_VORTICITY = 1,
  /** Smoke density (cloud, ice, rain and ash with the weather extension). */
  DCGRID_CRITERION_DENSITY = 2,
  /** The userScore hook of DCGridDesc.userCode. */
  DCGRID_CRITERION_USER = 3,
} DCGridCriterion;

/** Criteria (DCGridDesc.criterionWeights), and focus points of the static criterion (focusPoints). */
#define DCGRID_CRITERION_COUNT 4
#define DCGRID_MAX_FOCUS_POINTS 8
/**
 * dcgridSetSourceField: a scalar source that adds to the adaptive grid's refinement score instead of
 * a field. It adds its value at each cell's center to the scores the criteria give (a score of 1 per
 * cell compares with the density criterion's densityScale per cell), and nothing to the fluid.
 */
#define DCGRID_SOURCE_FIELD_SCORE 255u

typedef enum DCGridFaceType {
  /** Wall: zero velocity, no density. */
  DCGRID_FACE_NO_SLIP = 0,
  /** Wall: zero normal velocity, no density. */
  DCGRID_FACE_FREE_SLIP = 1,
  /** Prescribed velocity and density: DCGridFace values, or a map (dcgridSetInflowMap). */
  DCGRID_FACE_INFLOW = 2,
  /**
   * Zero gradient: velocity and density continue past the face, the velocity's normal component only
   * outwards (no flow back in).
   */
  DCGRID_FACE_OUTFLOW = 3,
  /**
   * Weather extension only: the horizontal wind (DCGridWeatherDesc.wind) blows through the face; vertical
   * velocity and density continue past it.
   */
  DCGRID_FACE_WIND = 4,
} DCGridFaceType;

typedef enum DCGridAdvection {
  /** First-order semi-Lagrangian: stable, but smooths the fields out. */
  DCGRID_ADVECTION_SEMI_LAGRANGIAN = 0,
  /**
   * MacCormack: a semi-Lagrangian step forward and one back estimate its error, which is then
   * subtracted. Keeps the density, the extra scalar fields and the velocity sharper, at about twice the
   * advection cost. The density and scalars are clamped to the values the step interpolated, the
   * velocity to the range of the semi-Lagrangian result around each cell. (The weather extension's
   * own fields stay semi-Lagrangian.)
   */
  DCGRID_ADVECTION_MACCORMACK = 1,
} DCGridAdvection;

/** Face indices in DCGridDesc.faces. */
enum {
  DCGRID_FACE_NEGATIVE_X = 0,
  DCGRID_FACE_POSITIVE_X = 1,
  DCGRID_FACE_NEGATIVE_Y = 2,
  DCGRID_FACE_POSITIVE_Y = 3,
  DCGRID_FACE_NEGATIVE_Z = 4,
  DCGRID_FACE_POSITIVE_Z = 5,
};

/** Extra scalar fields (DCGridDesc.scalarCount). */
#define DCGRID_MAX_SCALARS 4

typedef struct DCGridFace {
  DCGridFaceType type;
  /** Inflow velocity in m/s and density, for DCGRID_FACE_INFLOW. */
  float velocity[3];
  float density;
  /** Inflow values of the extra scalar fields (inflow maps carry velocity and density only). */
  float scalars[DCGRID_MAX_SCALARS];
} DCGridFace;

/** Settings of an extra scalar field that may change between steps. */
typedef struct DCGridScalar {
  /** Fraction that fades per second, as DCGridDesc.densityDissipation. */
  float dissipation;
  /**
   * Upward acceleration in m/s² per unit of the field (along the domain's +y). A temperature is a
   * field with buoyancy > 0, holding the difference from the ambient air in kelvin (walls and the
   * initial air hold 0): β in the Fedkiw smoke model's lift β (T - T_ambient).
   */
  float buoyancy;
} DCGridScalar;

/*
 * Extensions: DCGridDesc, DCGridStepParams and DCGridRenderSettings start with a nextInChain pointer
 * to a list of extension structs, each headed by a DCGridChainedStruct naming its type (as in
 * WebGPU). New settings arrive as new chained structs, so the core structs keep their size; a chain
 * with a type the library does not know is rejected (DCGRID_ERROR_INVALID_ARGUMENT).
 */
typedef enum DCGridSType {
  /** DCGridWeatherDesc, in DCGridDesc's chain. */
  DCGRID_STYPE_WEATHER_DESC = 1,
  /** DCGridWeatherStepParams, in DCGridStepParams' chain. */
  DCGRID_STYPE_WEATHER_STEP_PARAMS = 2,
} DCGridSType;

typedef struct DCGridChainedStruct {
  struct DCGridChainedStruct* next;
  DCGridSType sType;
} DCGridChainedStruct;

typedef enum DCGridTerrain {
  DCGRID_TERRAIN_HILL = 0,
  DCGRID_TERRAIN_MOUNTAIN = 1,
} DCGridTerrain;

/**
 * The weather extension, chained to DCGridDesc: temperature, vapor, clouds, ice, rain and ash over a
 * terrain height map. The terrain joins the solids, and faces and sources apply as in other scenes
 * (density sources add smoke); the preset weather scenes blow their wind through the sides with
 * DCGRID_FACE_WIND faces. Adaptive grid on WebGPU only: its kernels use DCGrid's blocks and terrain
 * surface buffer and have not been ported to the uniform grid.
 */
typedef struct DCGridWeatherDesc {
  /** sType DCGRID_STYPE_WEATHER_DESC (dcgridWeatherDescDefaults sets it). */
  DCGridChainedStruct chain;
  DCGridTerrain terrain;
  /** Start a fire on the terrain. */
  uint32_t ignite;
  /** Wind through the sides in m/s (x, z). */
  float wind[2];
  /** How much warmer than the air the ground is, in kelvin (a factor on the ground heat map). */
  float emitHeat;
  /**
   * Relative humidity of the ground, and of the ambient air: the air starts with it up to 3 km
   * (drier above) and brings it in through open faces.
   */
  float emitRelativeHumidity;
} DCGridWeatherDesc;

/** Fills a weather description with defaults: hills, no fire, no wind, ground heat 2 and humidity 1. */
void dcgridWeatherDescDefaults(DCGridWeatherDesc* weather);

/** Weather settings that may change between steps (chained to DCGridStepParams). */
typedef struct DCGridWeatherStepParams {
  /** sType DCGRID_STYPE_WEATHER_STEP_PARAMS. */
  DCGridChainedStruct chain;
  float wind[2];
  float emitHeat;
  float emitRelativeHumidity;
} DCGridWeatherStepParams;

typedef struct DCGridDesc {
  /** Extension structs (DCGridWeatherDesc); copied at creation. */
  const DCGridChainedStruct* nextInChain;
  /** Cells along x, y, z at the finest resolution. */
  uint32_t size[3];
  /** Cell size in meters. */
  float cellSize;
  DCGridGrid grid;
  /** Memory budget of the adaptive grid in blocks of 4³ cells. */
  uint32_t maxBlocks;
  DCGridCriterion criterion;
  /** Static criterion: focus point (fraction of the domain) and a radius without refinement (fraction of size[0]). */
  float focus[4];
  /**
   * Static criterion with several focus points (focusCount above 0, in place of `focus`): each as
   * `focus`; a subblock scores by its nearest point.
   */
  uint32_t focusCount;
  float focusPoints[DCGRID_MAX_FOCUS_POINTS][4];
  /**
   * Several criteria at once (adaptive grid): weights per DCGridCriterion; the scores add up,
   * weighted. All zero: `criterion` alone. The static criterion scores about size[0] / distance per
   * subblock, the density criterion density / densityScale per cell, vorticity |ω| (1/s) per cell.
   */
  float criterionWeights[DCGRID_CRITERION_COUNT];
  /** Density at which the density criterion scores 1 per cell. */
  float densityScale;
  /** Time step in seconds. */
  float dt;
  DCGridFace faces[6];
  /**
   * Pressure solver: Jacobi iteration pairs on each multigrid level below the coarsest
   * (pressureSmoothing) and on the coarsest (pressureCoarseSmoothing); 0 for the grid's default
   * (adaptive: 5 and 5; uniform: 1 and 2). More iterations leave less divergence (less volume loss)
   * at more cost; equal settings make the grids comparable.
   */
  uint32_t pressureSmoothing, pressureCoarseSmoothing;
  /** Fraction of the density that fades per second (rate k: density decays as exp(-k t)). */
  float densityDissipation;
  /**
   * Vorticity confinement strength (0: off): adds back swirls that numerical diffusion smooths
   * out, especially in coarse adaptive regions. Acceleration ε (N × ω) with ω the vorticity and N the
   * direction towards stronger vorticity; ε is in m/s.
   */
  float vorticityConfinement;
  /**
   * Upward acceleration in m/s² per unit of density (along the domain's +y; negative sinks): -α in
   * the Fedkiw smoke model's buoyancy -α ρ + β (T - T_ambient). The extra scalar fields have their
   * own (DCGridScalar.buoyancy).
   */
  float densityBuoyancy;
  DCGridAdvection advection;
  /**
   * Extra scalar fields advected besides the density (0 to DCGRID_MAX_SCALARS; fixed at creation):
   * several smokes, a dye, a temperature. Scalar sources add to them (dcgridSetSourceField), inflow
   * faces bring them in (DCGridFace.scalars), walls hold 0 and outflow faces let them continue. The
   * render module draws each in a color of its own (DCGridRenderSettings.scalarColors) and
   * dcgridSampleField exports them (DCGRID_FIELD_SCALAR_0 + i).
   */
  uint32_t scalarCount;
  DCGridScalar scalars[DCGRID_MAX_SCALARS];
  /**
   * WGSL hooks compiled into the simulation's shaders (NULL: none; copied at creation). It may define
   *
   *   fn userForce(p: vec3f, v: vec3f, density: f32) -> vec3f
   *     an acceleration in m/s² added to the velocity every step (after advection), at a cell center
   *     p in meters (domain coordinates) with velocity v (m/s) and density;
   *   fn userScore(p: vec3f, v: vec3f, density: f32) -> f32
   *     a refinement score per cell for DCGRID_CRITERION_USER (adaptive grid): the higher, the
   *     sooner the grid refines there (negative counts as 0);
   *
   * and helpers of its own. Both read userParam(i), the 16 DCGridStepParams.userParams, and may use
   * the `params` uniform (common.wgsl: dt, dx, the grid size gx, gy, gz). Hooks it leaves out do
   * nothing. A compile error stops the simulation with DCGRID_ERROR_DEVICE and the shader log.
   */
  const char* userCode;
  /** Values the hooks read with userParam(i). */
  float userParams[16];
} DCGridDesc;

/** Fills a description with defaults: 128³ cells of 78 m, adaptive, 40000 blocks, no-slip walls, no extensions. */
void dcgridDescDefaults(DCGridDesc* desc);

typedef struct DCGridSimulation DCGridSimulation;

void dcgridDestroy(DCGridSimulation* sim);

/** Processes finished GPU work: advances building, resetting and the adaptation. Call once per frame. */
void dcgridPoll(DCGridSimulation* sim);
/** Built and reset: steps and renders can be recorded. */
int dcgridIsReady(const DCGridSimulation* sim);
/** DCGRID_SUCCESS, DCGRID_ERROR_NOT_READY, or the error that stopped the simulation. */
DCGridResult dcgridGetStatus(const DCGridSimulation* sim);
const char* dcgridGetLastError(void);

/** Back to the initial state (zero fields, coarse grid); not ready until dcgridPoll has finished it. */
DCGridResult dcgridReset(DCGridSimulation* sim);
/** Records and submits one step. */
DCGridResult dcgridStep(DCGridSimulation* sim);
/** Submitted steps the GPU has not finished (including the adaptive grid's score readback). */
uint32_t dcgridStepsInFlight(DCGridSimulation* sim);

/**
 * Settings that may change between steps. Its chain may hold a DCGridWeatherStepParams:
 * dcgridGetStepParams fills it, dcgridSetStepParams applies it (without one, the weather settings
 * stay as they are). Set nextInChain (to NULL or a chain) before dcgridGetStepParams, which reads it.
 */
typedef struct DCGridStepParams {
  DCGridChainedStruct* nextInChain;
  float dt;
  DCGridCriterion criterion;
  float focus[4];
  float densityScale;
  DCGridFace faces[6];
  uint32_t focusCount;
  float focusPoints[DCGRID_MAX_FOCUS_POINTS][4];
  float criterionWeights[DCGRID_CRITERION_COUNT];
  /** As in DCGridDesc. */
  uint32_t pressureSmoothing, pressureCoarseSmoothing;
  float densityDissipation;
  float vorticityConfinement;
  DCGridScalar scalars[DCGRID_MAX_SCALARS];
  float densityBuoyancy;
  DCGridAdvection advection;
  float userParams[16];
} DCGridStepParams;

void dcgridGetStepParams(const DCGridSimulation* sim, DCGridStepParams* params);
DCGridResult dcgridSetStepParams(DCGridSimulation* sim, const DCGridStepParams* params);

/** Dense volume in host memory: x fastest, then y, then z. Voxels lie on the domain's corners (see above). */
typedef struct DCGridHostVolume {
  uint32_t size[3];
  /** 1 (scalar) or 4 (vector in xyz; w ignored) floats per voxel. */
  uint32_t channels;
  const float* data;
} DCGridHostVolume;

/**
 * Initial conditions: overwrites the density (1 channel) and the velocity in m/s (3 or 4 channels)
 * from volumes over the whole domain, sampled at each cell's center in full precision; NULL keeps a
 * field. The adaptive grid first adapts to them as after a reset (refining where they are nonzero:
 * density as the density criterion scores it, speed in finest cells per second), so the simulation is
 * not ready until dcgridPoll has finished; the other fields keep their values. WebGPU only.
 */
DCGridResult dcgridSetFields(DCGridSimulation* sim, const DCGridHostVolume* density, const DCGridHostVolume* velocity);

/**
 * Checkpoints (WebGPU only). dcgridSaveState serializes the simulation's state: its fields, the
 * adaptive grid's topology and its pending adaptation, and the step count. It is recorded once the
 * steps submitted before it have read back their refinement scores (dcgridStep reports
 * DCGRID_ERROR_NOT_READY until then); dcgridPoll calls `callback` with the bytes (valid until it
 * returns; NULL on failure). The state does not hold the scene (solids, sources, inflow maps, terrain)
 * or the settings: set them as they were.
 *
 * dcgridLoadState restores a state into a ready simulation with the same grid, size, block budget,
 * extra scalar fields and extensions; the simulation is ready again once dcgridPoll has finished.
 * With the same scene and settings, it continues as the saved run did.
 */
typedef void (*DCGridStateCallback)(DCGridResult result, const void* data, uint64_t size, void* userdata);
DCGridResult dcgridSaveState(DCGridSimulation* sim, DCGridStateCallback callback, void* userdata);
DCGridResult dcgridLoadState(DCGridSimulation* sim, const void* data, uint64_t size);

/** Solid and source slots (dcgridSetSolid, dcgridSetSource). */
#define DCGRID_MAX_SOLIDS 8
#define DCGRID_MAX_SOURCES 4

/**
 * Where a volume lies in the domain: a box with its center and extent in meters (domain
 * coordinates), rotated about its center. The volume's voxels lie on the box's corners. A box with
 * a zero extent spans the whole domain (center and rotation are then ignored).
 */
typedef struct DCGridPlacement {
  float center[3];
  float size[3];
  /** Unit quaternion (x, y, z, w); all zeros for no rotation. */
  float rotation[4];
} DCGridPlacement;

typedef struct DCGridSolid {
  DCGridPlacement placement;
  /**
   * Rigid motion: velocity of the box center in m/s and angular velocity in rad/s about it. The
   * fluid is pushed along where the solid moves into it. The library does not move the solid: move
   * it with dcgridPlaceSolid as it goes.
   */
  float velocity[3];
  float angularVelocity[3];
} DCGridSolid;

/**
 * Solid `index` (below DCGRID_MAX_SOLIDS): a signed distance volume in meters (negative inside)
 * placed in the domain; NULL `sdf` removes it, NULL `solid` spans the domain. Solids combine as
 * their union.
 */
DCGridResult dcgridSetSolid(DCGridSimulation* sim, uint32_t index, const DCGridHostVolume* sdf, const DCGridSolid* solid);
/** A triangle mesh in meters: 3 floats per vertex, and 3 indices per triangle (NULL: vertices 3t to 3t + 2). */
typedef struct DCGridMesh {
  const float* positions;
  uint32_t vertexCount;
  const uint32_t* indices;
  uint32_t triangleCount;
} DCGridMesh;

/**
 * A triangle mesh's signed distance volume, for dcgridSetSolid: `size` voxels over the mesh's bounds
 * grown by half the thickness and `padding` meters on each side (negative padding: two voxels), on
 * the box's corners. A `thickness` of 0 takes the mesh as closed, the solid its inside; a positive
 * one makes it a shell of that thickness in meters around the surface, for open or thin surfaces
 * (sails, leaves, single walls; to block the flow, at least about a finest cell thick). Writes
 * size[0] × size[1] × size[2] floats (x fastest) in meters, negative inside, to `sdf`, and the box to
 * `placement` (no rotation; NULL to skip). Distances to the mesh are exact within two voxels of it, and
 * further out within about a third of a voxel (never too small). For a closed mesh, a voxel is inside
 * where rays along at least two of the three axes cross the mesh an odd number of times, which
 * tolerates small holes. Runs
 * on the CPU (in parallel natively) and needs no simulation or device: 70 ms for 100k triangles at
 * 128³ on an M1.
 */
DCGridResult dcgridMeshToSdf(const DCGridMesh* mesh, const uint32_t size[3], float padding, float thickness,
                             float* sdf, DCGridPlacement* placement);

/** Moves a solid that is set, without uploading its volume again. */
DCGridResult dcgridPlaceSolid(DCGridSimulation* sim, uint32_t index, const DCGridSolid* solid);
/**
 * Source `index` (below DCGRID_MAX_SOURCES), added every step: density per second (1 channel) or
 * velocity in m/s² (3 or 4 channels) placed in the domain; NULL `volume` removes it, NULL
 * `placement` spans the domain. Sources add up.
 */
DCGridResult dcgridSetSource(DCGridSimulation* sim, uint32_t index, const DCGridHostVolume* volume,
                             const DCGridPlacement* placement);
/**
 * The field scalar source `index` adds to: 0 for the density (the default), 1 + i for extra scalar
 * field i, or DCGRID_SOURCE_FIELD_SCORE for the refinement score. Vector sources always add velocity. Kept when the slot's volume changes; removing the
 * source resets it to the density.
 */
DCGridResult dcgridSetSourceField(DCGridSimulation* sim, uint32_t index, uint32_t field);
/** Moves a source that is set, without uploading its volume again. */
DCGridResult dcgridPlaceSource(DCGridSimulation* sim, uint32_t index, const DCGridPlacement* placement);

/**
 * Overwrites part of a solid set from host memory: `region` (its size and data; 1 channel) at voxel
 * `offset` of the solid's volume. Cheaper than setting the whole volume again.
 */
DCGridResult dcgridUpdateSolid(DCGridSimulation* sim, uint32_t index, const uint32_t offset[3],
                               const DCGridHostVolume* region);
/** Overwrites part of a source set from host memory (region with the source's channels). */
DCGridResult dcgridUpdateSource(DCGridSimulation* sim, uint32_t index, const uint32_t offset[3],
                                const DCGridHostVolume* region);

/** Removes every solid and sets solid 0 to `sdf` over the whole domain (NULL: no solids). */
DCGridResult dcgridSetSolids(DCGridSimulation* sim, const DCGridHostVolume* sdf);
/**
 * Removes every source and sets source 0 to `density` (1 channel) and source 1 to `velocity`
 * (3 or 4 channels) over the whole domain; NULL leaves a slot empty.
 */
DCGridResult dcgridSetSources(DCGridSimulation* sim, const DCGridHostVolume* density, const DCGridHostVolume* velocity);
/**
 * Per-cell inflow for an inflow face: 4 floats (velocity xyz in m/s, density) per finest cell of
 * the face, along its two other axes (x faces: y then z; y faces: x then z; z faces: x then y),
 * first axis fastest. NULL returns to the face's uniform values.
 */
DCGridResult dcgridSetInflowMap(DCGridSimulation* sim, uint32_t face, const float* values);

/**
 * A terrain for the weather extension: heights over the domain's footprint (x and z), with optional
 * ground maps. Samples lie on the footprint's corners, like volume voxels: sample (0, 0) at
 * x = z = 0 and sample (n - 1) at the far side; x fastest. Resampled to the finest cells.
 */
typedef struct DCGridTerrainMap {
  /** Samples along x and z (2 or more each). */
  uint32_t size[2];
  /** Height above the domain's floor in meters. */
  const float* height;
  /** Optional factors on the default fuel, ground humidity and ground heat (NULL: 1 everywhere). */
  const float* fuel;
  const float* humidity;
  const float* heat;
} DCGridTerrainMap;

/**
 * Replaces the weather terrain (NULL: back to DCGridWeatherDesc.terrain). The ground starts over
 * (temperature, humidity, fuel, water); the air keeps its state. Kept across resets.
 */
DCGridResult dcgridSetTerrain(DCGridSimulation* sim, const DCGridTerrainMap* terrain);

typedef struct DCGridStats {
  DCGridGrid grid;
  uint32_t size[3];
  /** Allocated blocks and cells (adaptive), or cells (uniform). */
  uint32_t blocks;
  uint64_t cells;
  uint32_t levels;
  /** Active and maximum blocks per level (adaptive). */
  uint32_t levelBlocks[8];
  uint32_t levelMaxBlocks[8];
  /** Blocks the last adaptation moved and refined. */
  uint32_t moved, refined;
  uint64_t steps;
} DCGridStats;

void dcgridGetStats(const DCGridSimulation* sim, DCGridStats* stats);

typedef enum DCGridField {
  DCGRID_FIELD_DENSITY = 0,
  /** m/s in xyz. */
  DCGRID_FIELD_VELOCITY = 1,
  /** 1 in fluid, 0 in solids. */
  DCGRID_FIELD_FLUIDITY = 2,
  /** Size of the cell covering each point, in finest cells. */
  DCGRID_FIELD_CELL_SIZE = 3,
  /** Extra scalar field i (below DCGridDesc.scalarCount): DCGRID_FIELD_SCALAR_0 + i. */
  DCGRID_FIELD_SCALAR_0 = 4,
  /** Weather extension: potential temperature in kelvin. */
  DCGRID_FIELD_TEMPERATURE = 8,
  /** Weather extension: water vapor, cloud water, ice, ash and rain (mass fractions). */
  DCGRID_FIELD_VAPOR = 9,
  DCGRID_FIELD_CLOUD = 10,
  DCGRID_FIELD_ICE = 11,
  DCGRID_FIELD_ASH = 12,
  DCGRID_FIELD_RAIN = 13,
} DCGridField;

/**
 * A field read back to host memory (dcgridReadField): on success, `volume` holds its texels (1
 * channel, or 4 for the velocity: xyz and 0), valid until the callback returns; on failure (the
 * simulation failed or was destroyed first) `volume` is NULL. Do not destroy the simulation inside it.
 */
typedef void (*DCGridFieldCallback)(DCGridResult result, const DCGridHostVolume* volume, void* userdata);

/**
 * Resamples a field to size[0] × size[1] × size[2] texels (texel centers spanning the domain) and
 * reads it back to host memory, for analysis or export. Asynchronous: recorded once the simulation is
 * ready, after the steps submitted before it; dcgridPoll calls `callback` when the data has arrived
 * (WebGPU), or it is called before returning (CUDA).
 */
DCGridResult dcgridReadField(DCGridSimulation* sim, DCGridField field, const uint32_t size[3],
                             DCGridFieldCallback callback, void* userdata);

/* ------------------------------------------------------------------ preset scenes */

/** Number of preset scenes (sphere obstacle, open plume, wind over hills, wildfire, clouds). */
uint32_t dcgridSceneCount(void);
const char* dcgridSceneName(uint32_t scene);

typedef struct DCGridSceneView {
  /** Domain size in units of `extent`. */
  float shape[3];
  /** Meters per unit of `shape`: the length `resolution` cells span (10 km for most scenes). */
  float extent;
  /** Orbit camera: yaw and pitch in radians, zoom relative to the domain. */
  float yaw, pitch, zoom;
} DCGridSceneView;

/**
 * Description of a preset scene with `resolution` cells per view->extent meters (10 km for most
 * scenes; the grid is shape × resolution cells). Keeps desc->grid and desc->maxBlocks. Weather scenes fill a DCGridWeatherDesc in
 * desc->nextInChain, or point it at one the library owns (constant: copy it to change it); other
 * scenes leave the chain empty.
 */
DCGridResult dcgridSceneDescribe(uint32_t scene, uint32_t resolution, DCGridDesc* desc, DCGridSceneView* view);
/**
 * Uploads a preset scene's solids, sources and inflow maps into a simulation described by it. The
 * scene's inflow maps follow later changes to their faces' velocity and density (dcgridSetStepParams).
 */
DCGridResult dcgridSceneApply(DCGridSimulation* sim, uint32_t scene);

#ifdef __cplusplus
}
#endif

#endif  // DCGRID_H_
