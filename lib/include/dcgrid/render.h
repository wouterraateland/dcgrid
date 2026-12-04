/* Optional render module: raymarches a WebGPU simulation (smoke, solids, floor, weather) into a
 * 2D texture. Its pipelines compile on first use of dcgridRendererCreate. */
#ifndef DCGRID_RENDER_H_
#define DCGRID_RENDER_H_

#include <webgpu/webgpu.h>

#include "dcgrid.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum DCGridRenderChannel {
  /** Shaded smoke (or weather) with solids and the floor. */
  DCGRID_RENDER_FLUID = 0,
  /**
   * A slice through the domain (DCGridRenderSettings.sliceAxis, slicePosition): density (black to
   * red), speed (dark blue to white) over sliceRange, fluidity, and the cell size as a checkerboard of
   * the cells covering each point.
   */
  DCGRID_RENDER_DENSITY = 1,
  DCGRID_RENDER_VELOCITY = 2,
  DCGRID_RENDER_FLUIDITY = 3,
  DCGRID_RENDER_CELL_SIZE = 4,
} DCGridRenderChannel;

/** Simulations one render can draw together (dcgridRenderMulti). */
#define DCGRID_MAX_RENDER_LAYERS 4

/** Lights besides the sun (DCGridRenderSettings.lights). */
#define DCGRID_MAX_LIGHTS 4

typedef enum DCGridLightType {
  DCGRID_LIGHT_DIRECTIONAL = 0,
  DCGRID_LIGHT_POINT = 1,
  DCGRID_LIGHT_SPOT = 2,
} DCGridLightType;

typedef struct DCGridLight {
  DCGridLightType type;
  /** Linear color, scaled by intensity (1 matches the sun at full strength). */
  float color[3];
  float intensity;
  /** Point and spot lights: position in meters (world coordinates, like the camera). */
  float position[3];
  /** Directional and spot lights: the direction the light shines in (opposite to sunDirection's sense). */
  float direction[3];
  /** Point and spot lights: distance in meters at which the light falls to half (1 / (1 + (d / range)²)); 0: no falloff. */
  float range;
  /** Spot lights: half angles in radians, full inside the first, none beyond the second. */
  float spotAngles[2];
  /**
   * Shadows: the smoke (and solids, on surfaces) occlude the light. The first two shadowed
   * directional lights use the transmittance volume as the sun does; point and spot lights march
   * through the smoke at light-volume resolution, which costs more per sample.
   */
  uint32_t shadows;
} DCGridLight;

typedef struct DCGridCamera {
  /** Position in meters (world coordinates: see DCGridRenderSettings.domainPosition). */
  float eye[3];
  /** Orthonormal basis: right, up, and the viewing direction. */
  float right[3], up[3], forward[3];
  /** sin of half the field of view along the longer image side. */
  float fovScale;
  /** Direction towards the sun (unit length). */
  float sunDirection[3];
  /**
   * With useMatrix set, the camera is this matrix instead of eye, the basis and fovScale: the inverse
   * of projection × view, column-major (as WebGPU applications and three.js keep matrices), mapping
   * clip coordinates (x and y from -1 to 1, y up; depth 0 at the near plane and 1 at the far plane)
   * to world positions in meters. Each pixel's ray runs from its near-plane point through its
   * far-plane point, at the pixel's center, so orthographic, off-axis (stereo, XR) and jittered (TAA)
   * projections work.
   */
  float inverseViewProjection[16];
  uint32_t useMatrix;
  /** Basis camera: distance in meters at which rays start (0: 10 finest cells). Matrices start at their near plane. */
  float nearDistance;
} DCGridCamera;

typedef struct DCGridRenderSettings {
  /** Extension structs (none yet). */
  const DCGridChainedStruct* nextInChain;
  DCGridRenderChannel channel;
  uint32_t solids, shadows;
  /** Trilinear sampling (otherwise nearest). */
  uint32_t precise;
  /** Samples per pixel along each axis. */
  uint32_t antialiasing;
  uint32_t shadowSamples;
  /**
   * Raymarch step length in cells of the level sampled last (0: 0.5, half a cell). Longer steps cost
   * proportionally less and blur thin smoke features; 1 to 2 suit real-time use.
   */
  float raymarchStep;
  /**
   * Raymarch the light volume's density (lightResolution voxels along the longest axis, hardware
   * filtered) instead of the grid: on the adaptive grid several times cheaper, at the light volume's
   * resolution. Smoke only: extra scalar fields shade with the smoke's color and nothing glows; weather
   * scenes always sample the grid.
   */
  uint32_t sampleLightVolume;
  float ambient;
  float backgroundColor[3], floorColor[3], smokeColor[3];
  /** Solid color at the floor, blending to solidColorTop at solidColorHeight × the domain height (0: no blend). */
  float solidColor[3], solidColorTop[3], solidColorHeight;
  /** Weather extension: sunlight and skylight colors. */
  float sunColor[3], ambientColor[3];
  /**
   * Where the domain lies in the world the camera is given in: the position of its origin corner in
   * meters, and a rotation about that corner (unit quaternion x, y, z, w; all zeros for none). The
   * simulation stays in domain coordinates, with y up (the floor, weather buoyancy).
   */
  float domainPosition[3];
  float domainRotation[4];
  /**
   * Per extra scalar field: a color (rgb) and its opacity per unit of the field (w; like the density's
   * 1 per unit). 0 leaves a field unseen, such as a temperature.
   */
  float scalarColors[DCGRID_MAX_SCALARS][4];
  /**
   * Voxels along the longest axis of the sun transmittance volume that shades the smoke (0: 128).
   * More give sharper shadows on large or finely refined domains, at more memory and time per step;
   * it never exceeds the finest cells.
   */
  uint32_t lightResolution;
  /**
   * Scattering phase function: phaseBase + phaseStrength × (phaseBlend × HG(g₀) + (1 - phaseBlend) ×
   * HG(g₁)), Henyey-Greenstein lobes with anisotropies g = phaseAnisotropy. Weather scenes always use
   * it; smoke only with smokePhase (otherwise it scatters evenly).
   */
  float phaseAnisotropy[2];
  float phaseBlend, phaseStrength, phaseBase;
  uint32_t smokePhase;
  /**
   * Smoke color by density: up to 4 stops of a color (rgb) at a density (w, ascending), interpolated
   * linearly and held beyond the ends. 0 stops: smokeColor.
   */
  uint32_t smokeRampCount;
  float smokeRamp[4][4];
  /** The floor at y = 0 (with solids on), plain (floorPattern 0) or a checkerboard (1). */
  uint32_t floor, floorPattern;
  /** Weather extension: colors of fire (emitted), ash, rain and clouds (lit). */
  float fireColor[3], ashColor[3], rainColor[3], cloudColor[3];
  /** Lights besides the sun (camera.sunDirection), lighting the smoke, solids, floor and weather. */
  uint32_t lightCount;
  DCGridLight lights[DCGRID_MAX_LIGHTS];
  /**
   * Emissive smoke: a field glows in the color the ramp gives for its value (up to 4 stops of rgb
   * at a value w, ascending; colors may exceed 1), with an opacity per unit of it. The glow adds its
   * light to the smoke's and shows on its own where it is more opaque than the smoke: for glowing
   * smoke (the density) an opacity of at most 1 only adds light; for a hot field without much smoke
   * the opacity makes it visible.
   * emissionField: 0 none, 1 the density, 2 + i extra scalar field i (a temperature, say).
   */
  uint32_t emissionField;
  float emissionOpacity;
  uint32_t emissionRampCount;
  float emissionRamp[4][4];
  /** Write color premultiplied by alpha (for compositing over a scene); otherwise straight. */
  uint32_t premultiplied;
  /**
   * The debug channels' slice: the axis it cuts (0 x, 1 y, 2 z; default z), its position along it
   * (a fraction of the domain; default .5) and the values its colors span (density, or speed in m/s;
   * an empty range [0, 0] gives 0 to .01 for the density and 0 to 30 m/s for the speed).
   */
  uint32_t sliceAxis;
  float slicePosition;
  float sliceRange[2];
} DCGridRenderSettings;

void dcgridRenderSettingsDefaults(DCGridRenderSettings* settings);
/** Colors that suit a preset scene. */
void dcgridSceneRenderSettings(uint32_t scene, DCGridRenderSettings* settings);

typedef struct DCGridRenderer DCGridRenderer;

/** Starts compiling the render pipelines for a simulation; dcgridPoll(sim) advances it. */
DCGridResult dcgridRendererCreate(DCGridSimulation* sim, DCGridRenderer** renderer);
void dcgridRendererDestroy(DCGridRenderer* renderer);
int dcgridRendererIsReady(const DCGridRenderer* renderer);

/**
 * Records and submits a render into `target` (rgba8unorm or rgba16float, 2D, with the storage binding usage). The
 * sun transmittance volume is recomputed after every step and when the sun moves.
 */
DCGridResult dcgridRender(DCGridRenderer* renderer, const DCGridCamera* camera, const DCGridRenderSettings* settings,
                          WGPUTexture target);
/** Where a render goes, for compositing with a scene the host draws (dcgridRenderTargets). */
typedef struct DCGridRenderTargets {
  /**
   * The image: rgba8unorm, or rgba16float for HDR (colors above 1 kept for the host's tone mapping),
   * 2D with the storage binding usage. Alpha is the coverage: 0 where only background shows.
   */
  WGPUTexture color;
  /**
   * Optional: the host's depth buffer (a depth format with the texture binding usage, any size: it
   * is sampled at each pixel's position). Rays stop at the depth it holds, so the host's geometry
   * hides the smoke behind it. Needs a matrix camera (DCGridCamera.useMatrix) whose projection wrote it.
   */
  WGPUTexture depth;
  /**
   * Optional: r32float with the storage binding usage, the color target's size. Receives the depth of
   * the first opaque surface or the point where the smoke reaches half opacity: clip depth for a
   * matrix camera (1 where nothing is hit), distance in meters for a basis camera (3.4e38).
   */
  WGPUTexture depthOut;
} DCGridRenderTargets;

/** dcgridRender with a depth input or output, or an HDR target. */
DCGridResult dcgridRenderTargets(DCGridRenderer* renderer, const DCGridCamera* camera,
                                 const DCGridRenderSettings* settings, const DCGridRenderTargets* targets);

/** One simulation of a multi render: its renderer and settings (dcgridRenderMulti). */
typedef struct DCGridRenderLayer {
  DCGridRenderer* renderer;
  const DCGridRenderSettings* settings;
} DCGridRenderLayer;

/**
 * Renders up to DCGRID_MAX_RENDER_LAYERS simulations (on one device) into one image, each placed
 * with its settings' domainPosition and domainRotation, from one camera. Each simulation raymarches
 * its domain into `slabs` depth slabs (0: 16) shared by all, equal parts of where each pixel's ray
 * runs through any domain; the slabs are composited front to back, and within a slab the domains'
 * smoke mixes. Each sun transmittance volume also marches through the other domains' smoke, so the
 * domains shadow each other (the sun only; surfaces take shadows from their own domain). The target
 * takes the first layer's premultiplied setting; floors and backgrounds are drawn per layer as their
 * settings say (turn the floor off on all but one). A depth input works as in dcgridRenderTargets;
 * there is no depth output. With a debug channel, each layer draws its own slice.
 */
DCGridResult dcgridRenderMulti(const DCGridRenderLayer* layers, uint32_t layerCount, const DCGridCamera* camera,
                               const DCGridRenderTargets* targets, uint32_t slabs);

/** Recomputes the sun transmittance volume at the next render (otherwise it is reused until a step,
 * a sun move or a settings change). */
void dcgridRendererInvalidate(DCGridRenderer* renderer);
/** The last submitted render is still running on the GPU. */
int dcgridRendererBusy(DCGridRenderer* renderer);
/**
 * Renders submitted that the GPU has not finished (for dcgridRenderMulti, counted on each layer's
 * renderer). Renders may overlap: the GPU runs them in order. A host that draws on display refreshes
 * keeps up to two in flight, so a render that finishes just after a refresh does not cost a frame, and
 * so browsers that report finished work late (Firefox, every 100 ms) are not held to that pace.
 */
uint32_t dcgridRendererInFlight(DCGridRenderer* renderer);

#ifdef __cplusplus
}
#endif

#endif  // DCGRID_RENDER_H_
