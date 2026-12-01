// Port of web/src/params.ts (sim_params.h / sim_params.cpp / scenes.h). Scenes are defined in
// web/src/scenes.json, shared with the WebGPU port.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using Vec3 = std::array<float, 3>;

enum class RenderChannel : uint32_t { Fluid = 0, Density = 1, Velocity = 2, Fluidity = 3, Resolution = 4 };
enum class Criterion : uint32_t { Static = 0, Vorticity = 1, Smoke = 2 };

struct WeatherSettings {
  enum class Terrain { Hill, Mountain } terrain;
  bool ignite;
  float dt;
  std::array<float, 2> wind;
  float vortConfinement;
  float emitHeat;
  float emitRelativeHumidity;
  Vec3 sunColor;
  Vec3 ambientColor;
};

/** A scene from web/src/scenes.json. */
struct Scene {
  uint32_t id;
  std::string name;
  /** Domain size in units of 10 km; the grid is shape × d cells for a base resolution d. */
  Vec3 shape;
  /** Obstacle and boundary conditions: GEOMETRY_* and BOUNDARY_* constants in common.wgsl. */
  uint32_t geometry, boundary;
  bool solids;
  float emissionVelocity;
  /** Static refinement focus (fraction of the domain) and no-refinement radius (fraction of gx). */
  std::array<float, 4> focus;
  struct {
    float yaw, pitch, zoom;
  } camera;
  /** Weather scenes from the original weather code (DCGrid only). */
  std::optional<WeatherSettings> weather;
};

extern const std::vector<Scene> SCENES;

/** Grid dimensions of a scene for a base resolution d (cells per 10 km). */
std::array<int, 3> sceneGrid(const Scene& scene, int d);

struct SimParams {
  float dt = 3;
  int gx = 128, gy = 128, gz = 128;
  float dx = 10000.f / 128, rdx = 128 / 10000.f;
  /** Base resolution: cells per 10 km. */
  int d = 128;
  float velocityEmissionRate = 150;
  float densityEmissionRate = 0.002f;
  float emissionRadius = 750;
  bool enableAdditionalSolids = false;
  bool renderSolids = true;
  bool renderShadows = true;
  bool renderPrecise = true;
  RenderChannel renderChannel = RenderChannel::Fluid;
  uint32_t scene = 0;
  Criterion criterion = Criterion::Vorticity;
  float windX = 0, windZ = 0;
  float vortConfinement = 0;
  float emitHeat = 2;
  float emitRelativeHumidity = 1;
  Vec3 sunColor = {1, 1, 1};
  Vec3 ambientColor = {0.3f, 0.3f, 0.3f};
  int aaSamples = 1;
  int shadowSamples = 100;
  float ambient = 0.3f;
  Vec3 backgroundColor = {0, 0, 0};
  Vec3 floorColor = {178 / 255.f, 158 / 255.f, 135 / 255.f};
  Vec3 smokeColor = {0.9f, 0.9f, 0.9f};
  Vec3 sceneColor = {107 / 255.f, 163 / 255.f, 204 / 255.f};

  bool operator==(const SimParams&) const = default;
};

/** Sets the grid for a scene; d cells span 10 km. Keeps every other setting. */
void setDomain(SimParams& params, const Scene& scene, int d);

/** Resets the settings a scene defines (emission, solids, time step and weather) to its values. */
void applySceneDefaults(SimParams& params, const Scene& scene);

struct CameraState {
  Vec3 eye, right, up, forward, sunDir;
  std::array<uint32_t, 2> resolution;
  float fovScale;
};

constexpr int MAX_LEVELS = 8;

struct GridTables {
  uint32_t maxNumBlocks = 0, levels = 0, sparseLevels = 0;
  std::array<uint32_t, MAX_LEVELS> levelOffsets{}, maxNumBlocksLevel{}, fullBlocksLevel{}, hashTableSize{},
      hashTableOffset{};
};

struct GpuContext;

/**
 * Checks on the device that packParams writes every field where the shader compiler reads it (see
 * checkStructLayout in gpu.h); throws on a mismatch.
 */
void checkParamsLayout(const GpuContext& ctx);

/** Size of the WGSL `Params` uniform (see common.wgsl). */
size_t paramsSize();

/** Packs params into the WGSL `Params` uniform (see common.wgsl). */
std::vector<uint8_t> packParams(const SimParams& p, const CameraState& cam, const GridTables* tables);
