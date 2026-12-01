// A simulation with its settings, shared by the viewer and the headless mode.
#pragma once

#include <memory>
#include <string>

#include "data/sim_params.h"
#include "fluid_simulation.h"
#include "render_target.h"

enum class GridType { DCGrid, Uniform };

/** The two setups of the original code: a plume around a sphere (Scenes::SPGridCmp) or without. */
enum class SceneType { Sphere, Plume };

struct SessionSettings {
  SceneType scene = SceneType::Sphere;
  GridType grid = GridType::DCGrid;
  /** Base resolution: cells per 10 km (the domain is d × 2d × d for the sphere, d³ for the plume). */
  int resolution = 256;
  /** DCGrid block budget. */
  size_t maxNumBlocks = 100000;
};

/**
 * Pitch-only orbit camera. The render kernels rotate rays about the x axis only (eyeDir.x is
 * ignored), so the camera looks along -z and can tilt, zoom and pan.
 */
struct OrbitCamera {
  float pitch = 0;
  /** Distance from the target as a multiple of the framing distance. */
  float zoom = 1;
  /** Target offset from the domain center [m]. */
  float panX = 0, panY = 0;
};

class Session {
 public:
  Session(const SessionSettings& settings, const SimParams& params);

  SimParams params;
  const SessionSettings settings;

  /** advectVelocity, adaptTopology, project, advectDensity (Simulation::updateSimulation). */
  void step();
  void reset();
  void render(RenderTarget& target, const OrbitCamera& camera);
  const char* gridName() const { return settings.grid == GridType::DCGrid ? "DCGrid (adaptive)" : "Uniform grid"; }

 private:
  std::unique_ptr<FluidSimulation> sim_;
};

/** Default parameters of a scene at a base resolution. */
SimParams sceneParams(const SessionSettings& settings);
