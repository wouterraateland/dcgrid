// A preset scene on the library's C API (CUDA backend), shared by the viewer and the headless mode.
#pragma once

#include <dcgrid/cuda.h>

#include <memory>
#include <string>

#include "data/sim_params.h"
#include "render_target.h"

enum class GridType { DCGrid, Uniform };

/** The two setups of the original code: a plume around a sphere or without (preset scenes 0 and 1). */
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
  // First: the parameter reference below points into it
  DCGridSimulation* sim_;

 public:
  /** Creates the simulation; `render` provides the render settings (and dt) to start with. */
  Session(const SessionSettings& settings, const SimParams& render);
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  /** The device parameters: render settings and dt may be changed directly. */
  SimParams& params;
  const SessionSettings settings;

  void step();
  void reset();
  void render(RenderTarget& target, const OrbitCamera& camera);
  const char* gridName() const { return settings.grid == GridType::DCGrid ? "DCGrid (adaptive)" : "Uniform grid"; }

  bool solids() const { return solids_; }
  void setSolids(bool solids);
  /** Inflow speed of the scene's inlet in m/s. */
  float emission() const { return emission_; }
  void setEmission(float speed);

 private:
  void applyScene();

  bool solids_ = true;
  float emission_ = 0;
};

/** Default parameters of a scene at a base resolution (render settings, dt and the grid size). */
SimParams sceneParams(const SessionSettings& settings);
