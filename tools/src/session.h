// A preset scene running on the library's C API, with the render module: what the window, the
// benchmark and the offline renderer share.
#pragma once

#include <dcgrid/render.h>
#include <dcgrid/webgpu.h>

#include <string>

#include "device.h"

/** Throws with the library's message unless the call succeeded. */
void check(DCGridResult result);

struct SessionOptions {
  uint32_t scene = 0;
  DCGridGrid grid = DCGRID_GRID_ADAPTIVE;
  /** Cells per 10 km. */
  uint32_t resolution = 256;
  uint32_t blocks = 40000;
  DCGridCriterion criterion = DCGRID_CRITERION_VORTICITY;
  bool solids = true;
};

/** Index of a preset scene by index or (case-insensitive) name prefix; throws if none matches. */
uint32_t findScene(const std::string& nameOrIndex);

class Session {
 public:
  /** Creates the simulation and its renderer; both build in the background (see ready()). */
  Session(const Device& gpu, const SessionOptions& options);
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  /** Advances building and resetting; throws if the simulation failed. */
  void poll();
  bool ready() const;
  /** Blocks until built and reset. */
  void waitReady();
  /** Blocks until the GPU finished all steps and renders. */
  void waitIdle();
  void reset();
  void step();
  void render(const DCGridCamera& camera, WGPUTexture target);

  DCGridSimulation* sim() const { return sim_; }
  DCGridRenderer* renderer() const { return renderer_; }
  const SessionOptions& options() const { return options_; }
  const DCGridSceneView& view() const { return view_; }
  /** Edge length of the finest cells in meters. */
  float cellSize() const { return cellSize_; }
  DCGridRenderSettings settings;
  DCGridStepParams stepParams{};

 private:
  const Device& gpu_;
  SessionOptions options_;
  DCGridSceneView view_{};
  float cellSize_ = 0;
  DCGridSimulation* sim_ = nullptr;
  DCGridRenderer* renderer_ = nullptr;
};
