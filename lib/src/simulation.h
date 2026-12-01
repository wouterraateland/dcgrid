// Port of web/src/simulation.ts: the interface both grids implement, the light volume, and the bind
// group and pipeline layouts the WGSL modules share.
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "gpu.h"
#include "params.h"

/** Bind group layouts of @group(2), shared by all simulations on a device. */
struct RenderLayouts {
  /** Output image, light volume (sampled) and its sampler. */
  BindGroupLayout render;
  /** Light volume (storage), light density (sampled) and its sampler. */
  BindGroupLayout light;
  /** Light density (storage). */
  BindGroupLayout lightDensity;
  Sampler sampler;

  explicit RenderLayouts(const GpuContext& ctx);
};

class FluidSimulation {
 public:
  /** `storageBuffers`: number of storage buffers at @group(0) after the params uniform. */
  FluidSimulation(const GpuContext& ctx, const RenderLayouts& layouts, const SimParams& params, int storageBuffers);
  virtual ~FluidSimulation();

  virtual const char* name() const = 0;
  /** Grid tables written into the params uniform (DCGrid only). */
  virtual const GridTables* tables() const { return nullptr; }
  /** Blocking reset to the initial state. */
  virtual void reset() = 0;
  /** Records and submits one step (Simulation::updateSimulation) without waiting for it. */
  virtual void step() = 0;
  virtual std::vector<std::string> stats() const = 0;

  /** Records a params update before the next recorded commands. */
  void writeParams(const SimParams& params, const CameraState& camera);
  /** True while the last submitted step is running. */
  bool stepping();
  /** Submitted steps that have not finished yet (runs completion callbacks). */
  int stepsInFlight();
  /** True while the last submitted render is running. */
  bool rendering();
  /** Recompute the light volume before the next render. */
  void invalidateLight() { lightDirty_ = true; }
  /** Records and submits the raymarch into `out` (rgba8unorm, storage binding). */
  void render(const Texture& out);
  void waitIdle() { runner_.waitIdle(); }

 protected:
  /** Creates pipelines for every entry point of a WGSL module. */
  void buildPipelines(const std::string& source, const std::string& label);
  void bindBuffers(const std::vector<const Buffer*>& buffers);
  void run(const std::string& name, std::array<uint32_t, 3> workgroups, std::array<uint32_t, 4> args = {});
  void run(const std::string& name, uint32_t workgroups1d, std::array<uint32_t, 4> args = {}) {
    run(name, wg1d(workgroups1d), args);
  }
  uint64_t submitStep(std::function<void()> onComplete = {});
  /** Records the extinction bounds emptySpace() reads (empty-space skipping in the raymarch). */
  virtual void prepareEmptySpace() = 0;

  const GpuContext& ctx_;
  SimParams params_;
  Runner runner_;
  Buffer paramsBuffer_;

 private:
  const RenderLayouts& layouts_;
  BindGroupLayout groupLayout_;
  PipelineLayout computeLayout_, renderLayout_, lightLayout_, lightDensityLayout_;
  BindGroup group_;
  std::unordered_map<std::string, ComputePipeline> pipelines_;

  // Low-resolution sun transmittance volume (LightVolume in simulation.ts). Shadowing every smoke
  // sample by marching towards the sun is slow; sampling this volume costs one texture fetch.
  // It is built in two passes: light_density samples the grid once per voxel into densityTexture_,
  // then light_volume marches towards the sun through that texture.
  Texture lightTexture_, densityTexture_;
  std::array<uint32_t, 3> lightSize_{};
  uint32_t lightFactor_ = 1;
  BindGroup lightGroup_, densityGroup_, renderGroup_;
  bool lightDirty_ = true;

  uint64_t lastStep_ = 0, lastRender_ = 0;
  std::vector<uint64_t> stepsInFlight_;
};
