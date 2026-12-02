// Port of the CUDA uniform grid (cuda/src/uniformgrid/fluid_simulation_uniform.cu) to WebGPU
#include "uniformgrid.h"

#include <algorithm>
#include <cstdio>
#include <optional>

namespace {
uint32_t mipmapCells(int w, int h, int d) {
  uint32_t n = 0;
  for (int s = 1; w % s == 0 && h % s == 0 && d % s == 0; s *= 2) n += uint32_t(w * h * d / (s * s * s));
  return n;
}

}  // namespace

UniformGrid::UniformGrid(const GpuContext& ctx, const DCGridDesc& desc)
    : FluidSimulation(ctx, desc, 6), gx_(int(desc.size[0])), gy_(int(desc.size[1])), gz_(int(desc.size[2])) {
  numCells_ = uint32_t(gx_ * gy_ * gz_);
  numMipCells_ = mipmapCells(gx_, gy_, gz_);
  // Through Params, so the shader text does not depend on the size
  tables_.constants = {{"N", numCells_}, {"MIP", numMipCells_}};
  const int minDim = std::min({gx_, gy_, gz_});
  int cellSize = 2;
  mipmapLevels_ = 1;
  while (gx_ % cellSize == 0 && gy_ % cellSize == 0 && gz_ % cellSize == 0 && cellSize * 4 <= minDim) {
    mipmapLevels_++;
    cellSize *= 2;
  }

  const uint64_t sizes[6] = {
      numCells_,                                                    // density
      3ull * numCells_,                                             // velocity
      numMipCells_,                                                 // fluidity
      numMipCells_,                                                 // pressure
      std::max<uint64_t>(3ull * numCells_, 2ull * numMipCells_),    // temporary
      std::max<uint64_t>(1, uint64_t(desc.scalarCount) * numCells_), // extra scalar fields
  };
  for (uint64_t n : sizes) buffers_.push_back(storageBuffer(ctx, 4 * n));

  bindBuffers({&paramsBuffer_, &buffers_[0], &buffers_[1], &buffers_[2], &buffers_[3], &buffers_[4], &buffers_[5]});
}

std::string UniformGrid::gridSource() const {
  return embeddedFile("common.wgsl") + "\n" + embeddedFile("uniform.wgsl") + "\n" + userSource();
}

void UniformGrid::build() {
  builds_.push_back(createComputePipelines(ctx_, gridSource(), "uniform",
                                           [this](const std::string&) -> WGPUPipelineLayout { return computeLayout_; }));
}

std::array<uint32_t, 3> UniformGrid::wg(int level) const {
  return {uint32_t(((gx_ >> level) + 7) / 8), uint32_t(((gy_ >> level) + 7) / 8), uint32_t(((gz_ >> level) + 3) / 4)};
}

void UniformGrid::runLevel(const std::string& name, int level, std::array<uint32_t, 4> args) {
  run(name, wg(level), args);
}

void UniformGrid::recordReset() {
  for (auto& b : buffers_) runner_.fill(b);
  setFluidity();
  runner_.submit();
}

void UniformGrid::setFluidity() {
  for (int level = 0; level < mipmapLevels_; level++) runLevel("set_fluidity", level, {uint32_t(level)});
}

void UniformGrid::recordStep() {
  std::optional<ProfilePhase> phase;
  if (flags_.sourceMask) {
    phase.emplace("sources");
    runLevel("apply_sources", 0, {0});
  }
  phase.emplace("advection");
  // advectVelocity
  runLevel("advect_velocity", 0, {0});
  if (desc_.advection == DCGRID_ADVECTION_MACCORMACK)
    runLevel("maccormack_velocity", 0, {0});
  else
    runner_.copy(buffers_[4], 0, buffers_[1], 0, 12ull * numCells_);
  if (smokeBuoyancy()) runLevel("apply_smoke_buoyancy", 0, {0});
  if (userForce_) runLevel("apply_user_force", 0, {0});
  if (desc_.vorticityConfinement > 0) {
    phase.emplace("vorticity confinement");
    runLevel("calc_vorticity", 0, {0});
    runLevel("apply_vorticity", 0, {0});
  }
  phase.emplace("fluidity (set_fluidity)");
  setFluidity();
  phase.emplace("pressure solve");
  // project
  const uint32_t top = uint32_t(mipmapLevels_ - 1);
  runLevel("calc_divergence", 0, {0});
  for (int level = 1; level < mipmapLevels_; level++) runLevel("restrict_divergence", level, {uint32_t(level)});
  const uint32_t smoothing = desc_.pressureSmoothing ? desc_.pressureSmoothing : 1;
  const uint32_t coarse = desc_.pressureCoarseSmoothing ? desc_.pressureCoarseSmoothing : 2;
  for (uint32_t i = 0; i < coarse; i++) {
    runLevel("jacobi", int(top), {top, 0});
    runLevel("jacobi", int(top), {top, 1});
  }
  for (int level = mipmapLevels_ - 2; level >= 0; level--) {
    runLevel("prolongate", level, {uint32_t(level)});
    for (uint32_t i = 0; i < smoothing; i++) {
      runLevel("jacobi", level, {uint32_t(level), 0});
      runLevel("jacobi", level, {uint32_t(level), 1});
    }
  }
  runLevel("apply_pressure", 0, {0});
  phase.emplace("advection");
  // advectDensity
  if (desc_.advection == DCGRID_ADVECTION_MACCORMACK) {
    // Forward into temp [0, N), corrected into temp [N, 2N)
    const uint64_t n = 4ull * numCells_;
    for (uint32_t f = 0; f <= desc_.scalarCount; f++) {
      runLevel("maccormack_forward", 0, {f});
      runLevel("maccormack_correct", 0, {f});
      if (f == 0)
        runner_.copy(buffers_[4], n, buffers_[0], 0, n);
      else
        runner_.copy(buffers_[4], n, buffers_[5], (f - 1) * n, n);
    }
    return;
  }
  runLevel("advect_density", 0, {0});
  runner_.copy(buffers_[4], 0, buffers_[0], 0, 4ull * numCells_);
  // Extra scalar fields, up to three at a time through the temporary buffer
  for (uint32_t k = 0; k < desc_.scalarCount; k += 3) {
    const uint32_t n = std::min(3u, desc_.scalarCount - k);
    runLevel("advect_scalars", 0, {k, n});
    runner_.copy(buffers_[4], 0, buffers_[5], 4ull * k * numCells_, 4ull * n * numCells_);
  }
}

void UniformGrid::prepareEmptySpace() {
  // Bricks of 8³ cells, super bricks of 4³ bricks (see uniform.wgsl), 4³ threads per workgroup
  auto up = [](uint32_t a, uint32_t b) { return (a + b - 1) / b; };
  const uint32_t b[3] = {up(gx_, 8), up(gy_, 8), up(gz_, 8)};
  run("brick_extinction", {up(b[0], 4), up(b[1], 4), up(b[2], 4)});
  run("superbrick_extinction", {up(up(b[0], 4), 4), up(up(b[1], 4), 4), up(up(b[2], 4), 4)});
}

void UniformGrid::stats(DCGridStats& s) const {
  s.grid = DCGRID_GRID_UNIFORM;
  s.size[0] = uint32_t(gx_);
  s.size[1] = uint32_t(gy_);
  s.size[2] = uint32_t(gz_);
  s.cells = numCells_;
  s.levels = uint32_t(mipmapLevels_);
}

// ------------------------------------------------------------------ initial fields and checkpoints

std::string UniformGrid::initSource() const { return embeddedFile("uniform_init.wgsl"); }

void UniformGrid::runSetFields() { runInit("set_fields", wg(0)); }

std::vector<const Buffer*> UniformGrid::stateBuffers() const {
  std::vector<const Buffer*> buffers;
  for (const Buffer& b : buffers_) buffers.push_back(&b);
  return buffers;
}
