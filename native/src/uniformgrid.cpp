// Port of web/src/uniformgrid.ts (uniformgrid/fluid_simulation_uniform.cu)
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

const std::vector<std::string> ENTRY_POINTS = {
    "set_fluidity", "advect_velocity", "advect_density", "calc_divergence", "restrict_divergence",
    "jacobi",       "prolongate",      "apply_pressure", "render",          "light_density", "light_volume",
    "brick_extinction", "superbrick_extinction",
};

std::vector<VkDescriptorType> bindingTypes(int storageBuffers) {
  std::vector<VkDescriptorType> types = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER};
  types.insert(types.end(), storageBuffers, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
  return types;
}
}  // namespace

UniformGridSimulation::UniformGridSimulation(const SimParams& params)
    : FluidSimulation(params, bindingTypes(5)), gx_(params.gx), gy_(params.gy), gz_(params.gz) {
  numCells_ = uint32_t(gx_ * gy_ * gz_);
  numMipCells_ = mipmapCells(gx_, gy_, gz_);
  const int minDim = std::min({gx_, gy_, gz_});
  int cellSize = 2;
  mipmapLevels_ = 1;
  while (gx_ % cellSize == 0 && gy_ % cellSize == 0 && gz_ % cellSize == 0 && cellSize * 4 <= minDim) {
    mipmapLevels_++;
    cellSize *= 2;
  }

  const uint64_t sizes[5] = {
      numCells_,                                                    // density
      3ull * numCells_,                                             // velocity
      numMipCells_,                                                 // fluidity
      numMipCells_,                                                 // pressure
      std::max<uint64_t>(3ull * numCells_, 2ull * numMipCells_),    // temporary
  };
  for (uint64_t n : sizes) buffers_.push_back(storageBuffer(4 * n));

  const std::string code = "const N: u32 = " + std::to_string(numCells_) + "u;\nconst MIP: u32 = " +
                           std::to_string(numMipCells_) + "u;\n" + shaderSource("common.wgsl") + "\n" +
                           shaderSource("uniform.wgsl") + "\n" + shaderSource("raymarch.wgsl");
  buildPipelines(code, ENTRY_POINTS, "uniform");
  bindBuffers({&paramsBuffer_, &buffers_[0], &buffers_[1], &buffers_[2], &buffers_[3], &buffers_[4]});
}

std::array<uint32_t, 3> UniformGridSimulation::wg(int level) const {
  return {uint32_t(((gx_ >> level) + 7) / 8), uint32_t(((gy_ >> level) + 7) / 8), uint32_t(((gz_ >> level) + 3) / 4)};
}

void UniformGridSimulation::runLevel(const std::string& name, int level, std::array<uint32_t, 4> args) {
  run(name, wg(level), args);
}

void UniformGridSimulation::reset() {
  invalidateLight();
  for (auto& b : buffers_) runner_.fill(b);
  adaptTopology();
  runner_.submit();
  runner_.waitIdle();
}

void UniformGridSimulation::adaptTopology() {
  for (int level = 0; level < mipmapLevels_; level++) runLevel("set_fluidity", level, {uint32_t(level)});
}

void UniformGridSimulation::step() {
  CpuTimer timer("record and submit step");
  invalidateLight();
  std::optional<ProfilePhase> phase;
  phase.emplace("advection");
  // advectVelocity
  runLevel("advect_velocity", 0, {0});
  runner_.copy(buffers_[4], 0, buffers_[1], 0, 12ull * numCells_);
  phase.emplace("fluidity (set_fluidity)");
  adaptTopology();
  phase.emplace("pressure solve");
  // project
  const uint32_t top = uint32_t(mipmapLevels_ - 1);
  runLevel("calc_divergence", 0, {0});
  for (int level = 1; level < mipmapLevels_; level++) runLevel("restrict_divergence", level, {uint32_t(level)});
  for (int i = 0; i < 2; i++) {
    runLevel("jacobi", int(top), {top, 0});
    runLevel("jacobi", int(top), {top, 1});
  }
  for (int level = mipmapLevels_ - 2; level >= 0; level--) {
    runLevel("prolongate", level, {uint32_t(level)});
    runLevel("jacobi", level, {uint32_t(level), 0});
    runLevel("jacobi", level, {uint32_t(level), 1});
  }
  runLevel("apply_pressure", 0, {0});
  phase.emplace("advection");
  // advectDensity
  runLevel("advect_density", 0, {0});
  runner_.copy(buffers_[4], 0, buffers_[0], 0, 4ull * numCells_);
  submitStep();
}

void UniformGridSimulation::prepareEmptySpace() {
  // Bricks of 8³ cells, super bricks of 4³ bricks (see uniform.wgsl), 4³ threads per workgroup
  auto up = [](uint32_t a, uint32_t b) { return (a + b - 1) / b; };
  const uint32_t b[3] = {up(gx_, 8), up(gy_, 8), up(gz_, 8)};
  run("brick_extinction", {up(b[0], 4), up(b[1], 4), up(b[2], 4)});
  run("superbrick_extinction", {up(up(b[0], 4), 4), up(up(b[1], 4), 4), up(up(b[2], 4), 4)});
}

std::vector<std::string> UniformGridSimulation::stats() const {
  char line[128];
  snprintf(line, sizeof line, "Cells: %d×%d×%d = %.2fM", gx_, gy_, gz_, numCells_ / 1e6);
  return {line, "Multigrid levels: " + std::to_string(mipmapLevels_)};
}
