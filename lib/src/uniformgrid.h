#pragma once

#include "simulation.h"

class UniformGridSimulation : public FluidSimulation {
 public:
  UniformGridSimulation(const GpuContext& ctx, const RenderLayouts& layouts, const SimParams& params);
  ~UniformGridSimulation() override { waitIdle(); }

  const char* name() const override { return "Uniform grid"; }
  void reset() override;
  void step() override;
  std::vector<std::string> stats() const override;

 private:
  std::array<uint32_t, 3> wg(int level) const;
  void runLevel(const std::string& name, int level, std::array<uint32_t, 4> args);
  void adaptTopology();
  void prepareEmptySpace() override;

  int gx_, gy_, gz_;
  uint32_t numCells_, numMipCells_;
  int mipmapLevels_;
  /** density, velocity, fluidity, pressure, temporary */
  std::vector<Buffer> buffers_;
};
