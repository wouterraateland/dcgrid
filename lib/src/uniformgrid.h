#pragma once

#include "simulation.h"

class UniformGrid : public FluidSimulation {
 public:
  UniformGrid(const GpuContext& ctx, const DCGridDesc& desc);

  const char* name() const override { return "Uniform grid"; }
  void stats(DCGridStats& s) const override;

 protected:
  std::string gridSource() const override;
  void build() override;
  void recordReset() override;
  void recordStep() override;
  void updateFluidity() override { setFluidity(); }
  void prepareEmptySpace() override;
  std::string initSource() const override;
  void runSetFields() override;
  std::vector<const Buffer*> stateBuffers() const override;
  const GridTables* tables() const override { return &tables_; }

 private:
  std::array<uint32_t, 3> wg(int level) const;
  void runLevel(const std::string& name, int level, std::array<uint32_t, 4> args);
  void setFluidity();

  int gx_, gy_, gz_;
  uint32_t numCells_, numMipCells_;
  /** Only the size constants (N, MIP) */
  GridTables tables_;
  int mipmapLevels_;
  /** density, velocity, fluidity, pressure, temporary, extra scalar fields */
  std::vector<Buffer> buffers_;
};
