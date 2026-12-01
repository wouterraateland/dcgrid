#pragma once

#include <memory>
#include <optional>

#include <dcgrid/webgpu.h>

#include "layout.h"
#include "simulation.h"
#include "weather.h"

class AdaptiveGrid : public FluidSimulation {
 public:
  AdaptiveGrid(const GpuContext& ctx, const DCGridDesc& desc);

  const char* name() const override { return "DCGrid (adaptive)"; }
  /**
   * Levels for a domain size: with every level a whole number of cells along each axis (divisible),
   * or limited by the smallest size only. At most MAX_LEVELS.
   */
  static uint32_t levelsFor(const uint32_t size[3], bool divisible);
  /** Blocks that cover the coarsest of `levels` levels. */
  static uint32_t coarseBlocks(const uint32_t size[3], uint32_t levels);
  /** The adaptive fields of dcgridQueryLimitsWebGPU, for buffers of at most `maxBuffer` bytes. */
  static DCGridLimits limits(const DCGridDesc& desc, uint64_t maxBuffer);
  void stats(DCGridStats& s) const override;

 protected:
  const GridTables* tables() const override { return &tables_; }
  std::string gridSource() const override;
  void build() override;
  void recordReset() override;
  bool advanceInit() override;
  void recordStep() override;
  void afterStep() override { startRead(pending_); }
  bool readbackPending() const override { return pending_ && pending_->reading && !pending_->done; }
  void updateFluidity() override;
  void prepareEmptySpace() override;
  std::string initSource() const override;
  void runSetFields() override;
  void beginFieldInit() override;
  std::vector<const Buffer*> stateBuffers() const override;
  nlohmann::json hostState() const override;
  void restoreHostState(const nlohmann::json& j) override;

 private:
  enum class Phase { Move, Refine };
  struct ScoreSnapshot {
    std::vector<float> subblockScores, blockScores;
    std::vector<uint32_t> loads;
  };
  /** A score readback. The map callback only touches this (kept alive by the callback). */
  struct PendingScores {
    uint64_t generation;
    std::unique_ptr<Buffer> staging;
    /** Mapped words (scores, then the block loads), empty if mapping failed. */
    std::vector<float> data;
    /** Mapping was requested / finished. */
    bool reading = false, done = false;
  };

  void accumulate(std::optional<uint32_t> fieldOffset);
  void advectVelocity();
  void advectDensity();
  /** Advects the extra scalar fields (DCGridDesc.scalarCount). */
  void advectScalars();
  void project();
  /** Vorticity confinement (when its strength is above zero). */
  void confineVorticity();
  void weatherStep();
  void setTerrain(const DCGridTerrainMap* terrain) override;
  /** The initial surface buffer: the caller's terrain or the procedural one. */
  std::vector<float> surface() const;
  /** Copies `words` from `from` words into the temporaries (TEMP) to `offset` in cellData. */
  void copyFromTemp(uint64_t offset, uint64_t words, uint64_t from = 0);
  /** MacCormack advection of a scalar field (0: density, 1 + k: extra field k) stored at `offset`. */
  void advectMacCormack(uint32_t field, uint64_t offset);

  std::shared_ptr<PendingScores> requestScores();
  /** Maps the staging buffer once the submission that fills it is done. */
  void startRead(const std::shared_ptr<PendingScores>& p);
  /** The scores of a finished readback of the current topology, if any. */
  std::optional<ScoreSnapshot> takeScores(PendingScores& p);
  void applyScores(Phase phase, ScoreSnapshot& scores);
  void adaptTopology();
  uint32_t moveBlocks(ScoreSnapshot& scores);
  uint32_t refineSubblocks(ScoreSnapshot& scores);

  GridTables tables_;
  uint32_t M_ = 0;
  int levels_ = 0;
  int sparseLevels_ = 0;
  std::vector<uint32_t> fullBlocksLevel_, maxNumBlocksLevel_, levelOffsets_, blockLoads_, moveLimit_;
  std::array<int, 3> size_;
  /** Offsets and sizes in the storage buffers (dcgrid_layout.json), in 4-byte words. */
  std::optional<BufferLayout> L_;
  bool weather_ = false;
  /** Weather scenes advect the density field once a source has added smoke (since the reset). */
  bool weatherSmoke_ = false;
  /** Weather settings at creation (the initial terrain surface). */
  DCGridWeatherDesc weatherInit_{};
  /** A terrain of the caller's (dcgridSetTerrain), resampled to the finest columns. */
  std::optional<TerrainMaps> terrain_;
  uint32_t mip2_ = 0;

  Buffer cellData_, apron_, blockPos_, links_, hash_, scores_, work_, surface_;

  uint32_t lastMoved_ = 0, lastRefined_ = 0;
  Phase phase_ = Phase::Move;
  std::shared_ptr<PendingScores> pending_;
  uint64_t generation_ = 0;
  /** Initialization after a reset: 5 rounds of moves and refinements. */
  int initRound_ = 0;
  std::shared_ptr<PendingScores> initPending_;
};
