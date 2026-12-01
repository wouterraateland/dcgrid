#pragma once

#include <memory>
#include <optional>

#include "simulation.h"

class DCGridSimulation : public FluidSimulation {
 public:
  DCGridSimulation(const GpuContext& ctx, const RenderLayouts& layouts, const SimParams& params,
                   uint32_t maxNumBlocks);
  ~DCGridSimulation() override;

  const char* name() const override { return "DCGrid (adaptive)"; }
  const GridTables* tables() const override { return &tables_; }
  void reset() override;
  void step() override;
  std::vector<std::string> stats() const override;

 private:
  enum class Phase { Move, Refine };
  struct ScoreSnapshot {
    std::vector<float> subblockScores, blockScores;
    std::vector<uint32_t> loads;
  };
  struct PendingScores {
    uint64_t generation;
    std::unique_ptr<Buffer> staging;
    std::optional<ScoreSnapshot> result;
    /** Mapping was requested / finished (with or without a result). */
    bool reading = false, done = false;
  };

  void init();
  void accumulate(std::optional<uint32_t> fieldOffset);
  void advectVelocity();
  void advectDensity();
  void project();
  void weatherStep();
  /** Copies `words` from the start of the temporaries (TEMP) to `offset` in cellData. */
  void copyFromTemp(uint64_t offset, uint64_t words);

  std::shared_ptr<PendingScores> requestScores();
  /** Maps the staging buffer once the submission that fills it is done; then readScores. */
  void startRead(const std::shared_ptr<PendingScores>& p);
  void readScores(PendingScores& p, const void* data);
  /** Waits until no score readback can call back into this simulation. */
  void drainReads();
  void applyScores(Phase phase, ScoreSnapshot& scores);
  void adaptTopology();
  void adaptTopologySync();
  void prepareEmptySpace() override;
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
  std::optional<WeatherSettings> weather_;
  uint32_t mip2_ = 0;

  Buffer cellData_, apron_, blockPos_, links_, hash_, meta_, scores_, work_, surface_;

  uint32_t lastMoved_ = 0, lastRefined_ = 0;
  Phase phase_ = Phase::Move;
  std::shared_ptr<PendingScores> pending_;
  uint64_t generation_ = 0;
  int readsInFlight_ = 0;
};
