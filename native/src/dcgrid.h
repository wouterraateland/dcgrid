#pragma once

#include <memory>
#include <optional>

#include "simulation.h"

class DCGridSimulation : public FluidSimulation {
 public:
  DCGridSimulation(const SimParams& params, uint32_t maxNumBlocks);
  ~DCGridSimulation() override { waitIdle(); }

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
  };

  void init();
  void accumulate(std::optional<uint32_t> fieldOffset);
  void advectVelocity();
  void advectDensity();
  void project();
  void weatherStep();

  std::shared_ptr<PendingScores> requestScores();
  void readScores(PendingScores& p);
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
  std::optional<WeatherSettings> weather_;
  uint32_t mip2_ = 0;

  Buffer cellData_, apron_, blockPos_, links_, hash_, meta_, scores_, work_, surface_;

  uint32_t lastMoved_ = 0, lastRefined_ = 0;
  Phase phase_ = Phase::Move;
  std::shared_ptr<PendingScores> pending_;
  uint64_t generation_ = 0;
};
