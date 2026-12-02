// Port of the CUDA DCGrid (cuda/src/dcgrid/fluid_simulation_dcgrid.cu) to WebGPU
#include "dcgrid.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

#include "api.h"
#include "weather.h"

namespace {
constexpr uint32_t BW = 4;
constexpr uint32_t BV = 64;
constexpr uint32_t NOT_FOUND = 0xffffffffu;

uint32_t iDivUp(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

/**
 * Indices in [start, start + count) whose score passes `valid`, the best `k` of them in order
 * (ascending or descending), like std::nth_element followed by a sort of the k best.
 */
template <typename Valid>
std::vector<uint32_t> selectBest(const std::vector<float>& scores, uint32_t start, uint32_t count, uint32_t k,
                                 Valid valid, bool ascending) {
  std::vector<uint32_t> idx;
  for (uint32_t i = start; i < start + count; i++)
    if (valid(scores[i])) idx.push_back(i);
  auto less = [&](uint32_t a, uint32_t b) { return ascending ? scores[a] < scores[b] : scores[a] > scores[b]; };
  if (idx.size() > k) {
    std::nth_element(idx.begin(), idx.begin() + k, idx.end(), less);
    idx.resize(k);
  }
  std::sort(idx.begin(), idx.end(), less);
  return idx;
}

}  // namespace

uint32_t AdaptiveGrid::levelsFor(const uint32_t size[3], bool divisible) {
  // Each level halves the cells; a level needs a whole cell count along every axis (divisible) and
  // a block of 4³ of its cells along the smallest one
  const uint32_t minDim = std::min({size[0], size[1], size[2]});
  uint32_t levels = 1;
  for (uint32_t cell = 2; levels < MAX_LEVELS && cell * BW <= minDim; cell *= 2) {
    if (divisible && (size[0] % cell || size[1] % cell || size[2] % cell)) break;
    levels++;
  }
  return levels;
}

uint32_t AdaptiveGrid::coarseBlocks(const uint32_t size[3], uint32_t levels) {
  uint32_t n = 1;
  for (int i = 0; i < 3; i++) n *= iDivUp(size[i], (1u << (levels - 1)) * BW);
  return n;
}

DCGridLimits AdaptiveGrid::limits(const DCGridDesc& desc, uint64_t maxBuffer) {
  DCGridLimits l{};
  l.levels = levelsFor(desc.size, true);
  l.maxLevels = levelsFor(desc.size, false);
  const uint32_t unit = 1u << (l.maxLevels - 1);
  for (int i = 0; i < 3; i++) l.paddedSize[i] = (desc.size[i] + unit - 1) / unit * unit;
  l.minBlocks = coarseBlocks(desc.size, l.levels);
  // Blocks the largest buffer can hold: its words per block from the layout at M = 1 and 2
  const auto json = nlohmann::json::parse(embeddedFile("dcgrid_layout.json"));
  const bool weather = hasWeather(desc);
  auto layout = [&](uint64_t M) {
    return BufferLayout(json, {{"M", M}, {"NC", M * BV}, {"SNC", desc.scalarCount * M * BV}}, weather);
  };
  const BufferLayout one = layout(1), two = layout(2);
  uint64_t blocks = 0xffffffffu;
  for (const char* buffer : {"cellData", "apron", "blockPos", "links", "hash", "scores", "work"}) {
    const uint64_t perBlock = two.words(buffer) - one.words(buffer), fixed = one.words(buffer) - perBlock;
    if (perBlock && maxBuffer / 4 > fixed) blocks = std::min(blocks, (maxBuffer / 4 - fixed) / perBlock);
  }
  l.maxBlocks = uint32_t(blocks);
  return l;
}

AdaptiveGrid::AdaptiveGrid(const GpuContext& ctx, const DCGridDesc& desc)
    : FluidSimulation(ctx, desc, 8), size_{int(desc.size[0]), int(desc.size[1]), int(desc.size[2])} {
  const uint32_t maxNumBlocks = desc.maxBlocks;
  const int levels = int(levelsFor(desc.size, true));
  levels_ = levels;

  fullBlocksLevel_.resize(levels);
  maxNumBlocksLevel_.resize(levels);
  levelOffsets_.resize(levels);
  for (int level = 0, cs = 1; level < levels; level++, cs *= 2) {
    uint32_t n = 1;
    for (int s : size_) n *= iDivUp(uint32_t(s), uint32_t(cs) * BW);
    fullBlocksLevel_[level] = n;
  }
  if (maxNumBlocks < fullBlocksLevel_[levels - 1])
    throw std::invalid_argument("Too few blocks to fill lowest resolution (" + std::to_string(maxNumBlocks) + " / " +
                             std::to_string(fullBlocksLevel_[levels - 1]) + ").");

  maxNumBlocksLevel_[levels - 1] = fullBlocksLevel_[levels - 1];
  uint32_t blocksLeft = maxNumBlocks - maxNumBlocksLevel_[levels - 1];
  for (int level = levels - 2; level >= 0; level--) {
    maxNumBlocksLevel_[level] = std::min(blocksLeft / uint32_t(level + 1), fullBlocksLevel_[level]);
    blocksLeft -= maxNumBlocksLevel_[level];
  }
  if (maxNumBlocksLevel_[0] == 0) throw std::invalid_argument("Too few blocks to reach highest resolution.");

  // Only allocate the blocks the levels can use
  M_ = std::accumulate(maxNumBlocksLevel_.begin(), maxNumBlocksLevel_.end(), 0u);
  levelOffsets_[0] = 0;
  for (int level = 1; level < levels; level++) levelOffsets_[level] = levelOffsets_[level - 1] + maxNumBlocksLevel_[level - 1];

  sparseLevels_ = 0;
  for (int level = 0; level < levels; level++)
    if (maxNumBlocksLevel_[level] < fullBlocksLevel_[level]) sparseLevels_ = level + 1;

  tables_.maxNumBlocks = M_;
  tables_.levels = uint32_t(levels);
  tables_.sparseLevels = uint32_t(sparseLevels_);
  for (int level = 0; level < levels; level++) {
    tables_.levelOffsets[level] = levelOffsets_[level];
    tables_.maxNumBlocksLevel[level] = maxNumBlocksLevel_[level];
    tables_.fullBlocksLevel[level] = fullBlocksLevel_[level];
    tables_.hashTableSize[level] = 4 * maxNumBlocksLevel_[level];
    tables_.hashTableOffset[level] = level == 0 ? 0 : tables_.hashTableOffset[level - 1] + tables_.hashTableSize[level - 1];
  }

  const uint64_t M = M_;
  weather_ = hasWeather(desc);
  weatherInit_ = weatherOf(desc);
  mip2_ = uint32_t(mipmapCells2d(size_[0], size_[2]));
  L_.emplace(nlohmann::json::parse(embeddedFile("dcgrid_layout.json")),
             std::unordered_map<std::string, uint64_t>{{"M", M}, {"NC", M * BV}, {"SNC", desc.scalarCount * M * BV}},
             weather_);
  // Sizes and offsets reach the shaders through Params, so the shader text does not depend on them
  auto constant = [&](const std::string& name, uint64_t value) {
    if (value > UINT32_MAX) throw std::invalid_argument("The grid is too large: " + name + " exceeds 32 bits");
    tables_.constants.emplace_back(name, uint32_t(value));
  };
  constant("M", M);
  constant("NC", M * BV);
  constant("MIP2", mip2_);
  for (const auto& r : L_->regions()) constant(r.name, r.offset);
  auto storage = [&](const char* buffer) { return storageBuffer(ctx, 4 * L_->words(buffer), buffer); };
  cellData_ = storage("cellData");
  surface_ = storageBuffer(ctx, 4 * (weather_ ? uint64_t(S_FIELDS) * mip2_ : 4), "surface");
  apron_ = storage("apron");
  blockPos_ = storage("blockPos");
  links_ = storage("links");
  hash_ = storage("hash");
  scores_ = storage("scores");
  work_ = storage("work");

  bindBuffers({&paramsBuffer_, &cellData_, &apron_, &blockPos_, &links_, &hash_, &scores_, &work_, &surface_});
}

std::string AdaptiveGrid::gridSource() const {
  return embeddedFile("common.wgsl") + "\n" + embeddedFile("dcgrid_common.wgsl") + "\n" +
         embeddedFile("dcgrid.wgsl") + "\n" + embeddedFile("weather.wgsl") + "\n" + userSource();
}

void AdaptiveGrid::build() {
  auto layout = [this](const std::string&) -> WGPUPipelineLayout { return computeLayout_; };
  builds_.push_back(createComputePipelines(ctx_, gridSource(), "dcgrid", layout));
  const std::string prefix = embeddedFile("common.wgsl") + "\n" + embeddedFile("dcgrid_common.wgsl") + "\n";
  builds_.push_back(createComputePipelines(ctx_, prefix + embeddedFile("dcgrid_atomic.wgsl"), "dcgrid_atomic", layout));
}

std::vector<float> AdaptiveGrid::surface() const {
  return buildSurface(weatherInit_, size_[0], size_[2], int(std::lround(10000 / desc_.cellSize)),
                      terrain_ ? &*terrain_ : nullptr);
}

void AdaptiveGrid::setTerrain(const DCGridTerrainMap* terrain) {
  if (!weather_) throw std::invalid_argument("Terrains need the weather extension");
  if (terrain)
    terrain_ = resampleTerrain(*terrain, size_[0], size_[2]);
  else
    terrain_.reset();
  // A reset still to be recorded writes the surface itself
  if (resetRecorded()) {
    const std::vector<float> s = surface();
    runner_.write(surface_, 0, s.data(), 4 * s.size());
  }
  solidsChanged();
}

void AdaptiveGrid::recordReset() {
  generation_++;
  weatherSmoke_ = false;
  pending_.reset();
  initPending_.reset();
  initRound_ = 0;
  phase_ = Phase::Move;
  const uint32_t M = M_;
  const BufferLayout& L = *L_;
  runner_.fill(hash_, 0, WGPU_WHOLE_SIZE, 0xffffffffu);
  std::vector<int32_t> pos(L.words("blockPos"), 0);
  for (uint32_t i = 0; i < M; i++) pos[4 * i + 3] = 255;
  runner_.write(blockPos_, 0, pos.data(), 4 * pos.size());
  runner_.fill(links_, 0, WGPU_WHOLE_SIZE, NOT_FOUND);
  runner_.fill(links_, 4 * L.offset("FLAGS"), 4 * L.size("FLAGS"), 0);

  blockLoads_.assign(levels_, 0);
  for (int l = 0; l < levels_; l++) blockLoads_[l] = maxNumBlocksLevel_[l] == fullBlocksLevel_[l] ? maxNumBlocksLevel_[l] : 0;
  moveLimit_.assign(levels_, 0);
  // The block loads and the free list follow the links (LOADS, then FREE)
  std::vector<uint32_t> meta(L.size("LOADS") + L.size("FREE"), 0);
  for (int l = 0; l < levels_; l++) meta[l] = blockLoads_[l];
  for (uint32_t i = 0; i < M; i++) meta[L.size("LOADS") + i] = i;
  runner_.write(links_, 4 * L.offset("LOADS"), meta.data(), 4 * meta.size());

  runner_.fill(cellData_);
  runner_.fill(apron_);
  if (weather_) {
    const std::vector<float> s = surface();
    runner_.write(surface_, 0, s.data(), 4 * s.size());
  }
  run("init_apron_indices", iDivUp(M_, 64));
  // Allocate fully allocatable levels in ordered fashion
  for (int level = sparseLevels_; level < levels_; level++) {
    const uint32_t extent = BW << level;
    std::array<uint32_t, 3> r;
    for (int i = 0; i < 3; i++) r[i] = iDivUp(iDivUp(uint32_t(size_[i]), extent), 4);
    run("activate_level", r, {uint32_t(level)});
  }
  runner_.submit();
}

bool AdaptiveGrid::advanceInit() {
  // Five rounds of a move and a refinement, each from scores read back after the previous one
  constexpr int ROUNDS = 10;
  if (initPending_) {
    if (!initPending_->done) return false;
    auto scores = takeScores(*initPending_);
    if (scores) applyScores(initRound_ % 2 == 0 ? Phase::Move : Phase::Refine, *scores);
    initPending_.reset();
    initRound_++;
  }
  if (initRound_ == ROUNDS) {
    runner_.submit();
    return true;
  }
  initPending_ = requestScores();
  runner_.submit();
  startRead(initPending_);
  return false;
}

void AdaptiveGrid::updateFluidity() { run("update_fluidity", M_); }

/** Averages fine cells into the coarse cells of refined subblocks; velocity or a scalar field offset. */
void AdaptiveGrid::accumulate(std::optional<uint32_t> fieldOffset) {
  for (int level = 0; level < levels_ - 1; level++)
    run("accumulate", iDivUp(maxNumBlocksLevel_[level] * 8, 64),
        fieldOffset ? std::array<uint32_t, 4>{uint32_t(level), 1, *fieldOffset, 0}
                    : std::array<uint32_t, 4>{uint32_t(level), 0, 0, 0});
}

void AdaptiveGrid::advectVelocity() {
  ProfilePhase phase("advection");
  run("advect_velocity", M_);
  if (desc_.advection == DCGRID_ADVECTION_MACCORMACK) {
    // Coarse cells of the forward result, which the correction samples
    const uint32_t temp = uint32_t(L_->offset("TEMP"));
    for (int level = 0; level < levels_ - 1; level++)
      run("accumulate", iDivUp(maxNumBlocksLevel_[level] * 8, 64), {uint32_t(level), 2, temp, 0});
    run("maccormack_velocity", M_);
  } else {
    copyFromTemp(L_->offset("VEL"), L_->size("VEL"));
  }
  accumulate(std::nullopt);
}

void AdaptiveGrid::advectMacCormack(uint32_t field, uint64_t offset) {
  const uint64_t NC = uint64_t(M_) * BV;
  run("maccormack_forward", M_, {field});
  accumulate(uint32_t(L_->offset("TEMP")));
  run("maccormack_correct", M_, {field});
  copyFromTemp(offset, NC, NC);
  accumulate(uint32_t(offset));
}

void AdaptiveGrid::advectDensity() {
  ProfilePhase phase("advection");
  if (desc_.advection == DCGRID_ADVECTION_MACCORMACK) return advectMacCormack(0, L_->offset("DENSITY"));
  run("advect_density", M_);
  copyFromTemp(L_->offset("DENSITY"), L_->size("DENSITY"));
  accumulate(uint32_t(L_->offset("DENSITY")));
}

void AdaptiveGrid::advectScalars() {
  const uint32_t count = desc_.scalarCount;
  if (count == 0) return;
  ProfilePhase phase("advection");
  const uint64_t NC = uint64_t(M_) * BV, first = L_->offset("SCALARS");
  if (desc_.advection == DCGRID_ADVECTION_MACCORMACK) {
    for (uint32_t k = 0; k < count; k++) advectMacCormack(k + 1, first + k * NC);
    return;
  }
  // Up to three fields at a time through the temporaries
  for (uint32_t k = 0; k < count; k += 3) {
    const uint32_t n = std::min(3u, count - k);
    run("advect_scalars", M_, {k, n});
    copyFromTemp(first + k * NC, n * NC);
  }
  for (uint32_t k = 0; k < count; k++) accumulate(uint32_t(first + k * NC));
}

void AdaptiveGrid::copyFromTemp(uint64_t offset, uint64_t words, uint64_t from) {
  runner_.copy(cellData_, 4 * (L_->offset("TEMP") + from), cellData_, 4 * offset, 4 * words);
}

void AdaptiveGrid::project() {
  ProfilePhase phase("pressure solve");
  run("calc_divergence", M_);
  accumulate(uint32_t(L_->offset("DIV")));
  const uint32_t top = uint32_t(levels_ - 1);
  const uint32_t smoothing = desc_.pressureSmoothing ? desc_.pressureSmoothing : 5;
  const uint32_t coarse = desc_.pressureCoarseSmoothing ? desc_.pressureCoarseSmoothing : 5;
  for (uint32_t i = 0; i < coarse; i++) {
    run("jacobi", maxNumBlocksLevel_[top], {top, 0});
    run("jacobi", maxNumBlocksLevel_[top], {top, 1});
  }
  for (int level = levels_ - 2; level >= 0; level--) {
    run("prolongate", maxNumBlocksLevel_[level], {uint32_t(level)});
    for (uint32_t i = 0; i < smoothing; i++) {
      run("jacobi", maxNumBlocksLevel_[level], {uint32_t(level), 0});
      run("jacobi", maxNumBlocksLevel_[level], {uint32_t(level), 1});
    }
  }
  run("apply_pressure", M_);
  accumulate(std::nullopt);
}

// ------------------------------------------------------------ adaptation
//
// As in the WebGPU port, scores are read back asynchronously: requested in one step and applied in
// a later one. Only the adaptation changes the grid topology and at most one readback is in flight,
// so the scores always describe the current topology. Moves and refinements alternate.

std::shared_ptr<AdaptiveGrid::PendingScores> AdaptiveGrid::requestScores() {
  const BufferLayout& L = *L_;
  const float* w = desc_.criterionWeights;
  const bool weighted = std::any_of(w, w + DCGRID_CRITERION_COUNT, [](float x) { return x != 0; });
  if (weighted ? w[DCGRID_CRITERION_VORTICITY] != 0 : desc_.criterion == DCGRID_CRITERION_VORTICITY)
    run("calc_vorticity", M_);
  run("calc_subblock_scores", iDivUp(8 * M_, 64));
  if (fieldInit_ && fieldInit_->started) runInit("add_field_scores", wg1d(iDivUp(8 * M_, 64)));
  run("accumulate_subblock_scores", iDivUp(M_, 64));
  auto p = std::make_shared<PendingScores>();
  p->generation = generation_;
  const uint64_t scoreWords = L.words("scores");
  p->staging = std::make_unique<Buffer>(ctx_, 4 * (scoreWords + L.size("LOADS")),
                                        WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, "score readback");
  runner_.copy(scores_, 0, *p->staging, 0, 4 * scoreWords);
  runner_.copy(links_, 4 * L.offset("LOADS"), *p->staging, 4 * scoreWords, 4 * L.size("LOADS"));
  return p;
}

void AdaptiveGrid::startRead(const std::shared_ptr<PendingScores>& p) {
  if (!p || p->reading) return;
  p->reading = true;
  WGPUBufferMapCallbackInfo info = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
  info.mode = WGPUCallbackMode_AllowProcessEvents;
  info.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void* holder, void*) {
    std::unique_ptr<std::shared_ptr<PendingScores>> pending(static_cast<std::shared_ptr<PendingScores>*>(holder));
    PendingScores& ps = **pending;
    if (status == WGPUMapAsyncStatus_Success) {
      CpuTimer timer("adaptation: read scores from mapped staging buffer");
      const auto* words = static_cast<const float*>(wgpuBufferGetConstMappedRange(ps.staging->buffer, 0, ps.staging->size));
      ps.data.assign(words, words + ps.staging->size / 4);
    }
    ps.staging.reset();
    ps.done = true;
  };
  info.userdata1 = new std::shared_ptr<PendingScores>(p);
  wgpuBufferMapAsync(p->staging->buffer, WGPUMapMode_Read, 0, p->staging->size, info);
}

std::optional<AdaptiveGrid::ScoreSnapshot> AdaptiveGrid::takeScores(PendingScores& p) {
  if (!p.done || p.data.empty() || p.generation != generation_) return std::nullopt;
  const BufferLayout& L = *L_;
  const float* scores = p.data.data();
  const uint32_t* loads = reinterpret_cast<const uint32_t*>(scores + L.words("scores"));
  auto region = [&](const char* name) {
    const float* begin = scores + L.offset(name);
    return std::vector<float>(begin, begin + L.size(name));
  };
  ScoreSnapshot s;
  s.subblockScores = region("SUBBLOCK_SCORES");
  s.blockScores = region("BLOCK_SCORES");
  s.loads.assign(loads, loads + levels_);
  p.data.clear();
  return s;
}

void AdaptiveGrid::applyScores(Phase phase, ScoreSnapshot& scores) {
  blockLoads_ = scores.loads;
  runner_.fill(links_, 4 * L_->offset("FLAGS"), 4 * L_->size("FLAGS"));
  uint32_t touched;
  if (phase == Phase::Move) {
    touched = moveBlocks(scores);
    lastMoved_ = touched;
    if (touched > 0) {
      run("fill_hash", iDivUp(8 * M_, 64));
      run("refill_hash_table", iDivUp(M_, 64));
    }
  } else {
    touched = refineSubblocks(scores);
    lastRefined_ = touched;
  }
  if (touched > 0) {
    run("refresh_apron_indices", M_);
    for (int level = levels_ - 2; level >= 0; level--) run("propagate_values", touched, {uint32_t(level), touched});
  }
}

void AdaptiveGrid::adaptTopology() {
  ProfilePhase phase("adaptation");
  if (pending_ && pending_->done) {
    if (auto scores = takeScores(*pending_)) {
      applyScores(phase_, *scores);
      phase_ = phase_ == Phase::Move ? Phase::Refine : Phase::Move;
    }
    pending_.reset();
  }
  if (!pending_) pending_ = requestScores();
}

uint32_t AdaptiveGrid::moveBlocks(ScoreSnapshot& s) {
  CpuTimer timer("adaptation: select blocks to move (selectBest)");
  std::vector<uint32_t> moveList, destList;
  auto nonNegative = [](float x) { return x >= 0; };
  for (int level = 0; level < levels_ - 1; level++) {
    // Determine max blocks to move
    const uint32_t d0 = maxNumBlocksLevel_[level];
    const uint32_t d1 = 8 * maxNumBlocksLevel_[level + 1];
    int64_t l = std::min<int64_t>({d0, d1, blockLoads_[level], int64_t(fullBlocksLevel_[level]) - blockLoads_[level]});
    if (moveLimit_[level] > 0) l = std::min<int64_t>(l, moveLimit_[level]);
    if (l <= 0) continue;

    // l lowest scoring blocks (negative scores never move)
    auto moveCandidates = selectBest(s.blockScores, levelOffsets_[level], d0, uint32_t(l), nonNegative, true);
    // l highest scoring parent subblocks
    auto destCandidates = selectBest(s.subblockScores, 8 * levelOffsets_[level + 1], d1, uint32_t(l), nonNegative, false);

    size_t matches = 0;
    const size_t n = std::min<size_t>({size_t(l), moveCandidates.size(), destCandidates.size()});
    while (matches < n && s.blockScores[moveCandidates[matches]] >= 0 &&
           s.blockScores[moveCandidates[matches]] < s.subblockScores[destCandidates[matches]]) {
      // Prevent the block containing the destination subblock from being moved
      s.blockScores[destCandidates[matches] / 8] = -std::numeric_limits<float>::infinity();
      moveList.push_back(moveCandidates[matches]);
      destList.push_back(destCandidates[matches]);
      matches++;
    }
    // Limit the next round to about this one's matches, with slack to grow: 1.2 × matches alone
    // rounds down to the same count below 5 matches, and a round that matched one block then never
    // moved more than one again
    moveLimit_[level] = uint32_t(std::ceil(matches * 1.2)) + 64;
  }

  if (!moveList.empty()) {
    const uint64_t bytes = 4 * moveList.size();
    runner_.write(work_, 4 * L_->offset("MOVE"), moveList.data(), bytes);
    runner_.write(work_, 4 * L_->offset("DEST"), destList.data(), bytes);
    runner_.write(work_, 4 * L_->offset("TOUCHED"), moveList.data(), bytes);
    run("move_blocks", iDivUp(uint32_t(moveList.size()), 64), {uint32_t(moveList.size())});
  }
  return uint32_t(moveList.size());
}

uint32_t AdaptiveGrid::refineSubblocks(ScoreSnapshot& s) {
  CpuTimer timer("adaptation: select subblocks to refine (selectBest)");
  std::vector<uint32_t> toRefine;
  for (int level = 1; level < levels_; level++) {
    const int64_t refineLimit =
        std::max<int64_t>(0, std::min<int64_t>(int64_t(maxNumBlocksLevel_[level - 1]) - blockLoads_[level - 1],
                                               8 * int64_t(blockLoads_[level]) - blockLoads_[level - 1]));
    if (refineLimit == 0) continue;
    const uint32_t start = 8 * levelOffsets_[level];
    auto candidates = selectBest(s.subblockScores, start, 8 * maxNumBlocksLevel_[level], uint32_t(refineLimit),
                                 [](float x) { return x > 1e-4f; }, false);
    toRefine.insert(toRefine.end(), candidates.begin(), candidates.end());
  }
  if (!toRefine.empty()) {
    runner_.write(work_, 4 * L_->offset("DEST"), toRefine.data(), 4 * toRefine.size());
    run("refine_subblocks", iDivUp(uint32_t(toRefine.size()), 64), {uint32_t(toRefine.size()), 0});
  }
  return uint32_t(toRefine.size());
}

void AdaptiveGrid::recordStep() {
  if (weather_) return weatherStep();
  if (flags_.sourceMask) {
    ProfilePhase phase("sources");
    run("apply_sources", M_);
  }
  advectVelocity();
  if (smokeBuoyancy()) run("apply_smoke_buoyancy", M_);
  if (userForce_) run("apply_user_force", M_);
  confineVorticity();
  adaptTopology();
  project();
  advectDensity();
  advectScalars();
}

void AdaptiveGrid::confineVorticity() {
  if (!(desc_.vorticityConfinement > 0)) return;
  ProfilePhase phase("vorticity confinement");
  run("calc_vorticity", M_);
  run("apply_vorticity", M_);
  accumulate(std::nullopt);
}

/** Simulation::updateSimulation of the weather code (before smoke-only stripping). */
void AdaptiveGrid::weatherStep() {
  const uint32_t M = M_;
  const uint64_t NC = uint64_t(M) * BV;
  const uint64_t W0 = L_->offset("W0");
  std::optional<ProfilePhase> phase;
  phase.emplace("weather physics");
  // Sources add smoke (the density field, advected below once there is any) and velocity
  if (flags_.sourceMask) {
    run("apply_sources", M);
    weatherSmoke_ = true;
  }
  run("apply_emission", M);
  advectVelocity();
  run("apply_buoyancy", M);
  if (smokeBuoyancy()) run("apply_smoke_buoyancy", M);
  if (userForce_) run("apply_user_force", M);
  confineVorticity();
  adaptTopology();
  project();

  phase.emplace("advection");
  // Advect temperature, vapor, cloud (3 fields), then ice and ash (2 fields) through the temporaries
  for (auto [first, count] : {std::pair<uint32_t, uint32_t>{0, 3}, {3, 2}}) {
    run("advect_quantities", M, {first, count});
    copyFromTemp(W0 + first * NC, count * NC);
  }
  for (uint32_t f = 0; f < 5; f++) accumulate(uint32_t(W0 + f * NC));

  phase.emplace("weather physics");
  run("calc_precipitation_transport", M);
  run("apply_precipitation_transport", M);
  accumulate(uint32_t(W0 + 5 * NC));
  run("apply_state_transitions", M);
  if (weatherSmoke_) advectDensity();
  advectScalars();

  // Terrain::update
  phase.emplace("terrain surface");
  const uint32_t gx = uint32_t(size_[0]), gz = uint32_t(size_[2]);
  const std::array<uint32_t, 3> wg2 = {iDivUp(gx, 8), iDivUp(gz, 8), 1};
  run("gather_slice", wg2);
  run("surface_advect", wg2);
  run("surface_flush", wg2);
  run("surface_diffuse", wg2);
  run("surface_flush", wg2);
  run("surface_state", wg2);
  for (int level = 1; level < levels_; level++)
    run("surface_mip", {iDivUp(gx >> level, 8), iDivUp(gz >> level, 8), 1}, {uint32_t(level)});
}

void AdaptiveGrid::prepareEmptySpace() {
  run("block_extinction", M_);
  run("block_extinction_apron", iDivUp(M_, 64));
  for (int level = 1; level < levels_; level++)
    run("block_extinction_up", iDivUp(maxNumBlocksLevel_[level], 64), {uint32_t(level)});
}

void AdaptiveGrid::stats(DCGridStats& s) const {
  s.grid = DCGRID_GRID_ADAPTIVE;
  for (int i = 0; i < 3; i++) s.size[i] = uint32_t(size_[i]);
  s.blocks = M_;
  s.cells = uint64_t(M_) * BV;
  s.levels = uint32_t(levels_);
  for (int l = 0; l < levels_ && l < 8; l++) {
    s.levelBlocks[l] = l < int(blockLoads_.size()) ? blockLoads_[l] : 0;
    s.levelMaxBlocks[l] = maxNumBlocksLevel_[l];
  }
  s.moved = lastMoved_;
  s.refined = lastRefined_;
}

// ------------------------------------------------------------------ initial fields and checkpoints

std::string AdaptiveGrid::initSource() const { return embeddedFile("dcgrid_init.wgsl"); }

void AdaptiveGrid::runSetFields() { runInit("set_fields", wg1d(M_)); }

void AdaptiveGrid::beginFieldInit() {
  // Adapt to the fields as after a reset (their scores add to the criterion's), keeping the cells'
  // values; scores read back before belong to the old topology
  generation_++;
  pending_.reset();
  initPending_.reset();
  initRound_ = 0;
  phase_ = Phase::Move;
}

std::vector<const Buffer*> AdaptiveGrid::stateBuffers() const {
  return {&cellData_, &apron_, &blockPos_, &links_, &hash_, &scores_, &work_, &surface_};
}

nlohmann::json AdaptiveGrid::hostState() const {
  // The scores of the last step (saves wait for them) are in the scores buffer and the links' loads
  const bool scores = pending_ && pending_->done && !pending_->data.empty() && pending_->generation == generation_;
  return {{"blockLoads", blockLoads_}, {"moveLimit", moveLimit_},   {"phase", phase_ == Phase::Move ? 0 : 1},
          {"moved", lastMoved_},       {"refined", lastRefined_},   {"weatherSmoke", weatherSmoke_},
          {"scores", scores}};
}

void AdaptiveGrid::restoreHostState(const nlohmann::json& j) {
  blockLoads_ = j.at("blockLoads").get<std::vector<uint32_t>>();
  moveLimit_ = j.at("moveLimit").get<std::vector<uint32_t>>();
  phase_ = j.at("phase").get<int>() == 0 ? Phase::Move : Phase::Refine;
  lastMoved_ = j.at("moved");
  lastRefined_ = j.at("refined");
  weatherSmoke_ = j.at("weatherSmoke");
  generation_++;
  pending_.reset();
  initPending_.reset();
  if (!j.at("scores").get<bool>()) return;
  // Read the saved scores back as the step that computed them did; the next step applies them
  const BufferLayout& L = *L_;
  auto p = std::make_shared<PendingScores>();
  p->generation = generation_;
  const uint64_t scoreWords = L.words("scores");
  p->staging = std::make_unique<Buffer>(ctx_, 4 * (scoreWords + L.size("LOADS")),
                                        WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, "score readback");
  runner_.copy(scores_, 0, *p->staging, 0, 4 * scoreWords);
  runner_.copy(links_, 4 * L.offset("LOADS"), *p->staging, 4 * scoreWords, 4 * L.size("LOADS"));
  runner_.submit();
  pending_ = p;
  startRead(pending_);
}
