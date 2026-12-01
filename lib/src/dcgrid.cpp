// Port of web/src/dcgrid.ts (dcgrid/fluid_simulation_dcgrid.cu)
#include "dcgrid.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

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

DCGridSimulation::DCGridSimulation(const GpuContext& ctx, const RenderLayouts& layouts, const SimParams& params,
                                   uint32_t maxNumBlocks)
    : FluidSimulation(ctx, layouts, params, 9), size_{params.gx, params.gy, params.gz} {
  const int minDim = std::min({size_[0], size_[1], size_[2]});
  int cellSize = 2;
  int levels = 1;
  auto divides = [&](int c) { return size_[0] % c == 0 && size_[1] % c == 0 && size_[2] % c == 0; };
  while (divides(cellSize) && cellSize * int(BW) <= minDim) {
    levels++;
    cellSize *= 2;
  }
  if (levels > MAX_LEVELS) throw std::runtime_error("Too many levels (" + std::to_string(levels) + ")");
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
    throw std::runtime_error("Too few blocks to fill lowest resolution (" + std::to_string(maxNumBlocks) + " / " +
                             std::to_string(fullBlocksLevel_[levels - 1]) + ").");

  maxNumBlocksLevel_[levels - 1] = fullBlocksLevel_[levels - 1];
  uint32_t blocksLeft = maxNumBlocks - maxNumBlocksLevel_[levels - 1];
  for (int level = levels - 2; level >= 0; level--) {
    maxNumBlocksLevel_[level] = std::min(blocksLeft / uint32_t(level + 1), fullBlocksLevel_[level]);
    blocksLeft -= maxNumBlocksLevel_[level];
  }
  if (maxNumBlocksLevel_[0] == 0) throw std::runtime_error("Too few blocks to reach highest resolution.");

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
  weather_ = SCENES[params.scene].weather;
  mip2_ = uint32_t(mipmapCells2d(params.gx, params.gz));
  L_.emplace(nlohmann::json::parse(embeddedFile("dcgrid_layout.json")),
             std::unordered_map<std::string, uint64_t>{{"M", M}, {"NC", M * BV}}, weather_.has_value());
  auto storage = [&](const char* buffer) { return storageBuffer(ctx, 4 * L_->words(buffer), buffer); };
  cellData_ = storage("cellData");
  surface_ = storageBuffer(ctx, 4 * (weather_ ? uint64_t(S_FIELDS) * mip2_ : 4), "surface");
  apron_ = storage("apron");
  blockPos_ = storage("blockPos");
  links_ = storage("links");
  hash_ = storage("hash");
  meta_ = storage("meta");
  scores_ = storage("scores");
  work_ = storage("work");

  const std::string prefix = "const M: u32 = " + std::to_string(M_) + "u;\nconst MIP2: u32 = " + std::to_string(mip2_) +
                             "u;\n" + L_->wgsl() + embeddedFile("common.wgsl") + "\n" +
                             embeddedFile("dcgrid_common.wgsl") + "\n";
  buildPipelines(prefix + embeddedFile("dcgrid.wgsl") + "\n" + embeddedFile("weather.wgsl") + "\n" +
                     embeddedFile("raymarch.wgsl"),
                 "dcgrid");
  buildPipelines(prefix + embeddedFile("dcgrid_atomic.wgsl"), "dcgrid_atomic");
  bindBuffers({&paramsBuffer_, &cellData_, &apron_, &blockPos_, &links_, &hash_, &meta_, &scores_, &work_, &surface_});
}

DCGridSimulation::~DCGridSimulation() {
  waitIdle();
  drainReads();
}

void DCGridSimulation::drainReads() {
  while (readsInFlight_ > 0) ctx_.poll(true);
}

void DCGridSimulation::reset() {
  waitIdle();
  drainReads();
  invalidateLight();
  generation_++;
  pending_.reset();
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
  std::vector<uint32_t> meta(L.words("meta"), 0);
  for (int l = 0; l < levels_; l++) meta[L.offset("LOADS") + l] = blockLoads_[l];
  for (uint32_t i = 0; i < M; i++) meta[L.offset("FREE") + i] = i;
  runner_.write(meta_, 0, meta.data(), 4 * meta.size());

  runner_.fill(cellData_);
  runner_.fill(apron_);
  if (weather_) {
    auto surface = buildSurface(*weather_, params_.gx, params_.gz, params_.d);
    runner_.write(surface_, 0, surface.data(), 4 * surface.size());
  }
  runner_.submit();
  init();
}

void DCGridSimulation::init() {
  run("init_apron_indices", iDivUp(M_, 64));
  // Allocate fully allocatable levels in ordered fashion
  for (int level = sparseLevels_; level < levels_; level++) {
    const uint32_t extent = BW << level;
    std::array<uint32_t, 3> r;
    for (int i = 0; i < 3; i++) r[i] = iDivUp(iDivUp(uint32_t(size_[i]), extent), 4);
    run("activate_level", r, {uint32_t(level)});
  }
  runner_.submit();
  for (int i = 0; i < 5; i++) adaptTopologySync();
}

/** Averages fine cells into the coarse cells of refined subblocks; velocity or a scalar field offset. */
void DCGridSimulation::accumulate(std::optional<uint32_t> fieldOffset) {
  for (int level = 0; level < levels_ - 1; level++)
    run("accumulate", iDivUp(maxNumBlocksLevel_[level] * 8, 64),
        fieldOffset ? std::array<uint32_t, 4>{uint32_t(level), 1, *fieldOffset, 0}
                    : std::array<uint32_t, 4>{uint32_t(level), 0, 0, 0});
}

void DCGridSimulation::advectVelocity() {
  ProfilePhase phase("advection");
  run("advect_velocity", M_);
  copyFromTemp(L_->offset("VEL"), L_->size("VEL"));
  accumulate(std::nullopt);
}

void DCGridSimulation::advectDensity() {
  ProfilePhase phase("advection");
  run("advect_density", M_);
  copyFromTemp(L_->offset("DENSITY"), L_->size("DENSITY"));
  accumulate(uint32_t(L_->offset("DENSITY")));
}

void DCGridSimulation::copyFromTemp(uint64_t offset, uint64_t words) {
  runner_.copy(cellData_, 4 * L_->offset("TEMP"), cellData_, 4 * offset, 4 * words);
}

void DCGridSimulation::project() {
  ProfilePhase phase("pressure solve");
  run("calc_divergence", M_);
  accumulate(uint32_t(L_->offset("DIV")));
  const uint32_t top = uint32_t(levels_ - 1);
  for (int i = 0; i < 5; i++) {
    run("jacobi", maxNumBlocksLevel_[top], {top, 0});
    run("jacobi", maxNumBlocksLevel_[top], {top, 1});
  }
  for (int level = levels_ - 2; level >= 0; level--) {
    run("prolongate", maxNumBlocksLevel_[level], {uint32_t(level)});
    for (int i = 0; i < 5; i++) {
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

std::shared_ptr<DCGridSimulation::PendingScores> DCGridSimulation::requestScores() {
  const BufferLayout& L = *L_;
  if (params_.criterion == Criterion::Vorticity) run("calc_vorticity", M_);
  run("calc_subblock_scores", iDivUp(8 * M_, 64));
  run("accumulate_subblock_scores", iDivUp(M_, 64));
  auto p = std::make_shared<PendingScores>();
  p->generation = generation_;
  const uint64_t scoreWords = L.words("scores");
  p->staging = std::make_unique<Buffer>(ctx_, 4 * (scoreWords + L.size("LOADS")),
                                        WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, "score readback");
  runner_.copy(scores_, 0, *p->staging, 0, 4 * scoreWords);
  runner_.copy(meta_, 4 * L.offset("LOADS"), *p->staging, 4 * scoreWords, 4 * L.size("LOADS"));
  return p;
}

void DCGridSimulation::startRead(const std::shared_ptr<PendingScores>& p) {
  if (!p || p->reading) return;
  p->reading = true;
  readsInFlight_++;
  WGPUBufferMapCallbackInfo info = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
  info.mode = WGPUCallbackMode_AllowProcessEvents;
  info.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void* sim, void* holder) {
    std::unique_ptr<std::shared_ptr<PendingScores>> pending(static_cast<std::shared_ptr<PendingScores>*>(holder));
    PendingScores& ps = **pending;
    auto* self = static_cast<DCGridSimulation*>(sim);
    if (status == WGPUMapAsyncStatus_Success)
      self->readScores(ps, wgpuBufferGetConstMappedRange(ps.staging->buffer, 0, ps.staging->size));
    ps.staging.reset();
    ps.done = true;
    self->readsInFlight_--;
  };
  info.userdata1 = this;
  info.userdata2 = new std::shared_ptr<PendingScores>(p);
  wgpuBufferMapAsync(p->staging->buffer, WGPUMapMode_Read, 0, p->staging->size, info);
}

void DCGridSimulation::readScores(PendingScores& p, const void* data) {
  CpuTimer timer("adaptation: read scores from mapped staging buffer");
  if (p.generation == generation_) {
    const BufferLayout& L = *L_;
    const float* scores = static_cast<const float*>(data);
    const uint32_t* loads = reinterpret_cast<const uint32_t*>(scores + L.words("scores"));
    auto region = [&](const char* name) {
      const float* begin = scores + L.offset(name);
      return std::vector<float>(begin, begin + L.size(name));
    };
    ScoreSnapshot s;
    s.subblockScores = region("SUBBLOCK_SCORES");
    s.blockScores = region("BLOCK_SCORES");
    s.loads.assign(loads, loads + levels_);
    p.result = std::move(s);
  }
}

void DCGridSimulation::applyScores(Phase phase, ScoreSnapshot& scores) {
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

void DCGridSimulation::adaptTopology() {
  ProfilePhase phase("adaptation");
  if (pending_ && pending_->result) {
    applyScores(phase_, *pending_->result);
    phase_ = phase_ == Phase::Move ? Phase::Refine : Phase::Move;
    pending_.reset();
  }
  if (!pending_) pending_ = requestScores();
}

void DCGridSimulation::adaptTopologySync() {
  for (Phase phase : {Phase::Move, Phase::Refine}) {
    auto p = requestScores();
    runner_.submit();
    startRead(p);
    while (!p->done) ctx_.poll(true);
    if (p->result) applyScores(phase, *p->result);
  }
  runner_.submit();
  runner_.waitIdle();
}

uint32_t DCGridSimulation::moveBlocks(ScoreSnapshot& s) {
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
    // Adjust move limit, keep some slack
    moveLimit_[level] = uint32_t(std::floor(matches * 1.2));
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

uint32_t DCGridSimulation::refineSubblocks(ScoreSnapshot& s) {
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

void DCGridSimulation::step() {
  CpuTimer timer("record and submit step");
  invalidateLight();
  if (weather_)
    weatherStep();
  else {
    advectVelocity();
    adaptTopology();
    project();
    advectDensity();
  }
  submitStep();
  // Read the scores requested in this step once it finishes
  startRead(pending_);
}

/** Simulation::updateSimulation of the weather code (before smoke-only stripping). */
void DCGridSimulation::weatherStep() {
  const uint32_t M = M_;
  const uint64_t NC = uint64_t(M) * BV;
  const uint64_t W0 = L_->offset("W0");
  std::optional<ProfilePhase> phase;
  phase.emplace("weather physics");
  run("apply_emission", M);
  advectVelocity();
  run("apply_buoyancy", M);
  if (params_.vortConfinement > 0) {
    run("calc_vorticity", M);
    run("apply_vorticity", M);
    accumulate(std::nullopt);
  }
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

void DCGridSimulation::prepareEmptySpace() {
  run("block_extinction", M_);
  run("block_extinction_apron", iDivUp(M_, 64));
  for (int level = 1; level < levels_; level++)
    run("block_extinction_up", iDivUp(maxNumBlocksLevel_[level], 64), {uint32_t(level)});
}

std::vector<std::string> DCGridSimulation::stats() const {
  char line[160];
  std::vector<std::string> lines;
  snprintf(line, sizeof line, "Domain: %d×%d×%d (finest level)", size_[0], size_[1], size_[2]);
  lines.push_back(line);
  snprintf(line, sizeof line, "Blocks: %u (%.2fM cells)", M_, M_ * double(BV) / 1e6);
  lines.push_back(line);
  snprintf(line, sizeof line, "Last moved / refined: %u / %u blocks", lastMoved_, lastRefined_);
  lines.push_back(line);
  for (int l = 0; l < levels_; l++) {
    snprintf(line, sizeof line, "L%d (%d×): %u / %u blocks", l, 1 << l, l < int(blockLoads_.size()) ? blockLoads_[l] : 0,
             maxNumBlocksLevel_[l]);
    lines.push_back(line);
  }
  return lines;
}
