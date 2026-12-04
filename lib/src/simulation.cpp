#include "simulation.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <regex>

#include "api.h"
#include "layout.h"

namespace {
WGPUBindGroupLayoutEntry storageTexture(uint32_t binding, WGPUTextureFormat format, WGPUTextureViewDimension dim) {
  WGPUBindGroupLayoutEntry e = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
  e.binding = binding;
  e.visibility = WGPUShaderStage_Compute;
  e.storageTexture.access = WGPUStorageTextureAccess_WriteOnly;
  e.storageTexture.format = format;
  e.storageTexture.viewDimension = dim;
  return e;
}

WGPUBindGroupLayoutEntry sampledTexture(uint32_t binding, WGPUTextureViewDimension dim,
                                        WGPUTextureSampleType type = WGPUTextureSampleType_Float) {
  WGPUBindGroupLayoutEntry e = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
  e.binding = binding;
  e.visibility = WGPUShaderStage_Compute;
  e.texture.sampleType = type;
  e.texture.viewDimension = dim;
  return e;
}

WGPUBindGroupLayoutEntry filteringSampler(uint32_t binding) {
  WGPUBindGroupLayoutEntry e = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
  e.binding = binding;
  e.visibility = WGPUShaderStage_Compute;
  e.sampler.type = WGPUSamplerBindingType_Filtering;
  return e;
}

BindGroupLayout createLayout(const GpuContext& ctx, const std::vector<WGPUBindGroupLayoutEntry>& entries) {
  WGPUBindGroupLayoutDescriptor desc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
  desc.entryCount = entries.size();
  desc.entries = entries.data();
  return BindGroupLayout(wgpuDeviceCreateBindGroupLayout(ctx.device, &desc));
}

PipelineLayout createPipelineLayout(const GpuContext& ctx, const std::vector<WGPUBindGroupLayout>& groups) {
  WGPUPipelineLayoutDescriptor desc = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
  desc.bindGroupLayoutCount = groups.size();
  desc.bindGroupLayouts = groups.data();
  return PipelineLayout(wgpuDeviceCreatePipelineLayout(ctx.device, &desc));
}

struct GroupEntry {
  uint32_t binding;
  WGPUTextureView view = nullptr;
  WGPUSampler sampler = nullptr;
  WGPUBuffer buffer = nullptr;
  uint64_t size = 0;
};

/** A view of a 2D texture's layers as an array (also with a single layer). */
TextureView arrayView(const Texture& t) {
  WGPUTextureViewDescriptor d = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
  d.dimension = WGPUTextureViewDimension_2DArray;
  d.arrayLayerCount = t.extent.depthOrArrayLayers;
  return TextureView(wgpuTextureCreateView(t.texture, &d));
}

BindGroup createGroup(const GpuContext& ctx, WGPUBindGroupLayout layout, const std::vector<GroupEntry>& entries) {
  std::vector<WGPUBindGroupEntry> e;
  for (const GroupEntry& g : entries) {
    WGPUBindGroupEntry b = WGPU_BIND_GROUP_ENTRY_INIT;
    b.binding = g.binding;
    b.textureView = g.view;
    b.sampler = g.sampler;
    b.buffer = g.buffer;
    b.size = g.buffer ? g.size : 0;
    e.push_back(b);
  }
  WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  desc.layout = layout;
  desc.entryCount = e.size();
  desc.entries = e.data();
  return BindGroup(wgpuDeviceCreateBindGroup(ctx.device, &desc));
}

uint16_t toHalf(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t exponent = int32_t((x >> 23) & 0xff) - 127 + 15;
  uint32_t mantissa = x & 0x7fffffu;
  if (((x >> 23) & 0xff) == 0xff) return uint16_t(sign | 0x7c00u | (mantissa ? 0x200u : 0));  // inf, nan
  if (exponent >= 31) return uint16_t(sign | 0x7c00u);                                        // overflow
  if (exponent <= 0) {
    if (exponent < -10) return uint16_t(sign);
    mantissa |= 0x800000u;
    const uint32_t shift = uint32_t(14 - exponent);
    uint32_t h = mantissa >> shift;
    if ((mantissa >> (shift - 1)) & 1u) h++;  // round half up
    return uint16_t(sign | h);
  }
  uint32_t h = sign | (uint32_t(exponent) << 10) | (mantissa >> 13);
  if (mantissa & 0x1000u) h++;  // round half up (carries into the exponent correctly)
  return uint16_t(h);
}

/** Writes host voxels into a half-float volume texture (1 or 4 channels) at `origin`. */
void writeVolume(const GpuContext& ctx, WGPUTexture texture, const uint32_t origin[3], const DCGridHostVolume& v,
                 uint32_t channels) {
  const size_t voxels = size_t(v.size[0]) * v.size[1] * v.size[2];
  std::vector<uint16_t> half(voxels * channels);
  for (size_t i = 0; i < voxels; i++)
    for (uint32_t c = 0; c < channels; c++) {
      // Vector volumes may come with 3 or 4 channels; w is ignored
      const float x = c < v.channels ? v.data[i * v.channels + c] : 0.f;
      half[i * channels + c] = toHalf(c == 3 ? 0.f : x);
    }
  WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
  dst.texture = texture;
  dst.origin = {origin[0], origin[1], origin[2]};
  WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
  layout.bytesPerRow = 2 * channels * v.size[0];
  layout.rowsPerImage = v.size[1];
  const WGPUExtent3D size = {v.size[0], v.size[1], v.size[2]};
  wgpuQueueWriteTexture(ctx.queue, &dst, half.data(), half.size() * 2, &layout, &size);
}

/** A 3D volume as a half-float texture (1 or 4 channels). */
Texture uploadVolume(const GpuContext& ctx, const DCGridHostVolume& v, uint32_t channels) {
  Texture t(ctx, WGPUTextureDimension_3D, channels == 1 ? WGPUTextureFormat_R16Float : WGPUTextureFormat_RGBA16Float,
            {v.size[0], v.size[1], v.size[2]}, WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst);
  const uint32_t origin[3] = {0, 0, 0};
  writeVolume(ctx, t.texture, origin, v, channels);
  return t;
}

Texture emptyVolume(const GpuContext& ctx, WGPUTextureFormat format) {
  const uint64_t zero[1] = {0};
  Texture t(ctx, WGPUTextureDimension_3D, format, {1, 1, 1}, WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst);
  WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
  dst.texture = t.texture;
  WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
  layout.bytesPerRow = 8;
  layout.rowsPerImage = 1;
  const WGPUExtent3D size = {1, 1, 1};
  wgpuQueueWriteTexture(ctx.queue, &dst, zero, 8, &layout, &size);
  return t;
}

constexpr uint32_t FACE_MAPS_BINDING = DCGRID_MAX_SOLIDS + DCGRID_MAX_SOURCES;

void validateVolume(const DCGridHostVolume& v, bool vector) {
  if (!v.data || v.size[0] == 0 || v.size[1] == 0 || v.size[2] == 0)
    throw std::invalid_argument("A volume needs data and a nonzero size");
  if (vector ? (v.channels != 3 && v.channels != 4) : v.channels != 1)
    throw std::invalid_argument(vector ? "Vector volumes need 3 or 4 channels" : "Scalar volumes need 1 channel");
  if (v.size[0] > 2048 || v.size[1] > 2048 || v.size[2] > 2048)
    throw std::invalid_argument("Volumes can have at most 2048 voxels per axis");
}
}  // namespace

// ------------------------------------------------------------------ simulation

FluidSimulation::FluidSimulation(const GpuContext& ctx, const DCGridDesc& desc, int storageBuffers)
    : ctx_(ctx),
      userCode_(desc.userCode ? desc.userCode : ""),
      desc_(desc),
      runner_(ctx),
      paramsBuffer_(ctx, paramsSize(), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, "params") {
  desc_.userCode = userCode_.empty() ? nullptr : userCode_.c_str();
  desc_.nextInChain = nullptr;
  if (const DCGridWeatherDesc* w = weatherDesc(desc)) {
    weatherCopy_ = *w;
    weatherCopy_.chain.next = nullptr;
    desc_.nextInChain = &weatherCopy_.chain;
  }
  // Hooks the user's code defines (outside comments)
  const std::string code = std::regex_replace(userCode_, std::regex(R"(//[^\n]*|/\*[\s\S]*?\*/)"), " ");
  userForce_ = std::regex_search(code, std::regex(R"(\bfn\s+userForce\s*\()"));
  userScore_ = std::regex_search(code, std::regex(R"(\bfn\s+userScore\s*\()"));
  checkUserCriterion(desc_);
  dcgridRenderSettingsDefaults(&view_.settings);
  std::vector<WGPUBindGroupLayoutEntry> entries;
  for (int i = 0; i <= storageBuffers; i++) {
    WGPUBindGroupLayoutEntry e = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
    e.binding = uint32_t(i);
    e.visibility = WGPUShaderStage_Compute;
    e.buffer.type = i == 0 ? WGPUBufferBindingType_Uniform : WGPUBufferBindingType_Storage;
    entries.push_back(e);
  }
  groupLayout_ = createLayout(ctx, entries);
  // Solid slots, source slots, face maps, sampler (common.wgsl @group(2))
  std::vector<WGPUBindGroupLayoutEntry> scene;
  for (uint32_t i = 0; i < DCGRID_MAX_SOLIDS + DCGRID_MAX_SOURCES; i++)
    scene.push_back(sampledTexture(i, WGPUTextureViewDimension_3D));
  scene.push_back(sampledTexture(FACE_MAPS_BINDING, WGPUTextureViewDimension_2DArray, WGPUTextureSampleType_UnfilterableFloat));
  scene.push_back(filteringSampler(FACE_MAPS_BINDING + 1));
  sceneLayout_ = createLayout(ctx, scene);
  computeLayout_ = createPipelineLayout(ctx, {groupLayout_, runner_.argsLayout(), sceneLayout_});

  WGPUSamplerDescriptor s = WGPU_SAMPLER_DESCRIPTOR_INIT;
  s.magFilter = WGPUFilterMode_Linear;
  s.minFilter = WGPUFilterMode_Linear;
  sceneSampler_ = Sampler(wgpuDeviceCreateSampler(ctx.device, &s));
  emptyVolume_ = emptyVolume(ctx, WGPUTextureFormat_RGBA16Float);
  uploadFaceMaps();
}

void FluidSimulation::fail(const std::string& message) {
  if (state_ == State::Failed) return;
  state_ = State::Failed;
  error_ = message;
}

WGPUPipelineLayout FluidSimulation::layoutWithGroup3(WGPUBindGroupLayout group3) {
  extraLayouts_.push_back(createPipelineLayout(ctx_, {groupLayout_, runner_.argsLayout(), sceneLayout_, group3}));
  return extraLayouts_.back();
}

void FluidSimulation::poll() {
  runner_.poll();
  if (state_ == State::Building) {
    for (auto& b : builds_)
      if (!b->done()) return;
    for (auto& b : builds_) {
      if (b->failed()) return fail("Shader compilation failed: " + b->message());
      for (auto& [name, p] : b->pipelines) pipelines_[name] = std::move(p);
    }
    builds_.clear();
    state_ = State::Resetting;
    resetRequested_ = true;
  }
  if (state_ == State::Resetting) {
    if (resetRequested_) {
      resetRequested_ = false;
      loading_ = false;
      version_++;
      writeParams();
      recordReset();
    }
    if (loading_) {
      // A loaded state waits for the scores it read back
      if (!readbackPending()) {
        loading_ = false;
        state_ = State::Ready;
      }
    } else {
      if (fieldInit_ && !fieldInit_->started) {
        if (!initBuild_->done()) return;
        if (initBuild_->failed()) return fail("Init shader: " + initBuild_->message());
        fieldInit_->started = true;
        writeParams();
        beginFieldInit();
      }
      try {
        if (advanceInit()) {
          if (fieldInit_) {
            runSetFields();
            runner_.submit();
            fieldInit_.reset();
            version_++;
          }
          state_ = State::Ready;
        }
      } catch (const std::exception& e) {
        fail(e.what());
      }
    }
  }
  if (fieldBuild_ && fieldBuild_->done() && fieldBuild_->failed()) fail("Field shader: " + fieldBuild_->message());
  processReads();
}

FluidSimulation::~FluidSimulation() {
  // Pending reads fail (a caller's promise rejects instead of waiting forever)
  std::vector<std::shared_ptr<HostRead>> reads;
  reads.swap(reads_);
  for (auto& r : reads) r->deliver(nullptr);
}

void FluidSimulation::readBack(std::function<std::unique_ptr<Buffer>()> record,
                               std::function<void(const std::vector<uint8_t>*)> deliver) {
  auto r = std::make_shared<HostRead>();
  r->record = std::move(record);
  r->deliver = std::move(deliver);
  reads_.push_back(std::move(r));
  processReads();
}

void FluidSimulation::processReads() {
  if (reads_.empty() || processingReads_) return;
  processingReads_ = true;
  struct Done {
    bool& flag;
    ~Done() { flag = false; }
  } done{processingReads_};
  for (auto& r : reads_) {
    if (r->recorded || state_ != State::Ready) continue;
    r->staging = r->record();
    if (!r->staging) continue;
    r->recorded = true;
    WGPUBufferMapCallbackInfo info = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    info.mode = WGPUCallbackMode_AllowProcessEvents;
    info.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void* holder, void*) {
      std::unique_ptr<std::shared_ptr<HostRead>> read(static_cast<std::shared_ptr<HostRead>*>(holder));
      HostRead& hr = **read;
      if (status == WGPUMapAsyncStatus_Success) {
        const auto* bytes = static_cast<const uint8_t*>(wgpuBufferGetConstMappedRange(hr.staging->buffer, 0, hr.staging->size));
        hr.bytes.assign(bytes, bytes + hr.staging->size);
        hr.ok = true;
      }
      hr.staging.reset();
      hr.done = true;
    };
    info.userdata1 = new std::shared_ptr<HostRead>(r);
    // Mapping waits for the submission with the copies
    runner_.submit();
    wgpuBufferMapAsync(r->staging->buffer, WGPUMapMode_Read, 0, r->staging->size, info);
  }
  // Deliver outside the list: a callback may start another read
  std::vector<std::shared_ptr<HostRead>> finished;
  for (auto it = reads_.begin(); it != reads_.end();) {
    if ((*it)->done || state_ == State::Failed) {
      finished.push_back(std::move(*it));
      it = reads_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto& r : finished) r->deliver(r->done && r->ok ? &r->bytes : nullptr);
}

void FluidSimulation::readField(DCGridField field, const std::array<uint32_t, 3>& size, FieldCallback callback) {
  const uint32_t channels = field == DCGRID_FIELD_VELOCITY ? 4 : 1;
  const uint32_t w = size[0], h = size[1], d = size[2];
  const uint32_t row = 4 * channels * w, stride = (row + 255) / 256 * 256;
  auto texture = std::make_shared<Texture>(ctx_, WGPUTextureDimension_3D,
                                           channels == 4 ? WGPUTextureFormat_RGBA32Float : WGPUTextureFormat_R32Float,
                                           WGPUExtent3D{w, h, d}, WGPUTextureUsage_StorageBinding | WGPUTextureUsage_CopySrc);
  readBack(
      [this, field, texture, stride]() -> std::unique_ptr<Buffer> {
        if (!sampleField(field, texture->texture)) return nullptr;
        const WGPUExtent3D& e = texture->extent;
        auto staging = std::make_unique<Buffer>(ctx_, uint64_t(stride) * e.height * e.depthOrArrayLayers,
                                                WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, "field readback");
        runner_.copyTexture(*texture, *staging, stride);
        return staging;
      },
      [callback = std::move(callback), texture, w, h, d, channels, row, stride](const std::vector<uint8_t>* bytes) {
        if (!bytes) return callback(DCGRID_ERROR_DEVICE, nullptr);
        std::vector<float> data(size_t(channels) * w * h * d);
        for (size_t r = 0; r < size_t(h) * d; r++) std::memcpy(data.data() + r * channels * w, bytes->data() + r * stride, row);
        const DCGridHostVolume volume{{w, h, d}, channels, data.data()};
        callback(DCGRID_SUCCESS, &volume);
      });
}

void FluidSimulation::reset() {
  if (state_ == State::Failed) return;
  resetRequested_ = true;
  if (state_ == State::Ready) state_ = State::Resetting;
  poll();
}

bool FluidSimulation::step() {
  if (state_ != State::Ready || savesWaiting_ > 0) return false;
  CpuTimer timer("record and submit step");
  version_++;
  writeParams();
  recordStep();
  const uint64_t id = runner_.submit();
  if (id) stepsInFlight_.push_back(id);
  afterStep();
  steps_++;
  return true;
}

int FluidSimulation::stepsInFlight() {
  runner_.poll();
  std::erase_if(stepsInFlight_, [&](uint64_t id) { return runner_.done(id); });
  // A step's results include its score readback (the adaptation of a later step depends on it)
  return std::max(int(stepsInFlight_.size()), readbackPending() ? 1 : 0);
}

std::string FluidSimulation::userSource() const {
  std::string s = "\n// ---------------------------------------------------------------- user hooks\n";
  s += "fn userParam(i: u32) -> f32 { return params.user[i / 4u][i % 4u]; }\n";
  if (!userForce_) s += "fn userForce(p: vec3f, v: vec3f, density: f32) -> vec3f { return vec3f(0.0); }\n";
  if (!userScore_) s += "fn userScore(p: vec3f, v: vec3f, density: f32) -> f32 { return 0.0; }\n";
  return s + userCode_ + "\n";
}

void FluidSimulation::checkUserCriterion(const DCGridDesc& d) const {
  const bool weighted = std::any_of(d.criterionWeights, d.criterionWeights + DCGRID_CRITERION_COUNT, [](float w) { return w != 0; });
  if ((weighted ? d.criterionWeights[DCGRID_CRITERION_USER] != 0 : d.criterion == DCGRID_CRITERION_USER) && !userScore_)
    throw std::invalid_argument("The user criterion needs a userScore function in the description's userCode");
}

void FluidSimulation::setStepParams(const DCGridStepParams& p) {
  DCGridDesc d = desc_;
  d.dt = p.dt;
  d.criterion = p.criterion;
  std::copy(p.focus, p.focus + 4, d.focus);
  d.focusCount = p.focusCount;
  std::copy(&p.focusPoints[0][0], &p.focusPoints[0][0] + 4 * DCGRID_MAX_FOCUS_POINTS, &d.focusPoints[0][0]);
  std::copy(p.criterionWeights, p.criterionWeights + DCGRID_CRITERION_COUNT, d.criterionWeights);
  d.densityScale = p.densityScale;
  std::copy(p.faces, p.faces + 6, d.faces);
  d.vorticityConfinement = p.vorticityConfinement;
  std::copy(p.scalars, p.scalars + DCGRID_MAX_SCALARS, d.scalars);
  d.densityBuoyancy = p.densityBuoyancy;
  d.advection = p.advection;
  d.pressureSmoothing = p.pressureSmoothing;
  d.pressureCoarseSmoothing = p.pressureCoarseSmoothing;
  d.densityDissipation = p.densityDissipation;
  std::copy(p.userParams, p.userParams + 16, d.userParams);
  // The weather settings change with a DCGridWeatherStepParams in the chain
  DCGridWeatherDesc weather = weatherCopy_;
  if (auto* c = findChained(p.nextInChain, DCGRID_STYPE_WEATHER_STEP_PARAMS, {DCGRID_STYPE_WEATHER_STEP_PARAMS},
                            "DCGridStepParams")) {
    const auto* w = reinterpret_cast<const DCGridWeatherStepParams*>(c);
    std::copy(w->wind, w->wind + 2, weather.wind);
    weather.emitHeat = w->emitHeat;
    weather.emitRelativeHumidity = w->emitRelativeHumidity;
  }
  if (d.nextInChain) d.nextInChain = &weather.chain;
  validateDesc(d);
  checkUserCriterion(d);
  weatherCopy_ = weather;
  desc_ = d;
  if (desc_.nextInChain) desc_.nextInChain = &weatherCopy_.chain;
}

void FluidSimulation::bindBuffers(const std::vector<const Buffer*>& buffers) {
  std::vector<WGPUBindGroupEntry> entries;
  for (uint32_t i = 0; i < buffers.size(); i++) {
    WGPUBindGroupEntry e = WGPU_BIND_GROUP_ENTRY_INIT;
    e.binding = i;
    e.buffer = buffers[i]->buffer;
    entries.push_back(e);
  }
  WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  desc.layout = groupLayout_;
  desc.entryCount = entries.size();
  desc.entries = entries.data();
  group_ = BindGroup(wgpuDeviceCreateBindGroup(ctx_.device, &desc));
}

void FluidSimulation::run(const std::string& name, std::array<uint32_t, 3> workgroups, std::array<uint32_t, 4> args) {
  auto it = pipelines_.find(name);
  if (it == pipelines_.end()) throw std::runtime_error("Unknown kernel " + name);
  if (!profiler.enabled) return runner_.dispatch(it->second, group_, workgroups, args, {sceneGroup_});
  // Multigrid and per-level kernels are labelled with their level (args.a)
  static const std::vector<std::string> perLevel = {"jacobi", "prolongate", "accumulate", "restrict_divergence",
                                                    "set_fluidity", "propagate_values", "surface_mip"};
  std::string label = name;
  if (std::find(perLevel.begin(), perLevel.end(), name) != perLevel.end()) label += " L" + std::to_string(args[0]);
  runner_.dispatch(it->second, group_, workgroups, args, {sceneGroup_}, label.c_str());
}

void FluidSimulation::writeParams() {
  ProfilePhase phase("params upload");
  auto bytes = packParams(desc_, view_, tables(), flags_);
  runner_.write(paramsBuffer_, 0, bytes.data(), bytes.size());
}

void FluidSimulation::flush() { runner_.submit(); }

// ------------------------------------------------------------------ scene input

void FluidSimulation::rebuildSceneGroup() {
  std::vector<GroupEntry> entries;
  for (uint32_t i = 0; i < DCGRID_MAX_SOLIDS; i++)
    entries.push_back({i, solids_[i].set() ? solids_[i].view() : emptyVolume_.view});
  for (uint32_t i = 0; i < DCGRID_MAX_SOURCES; i++)
    entries.push_back({DCGRID_MAX_SOLIDS + i, sources_[i].set() ? sources_[i].view() : emptyVolume_.view});
  entries.push_back({FACE_MAPS_BINDING, faceMaps_.view});
  entries.push_back({FACE_MAPS_BINDING + 1, nullptr, sceneSampler_});
  sceneGroup_ = createGroup(ctx_, sceneLayout_, entries);
}

void FluidSimulation::submitBeforeReplacingSceneTextures() {
  // Commands recorded but not yet submitted may use the scene bind group's textures; replacing a
  // texture destroys it, and a destroyed texture must not be in a later submit (work already
  // submitted is fine)
  if (runner_.recording()) runner_.submit();
}

void FluidSimulation::solidsChanged() {
  version_++;
  if (resetRecorded()) {
    writeParams();
    updateFluidity();
  }
}

void FluidSimulation::placeSolidRows(uint32_t index, const DCGridSolid& solid) {
  const DCGridPlacement& p = solid.placement;
  placementRows(p, desc_, &flags_.solidXform[12 * index], &flags_.solidExtent[4 * index]);
  float* motion = &flags_.solidMotion[12 * index];
  const bool whole = p.size[0] == 0 && p.size[1] == 0 && p.size[2] == 0;
  bool moving = false;
  for (int i = 0; i < 3; i++) {
    motion[i] = solid.velocity[i];
    motion[4 + i] = solid.angularVelocity[i];
    motion[8 + i] = whole ? .5f * desc_.size[i] : p.center[i] / desc_.cellSize;
    moving |= solid.velocity[i] != 0 || solid.angularVelocity[i] != 0;
  }
  if (moving)
    flags_.movingSolidMask |= 1u << index;
  else
    flags_.movingSolidMask &= ~(1u << index);
}

void FluidSimulation::placeSourceRows(uint32_t index, const DCGridPlacement& placement) {
  float extent[4];
  placementRows(placement, desc_, &flags_.sourceXform[12 * index], extent);
}

void FluidSimulation::storeSolid(uint32_t index, const DCGridHostVolume* sdf, const DCGridSolid* solid) {
  SceneVolume& slot = solids_[index];
  slot.clear();
  if (sdf) {
    slot.owned = uploadVolume(ctx_, *sdf, 1);
    placeSolidRows(index, solid ? *solid : DCGridSolid{});
    flags_.solidMask |= 1u << index;
  } else {
    flags_.solidMask &= ~(1u << index);
    flags_.movingSolidMask &= ~(1u << index);
  }
}

void FluidSimulation::storeSource(uint32_t index, const DCGridHostVolume* volume, const DCGridPlacement* placement) {
  SceneVolume& slot = sources_[index];
  slot.clear();
  if (volume) {
    const bool vector = volume->channels != 1;
    slot.owned = uploadVolume(ctx_, *volume, vector ? 4 : 1);
    placeSourceRows(index, placement ? *placement : DCGridPlacement{});
    flags_.sourceMask |= 1u << index;
    if (vector)
      flags_.sourceVelocityMask |= 1u << index;
    else
      flags_.sourceVelocityMask &= ~(1u << index);
  } else {
    flags_.sourceMask &= ~(1u << index);
    flags_.sourceVelocityMask &= ~(1u << index);
    flags_.sourceField[index] = 0;
  }
}

void FluidSimulation::setSourceField(uint32_t index, uint32_t field) { flags_.sourceField[index] = field; }

void FluidSimulation::setSolid(uint32_t index, const DCGridHostVolume* sdf, const DCGridSolid* solid) {
  if (sdf) validateVolume(*sdf, false);
  submitBeforeReplacingSceneTextures();
  storeSolid(index, sdf, solid);
  rebuildSceneGroup();
  solidsChanged();
}

void FluidSimulation::placeSolid(uint32_t index, const DCGridSolid& solid) {
  if (!solids_[index].set()) throw std::invalid_argument("Solid " + std::to_string(index) + " is not set");
  placeSolidRows(index, solid);
  solidsChanged();
}

void FluidSimulation::setSolids(const DCGridHostVolume* sdf) {
  if (sdf) validateVolume(*sdf, false);
  submitBeforeReplacingSceneTextures();
  for (uint32_t i = 0; i < DCGRID_MAX_SOLIDS; i++) storeSolid(i, i == 0 ? sdf : nullptr, nullptr);
  rebuildSceneGroup();
  solidsChanged();
}

void FluidSimulation::setSource(uint32_t index, const DCGridHostVolume* volume, const DCGridPlacement* placement) {
  if (volume) validateVolume(*volume, volume->channels != 1);
  submitBeforeReplacingSceneTextures();
  storeSource(index, volume, placement);
  rebuildSceneGroup();
}

void FluidSimulation::placeSource(uint32_t index, const DCGridPlacement& placement) {
  if (!sources_[index].set()) throw std::invalid_argument("Source " + std::to_string(index) + " is not set");
  placeSourceRows(index, placement);
}

bool FluidSimulation::referenceTexture(SceneVolume& slot, WGPUTexture texture, bool solid) {
  if (!texture) throw std::invalid_argument("No texture");
  if (wgpuTextureGetDimension(texture) != WGPUTextureDimension_3D) throw std::invalid_argument("Volume textures must be 3D");
  if (!(wgpuTextureGetUsage(texture) & WGPUTextureUsage_TextureBinding))
    throw std::invalid_argument("Volume textures need the texture binding usage");
  const WGPUTextureFormat format = wgpuTextureGetFormat(texture);
  const bool wide = format == WGPUTextureFormat_R32Float || format == WGPUTextureFormat_RGBA32Float;
  const bool vector = format == WGPUTextureFormat_RGBA16Float || format == WGPUTextureFormat_RGBA32Float;
  if (!wide && !vector && format != WGPUTextureFormat_R16Float)
    throw std::invalid_argument(solid ? "Solid textures must be r16float or r32float"
                                      : "Source textures must be r16float, r32float, rgba16float or rgba32float");
  if (solid && vector) throw std::invalid_argument("Solid textures must be r16float or r32float");
  if (wide && !wgpuDeviceHasFeature(ctx_.device, WGPUFeatureName_Float32Filterable))
    throw std::invalid_argument("32-bit float volumes need a device with the float32-filterable feature");
  wgpuTextureAddRef(texture);
  slot.clear();
  slot.external = GpuHandle<WGPUTexture, wgpuTextureRelease>(texture);
  slot.externalView = TextureView(wgpuTextureCreateView(texture, nullptr));
  return vector;
}

void FluidSimulation::setSolidTexture(uint32_t index, WGPUTexture sdf, const DCGridSolid* solid) {
  submitBeforeReplacingSceneTextures();
  referenceTexture(solids_[index], sdf, true);
  placeSolidRows(index, solid ? *solid : DCGridSolid{});
  flags_.solidMask |= 1u << index;
  rebuildSceneGroup();
  solidsChanged();
}

void FluidSimulation::setSourceTexture(uint32_t index, WGPUTexture volume, const DCGridPlacement* placement) {
  submitBeforeReplacingSceneTextures();
  const bool vector = referenceTexture(sources_[index], volume, false);
  placeSourceRows(index, placement ? *placement : DCGridPlacement{});
  flags_.sourceMask |= 1u << index;
  if (vector)
    flags_.sourceVelocityMask |= 1u << index;
  else
    flags_.sourceVelocityMask &= ~(1u << index);
  rebuildSceneGroup();
}

void FluidSimulation::updateSlot(SceneVolume& slot, const char* what, uint32_t index, const uint32_t* offset,
                                 const DCGridHostVolume& region) {
  const std::string name = std::string(what) + " " + std::to_string(index);
  if (!slot.set()) throw std::invalid_argument(name + " is not set");
  if (!slot.owned.texture) throw std::invalid_argument(name + " is a texture of the caller's; write into it directly");
  const bool vector = slot.owned.format == WGPUTextureFormat_RGBA16Float;
  validateVolume(region, vector);
  const uint32_t size[3] = {slot.owned.extent.width, slot.owned.extent.height, slot.owned.extent.depthOrArrayLayers};
  for (int i = 0; i < 3; i++)
    if (uint64_t(offset[i]) + region.size[i] > size[i])
      throw std::invalid_argument("The region reaches past the volume of " + name);
  // Work recorded before this call reads the old voxels
  submitBeforeReplacingSceneTextures();
  writeVolume(ctx_, slot.owned.texture, offset, region, vector ? 4 : 1);
}

void FluidSimulation::updateSolid(uint32_t index, const uint32_t* offset, const DCGridHostVolume& region) {
  updateSlot(solids_[index], "Solid", index, offset, region);
  solidsChanged();
}

void FluidSimulation::updateSource(uint32_t index, const uint32_t* offset, const DCGridHostVolume& region) {
  updateSlot(sources_[index], "Source", index, offset, region);
}

void FluidSimulation::setSources(const DCGridHostVolume* density, const DCGridHostVolume* velocity) {
  if (density) validateVolume(*density, false);
  if (velocity) validateVolume(*velocity, true);
  submitBeforeReplacingSceneTextures();
  for (uint32_t i = 0; i < DCGRID_MAX_SOURCES; i++)
    storeSource(i, i == 0 ? density : i == 1 ? velocity : nullptr, nullptr);
  rebuildSceneGroup();
}

namespace {
/** Finest cells along the two other axes of a face (map texels). */
std::array<uint32_t, 2> faceSize(const DCGridDesc& d, uint32_t face) {
  switch (face / 2) {
    case 0: return {d.size[1], d.size[2]};
    case 1: return {d.size[0], d.size[2]};
    default: return {d.size[0], d.size[1]};
  }
}
}  // namespace

void FluidSimulation::setInflowMap(uint32_t face, const float* values) {
  if (face >= 6) throw std::invalid_argument("Faces are numbered 0 to 5");
  if (values) {
    auto [u, v] = faceSize(desc_, face);
    faceMapData_[face].assign(values, values + size_t(4) * u * v);
    flags_.faceMapped |= 1u << face;
  } else {
    faceMapData_[face].clear();
    flags_.faceMapped &= ~(1u << face);
  }
  uploadFaceMaps();
}

void FluidSimulation::uploadFaceMaps() {
  submitBeforeReplacingSceneTextures();
  // One layer per face, as large as the largest mapped face
  uint32_t w = 1, h = 1;
  for (uint32_t f = 0; f < 6; f++)
    if (flags_.faceMapped & (1u << f)) {
      auto [u, v] = faceSize(desc_, f);
      w = std::max(w, u);
      h = std::max(h, v);
    }
  faceMaps_ = Texture(ctx_, WGPUTextureDimension_2D, WGPUTextureFormat_RGBA32Float, {w, h, 6},
                      WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst);
  // Recreate the default view as a 2D array (a single layer would default to 2D)
  wgpuTextureViewRelease(faceMaps_.view);
  WGPUTextureViewDescriptor view = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
  view.dimension = WGPUTextureViewDimension_2DArray;
  faceMaps_.view = wgpuTextureCreateView(faceMaps_.texture, &view);
  for (uint32_t f = 0; f < 6; f++) {
    if (!(flags_.faceMapped & (1u << f))) continue;
    auto [u, v] = faceSize(desc_, f);
    WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    dst.texture = faceMaps_.texture;
    dst.origin = {0, 0, f};
    WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
    layout.bytesPerRow = 16 * u;
    layout.rowsPerImage = v;
    const WGPUExtent3D size = {u, v, 1};
    wgpuQueueWriteTexture(ctx_.queue, &dst, faceMapData_[f].data(), faceMapData_[f].size() * 4, &layout, &size);
  }
  if (sceneLayout_) rebuildSceneGroup();
}

// ------------------------------------------------------------------ field output

bool FluidSimulation::sampleField(DCGridField field, WGPUTexture target) {
  if (state_ != State::Ready) return false;
  if (!fieldBuild_) {
    const WGPUTextureFormat formats[3] = {WGPUTextureFormat_R32Float, WGPUTextureFormat_RGBA16Float,
                                          WGPUTextureFormat_RGBA32Float};
    for (uint32_t i = 0; i < 3; i++)
      fieldLayouts_[i] = createLayout(ctx_, {storageTexture(i, formats[i], WGPUTextureViewDimension_3D)});
    std::array<WGPUPipelineLayout, 3> layouts;
    for (uint32_t i = 0; i < 3; i++) layouts[i] = layoutWithGroup3(fieldLayouts_[i]);
    fieldBuild_ = createComputePipelines(
        ctx_, gridSource() + embeddedFile("field.wgsl"), "field",
        [layouts](const std::string& entry) -> WGPUPipelineLayout {
          if (entry == "sample_field_rgba16float") return layouts[1];
          if (entry == "sample_field_rgba32float") return layouts[2];
          return layouts[0];
        },
        [](const std::string& entry) { return entry.rfind("sample_field_", 0) == 0; });
  }
  poll();
  if (!fieldBuild_->done() || fieldBuild_->failed()) return false;

  uint32_t index;
  const char* entry;
  switch (wgpuTextureGetFormat(target)) {
    case WGPUTextureFormat_R32Float: index = 0, entry = "sample_field_r32float"; break;
    case WGPUTextureFormat_RGBA16Float: index = 1, entry = "sample_field_rgba16float"; break;
    case WGPUTextureFormat_RGBA32Float: index = 2, entry = "sample_field_rgba32float"; break;
    default: throw std::invalid_argument("Field textures must be r32float, rgba16float or rgba32float");
  }
  if (wgpuTextureGetDimension(target) != WGPUTextureDimension_3D) throw std::invalid_argument("Field textures must be 3D");
  if (!(wgpuTextureGetUsage(target) & WGPUTextureUsage_StorageBinding))
    throw std::invalid_argument("Field textures need the storage binding usage");
  const uint32_t w = wgpuTextureGetWidth(target), h = wgpuTextureGetHeight(target),
                 d = wgpuTextureGetDepthOrArrayLayers(target);
  TextureView view(wgpuTextureCreateView(target, nullptr));
  BindGroup group = createGroup(ctx_, fieldLayouts_[index], {{index, view}});
  writeParams();
  runner_.dispatch(fieldBuild_->pipelines.at(entry), group_, {(w + 3) / 4, (h + 3) / 4, (d + 3) / 4},
                   {w, h, d, uint32_t(field)}, {sceneGroup_, group}, entry);
  return true;
}

// ------------------------------------------------------------------ initial fields and checkpoints

namespace {
/** A volume as a float32 texture (1 or 4 channels), read with textureLoad (init.wgsl). */
Texture uploadExact(const GpuContext& ctx, const DCGridHostVolume* v, bool vector) {
  const uint32_t channels = vector ? 4 : 1;
  const WGPUExtent3D size = v ? WGPUExtent3D{v->size[0], v->size[1], v->size[2]} : WGPUExtent3D{1, 1, 1};
  Texture t(ctx, WGPUTextureDimension_3D, vector ? WGPUTextureFormat_RGBA32Float : WGPUTextureFormat_R32Float, size,
            WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst);
  const size_t voxels = size_t(size.width) * size.height * size.depthOrArrayLayers;
  std::vector<float> data(voxels * channels, 0.f);
  if (v)
    for (size_t i = 0; i < voxels; i++)
      for (uint32_t c = 0; c < channels && c < 3 && c < v->channels; c++) data[i * channels + c] = v->data[i * v->channels + c];
  WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
  dst.texture = t.texture;
  WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
  layout.bytesPerRow = 4 * channels * size.width;
  layout.rowsPerImage = size.height;
  wgpuQueueWriteTexture(ctx.queue, &dst, data.data(), 4 * data.size(), &layout, &size);
  return t;
}

constexpr char STATE_MAGIC[4] = {'D', 'C', 'G', 'S'};
constexpr uint32_t STATE_VERSION = 1;

/** What a state must match to be loaded into a simulation. */
nlohmann::json stateIdentity(const DCGridDesc& d, const std::vector<const Buffer*>& buffers) {
  nlohmann::json sizes = nlohmann::json::array();
  for (const Buffer* b : buffers) sizes.push_back(b->size);
  return {{"grid", uint32_t(d.grid)},
          {"size", {d.size[0], d.size[1], d.size[2]}},
          {"maxBlocks", d.grid == DCGRID_GRID_ADAPTIVE ? d.maxBlocks : 0},
          {"scalarCount", d.scalarCount},
          {"weather", hasWeather(d)},
          {"buffers", sizes}};
}
}  // namespace

void FluidSimulation::setFields(const DCGridHostVolume* density, const DCGridHostVolume* velocity) {
  if (state_ == State::Failed) throw std::runtime_error(error_);
  if (!density && !velocity) throw std::invalid_argument("dcgridSetFields needs a density or a velocity");
  if (density) validateVolume(*density, false);
  if (velocity) validateVolume(*velocity, true);
  if (!initBuild_) {
    initLayout_ = createLayout(ctx_, {sampledTexture(0, WGPUTextureViewDimension_3D, WGPUTextureSampleType_UnfilterableFloat),
                                      sampledTexture(1, WGPUTextureViewDimension_3D, WGPUTextureSampleType_UnfilterableFloat)});
    WGPUPipelineLayout layout = layoutWithGroup3(initLayout_);
    initBuild_ = createComputePipelines(ctx_, gridSource() + embeddedFile("init.wgsl") + "\n" + initSource(), "init",
                                        [layout](const std::string&) { return layout; });
  }
  FieldInit f;
  f.density = uploadExact(ctx_, density, false);
  f.velocity = uploadExact(ctx_, velocity, true);
  f.mask = (density ? 1u : 0u) | (velocity ? 2u : 0u);
  f.group = createGroup(ctx_, initLayout_, {{0, f.density.view}, {1, f.velocity.view}});
  fieldInit_ = std::move(f);
  loading_ = false;
  if (state_ == State::Ready) state_ = State::Resetting;
  poll();
}

void FluidSimulation::runInit(const std::string& name, std::array<uint32_t, 3> workgroups) {
  runner_.dispatch(initBuild_->pipelines.at(name), group_, workgroups, {fieldInit_->mask, 0, 0, 0},
                   {sceneGroup_, fieldInit_->group}, name.c_str());
}

void FluidSimulation::saveState(StateCallback callback) {
  if (state_ == State::Failed) throw std::runtime_error(error_);
  savesWaiting_++;
  auto header = std::make_shared<nlohmann::json>();
  readBack(
      [this, header]() -> std::unique_ptr<Buffer> {
        // The adaptive grid's scores of the last step belong to the state: wait for them
        if (readbackPending()) return nullptr;
        savesWaiting_--;
        const std::vector<const Buffer*> buffers = stateBuffers();
        uint64_t total = 0;
        for (const Buffer* b : buffers) total += b->size;
        auto staging = std::make_unique<Buffer>(ctx_, std::max<uint64_t>(total, 4), WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst,
                                                "state readback");
        uint64_t offset = 0;
        for (const Buffer* b : buffers) {
          runner_.copy(*b, 0, *staging, offset, b->size);
          offset += b->size;
        }
        *header = {{"identity", stateIdentity(desc_, buffers)}, {"steps", steps_}, {"host", hostState()}};
        return staging;
      },
      [this, header, callback = std::move(callback)](const std::vector<uint8_t>* bytes) {
        if (!bytes) {
          if (header->is_null()) savesWaiting_--;  // never recorded (the simulation failed or was destroyed)
          return callback(DCGRID_ERROR_DEVICE, nullptr);
        }
        // Magic, version, header length, the header (JSON) padded to 4 bytes, the buffers
        const std::string text = header->dump();
        const uint32_t length = uint32_t(text.size()), padded = (length + 3) / 4 * 4;
        std::vector<uint8_t> state(12 + padded);
        std::memcpy(state.data(), STATE_MAGIC, 4);
        std::memcpy(state.data() + 4, &STATE_VERSION, 4);
        std::memcpy(state.data() + 8, &length, 4);
        std::memcpy(state.data() + 12, text.data(), length);
        uint64_t total = 0;
        for (const Buffer* b : stateBuffers()) total += b->size;
        state.insert(state.end(), bytes->begin(), bytes->begin() + total);
        callback(DCGRID_SUCCESS, &state);
      });
}

void FluidSimulation::loadState(const uint8_t* data, size_t size) {
  if (state_ == State::Failed) throw std::runtime_error(error_);
  if (state_ != State::Ready) throw NotReady("Load a state into a simulation that is ready");
  uint32_t version = 0, length = 0;
  if (size < 12 || std::memcmp(data, STATE_MAGIC, 4) != 0) throw std::invalid_argument("Not a DCGrid state");
  std::memcpy(&version, data + 4, 4);
  std::memcpy(&length, data + 8, 4);
  if (version != STATE_VERSION) throw std::invalid_argument("Unsupported state version " + std::to_string(version));
  const uint64_t padded = (uint64_t(length) + 3) / 4 * 4;
  if (12 + padded > size) throw std::invalid_argument("Truncated state");
  const nlohmann::json header = nlohmann::json::parse(data + 12, data + 12 + length, nullptr, false);
  if (header.is_discarded()) throw std::invalid_argument("Corrupt state header");
  const std::vector<const Buffer*> buffers = stateBuffers();
  if (header.value("identity", nlohmann::json()) != stateIdentity(desc_, buffers))
    throw std::invalid_argument("The state belongs to a simulation with another grid, size, block budget, scalar fields or extensions");
  uint64_t offset = 12 + padded;
  for (const Buffer* b : buffers) offset += b->size;
  if (offset != size) throw std::invalid_argument("Truncated state");
  offset = 12 + padded;
  for (const Buffer* b : buffers) {
    runner_.write(*b, 0, data + offset, b->size);
    offset += b->size;
  }
  steps_ = header.value("steps", uint64_t(0));
  version_++;
  fieldInit_.reset();
  restoreHostState(header.value("host", nlohmann::json::object()));
  runner_.submit();
  state_ = State::Resetting;
  resetRequested_ = false;
  loading_ = true;
  poll();
}

// ------------------------------------------------------------------ render module

Renderer::Renderer(FluidSimulation& sim) : sim_(sim) {
  const GpuContext& ctx = sim.ctx_;
  renderLayout_ = createLayout(ctx, {storageTexture(0, WGPUTextureFormat_RGBA8Unorm, WGPUTextureViewDimension_2D),
                                     sampledTexture(1, WGPUTextureViewDimension_3D), filteringSampler(2),
                                     storageTexture(7, WGPUTextureFormat_RGBA16Float, WGPUTextureViewDimension_2D),
                                     sampledTexture(8, WGPUTextureViewDimension_2D, WGPUTextureSampleType_Depth),
                                     storageTexture(9, WGPUTextureFormat_R32Float, WGPUTextureViewDimension_2D),
                                     storageTexture(10, WGPUTextureFormat_RGBA16Float, WGPUTextureViewDimension_2DArray)});
  const WGPUExtent3D one = {1, 1, 1};
  noImage_ = Texture(ctx, WGPUTextureDimension_2D, WGPUTextureFormat_RGBA8Unorm, one, WGPUTextureUsage_StorageBinding);
  noHdr_ = Texture(ctx, WGPUTextureDimension_2D, WGPUTextureFormat_RGBA16Float, one, WGPUTextureUsage_StorageBinding);
  noDepth_ = Texture(ctx, WGPUTextureDimension_2D, WGPUTextureFormat_Depth32Float, one, WGPUTextureUsage_TextureBinding);
  noDepthOut_ = Texture(ctx, WGPUTextureDimension_2D, WGPUTextureFormat_R32Float, one, WGPUTextureUsage_StorageBinding);
  noSlabs_ = Texture(ctx, WGPUTextureDimension_2D, WGPUTextureFormat_RGBA16Float, one,
                     WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding);
  noSlabsView_ = arrayView(noSlabs_);
  lightLayout_ = createLayout(ctx, {storageTexture(3, WGPUTextureFormat_RGBA16Float, WGPUTextureViewDimension_3D),
                                    sampledTexture(5, WGPUTextureViewDimension_3D), filteringSampler(6),
                                    sampledTexture(16, WGPUTextureViewDimension_3D, WGPUTextureSampleType_UnfilterableFloat)});
  // light_foreign reads other domains' density volumes, so it does without the scene (group 2) to
  // stay within the sampled textures per stage
  foreignLayout_ = createLayout(ctx, {storageTexture(11, WGPUTextureFormat_R32Float, WGPUTextureViewDimension_3D),
                                      sampledTexture(12, WGPUTextureViewDimension_3D), sampledTexture(13, WGPUTextureViewDimension_3D),
                                      sampledTexture(14, WGPUTextureViewDimension_3D), filteringSampler(15)});
  emptyLayout_ = createLayout(ctx, {});
  emptyGroup_ = createGroup(ctx, emptyLayout_, {});
  foreignPipelineLayout_ = createPipelineLayout(ctx, {sim.groupLayout_, sim.runner_.argsLayout(), emptyLayout_, foreignLayout_});
  {
    std::vector<WGPUBindGroupLayoutEntry> entries;
    WGPUBindGroupLayoutEntry u = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
    u.binding = 0;
    u.visibility = WGPUShaderStage_Compute;
    u.buffer.type = WGPUBufferBindingType_Uniform;
    entries.push_back(u);
    for (uint32_t i = 1; i <= DCGRID_MAX_RENDER_LAYERS; i++)
      entries.push_back(sampledTexture(i, WGPUTextureViewDimension_2DArray, WGPUTextureSampleType_UnfilterableFloat));
    entries.push_back(storageTexture(5, WGPUTextureFormat_RGBA8Unorm, WGPUTextureViewDimension_2D));
    entries.push_back(storageTexture(6, WGPUTextureFormat_RGBA16Float, WGPUTextureViewDimension_2D));
    compositeLayout_ = createLayout(ctx, entries);
  }
  compositePipelineLayout_ = createPipelineLayout(ctx, {compositeLayout_, sim.runner_.argsLayout()});
  compositeParams_ = Buffer(ctx, 16, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, "composite");
  {
    WGPUPipelineLayout composite = compositePipelineLayout_;
    compositeBuild_ = createComputePipelines(ctx, embeddedFile("composite.wgsl"), "composite",
                                             [composite](const std::string&) { return composite; });
  }
  densityLayout_ =
      createLayout(ctx, {storageTexture(4, WGPUTextureFormat_RGBA16Float, WGPUTextureViewDimension_3D)});
  WGPUPipelineLayout render = sim.layoutWithGroup3(renderLayout_);
  WGPUPipelineLayout light = sim.layoutWithGroup3(lightLayout_);
  WGPUPipelineLayout density = sim.layoutWithGroup3(densityLayout_);
  WGPUPipelineLayout foreign = foreignPipelineLayout_;
  build_ = createComputePipelines(
      ctx, sim.gridSource() + embeddedFile("raymarch.wgsl"), "render",
      [=](const std::string& entry) -> WGPUPipelineLayout {
        if (entry == "light_volume") return light;
        if (entry == "light_density") return density;
        if (entry == "light_foreign") return foreign;
        return render;
      },
      [](const std::string& entry) {
        return entry == "render" || entry == "render_hdr" || entry == "render_slabs" || entry == "light_volume" ||
               entry == "light_density" || entry == "light_foreign";
      });

  WGPUSamplerDescriptor s = WGPU_SAMPLER_DESCRIPTOR_INIT;
  s.magFilter = WGPUFilterMode_Linear;
  s.minFilter = WGPUFilterMode_Linear;
  sampler_ = Sampler(wgpuDeviceCreateSampler(ctx.device, &s));
  resizeLight(128);
}

void Renderer::resizeLight(uint32_t voxels) {
  const GpuContext& ctx = sim_.ctx_;
  const uint32_t* grid = sim_.desc_.size;
  // A whole number of finest cells per voxel
  const uint32_t factor = std::max(1u, uint32_t(std::ceil(*std::max_element(grid, grid + 3) / double(voxels))));
  if (factor == lightFactor_ && lightTexture_.texture) {
    lightVoxels_ = voxels;
    return;
  }
  // Recorded work may still use the old textures
  if (sim_.runner_.recording()) sim_.runner_.submit();
  lightVoxels_ = voxels;
  lightFactor_ = factor;
  for (int i = 0; i < 3; i++) lightSize_[i] = std::max(1u, uint32_t(std::ceil(grid[i] / double(lightFactor_))));
  const WGPUExtent3D size = {lightSize_[0], lightSize_[1], lightSize_[2]};
  const WGPUTextureUsage usage = WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding;
  lightTexture_ = Texture(ctx, WGPUTextureDimension_3D, WGPUTextureFormat_RGBA16Float, size, usage);
  densityTexture_ = Texture(ctx, WGPUTextureDimension_3D, WGPUTextureFormat_RGBA16Float, size, usage);
  foreignTexture_ = Texture(ctx, WGPUTextureDimension_3D, WGPUTextureFormat_R32Float, size, usage);
  lightGroup_ = createGroup(ctx, lightLayout_,
                            {{3, lightTexture_.view}, {5, densityTexture_.view}, {6, nullptr, sampler_}, {16, foreignTexture_.view}});
  densityGroup_ = createGroup(ctx, densityLayout_, {{4, densityTexture_.view}});
  invalidate();
}

bool Renderer::ready() const {
  return build_->done() && !build_->failed() && compositeBuild_->done() && !compositeBuild_->failed();
}

std::string Renderer::error() const {
  if (build_->done() && build_->failed()) return build_->message();
  return compositeBuild_->done() ? compositeBuild_->message() : std::string();
}

uint32_t Renderer::inFlight() {
  // Submissions finish in order: drop the finished ones from the front
  size_t done = 0;
  while (done < renders_.size() && sim_.runner_.done(renders_[done])) done++;
  renders_.erase(renders_.begin(), renders_.begin() + done);
  return uint32_t(renders_.size());
}

bool Renderer::busy() { return inFlight() > 0; }

namespace {
/** The rotation of the settings' domain transform; false if the transform is the identity. */
bool domainRotation(const DCGridRenderSettings& s, double R[3][3]) {
  double q[4] = {s.domainRotation[0], s.domainRotation[1], s.domainRotation[2], s.domainRotation[3]};
  const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  const bool moved = s.domainPosition[0] != 0 || s.domainPosition[1] != 0 || s.domainPosition[2] != 0;
  if (n == 0 && !moved) return false;
  if (n == 0) {
    q[0] = q[1] = q[2] = 0;
    q[3] = 1;
  } else {
    for (double& c : q) c /= n;
  }
  const double x = q[0], y = q[1], z = q[2], w = q[3];
  const double M[3][3] = {{1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)},
                          {2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)},
                          {2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)}};
  std::memcpy(R, M, sizeof M);
  return true;
}

/** Domain = Rᵀ (world - position) for points, Rᵀ world for directions. */
void toDomain(const double R[3][3], const DCGridRenderSettings& s, const float* v, float* out, bool point) {
  double d[3];
  for (int i = 0; i < 3; i++) d[i] = v[i] - (point ? s.domainPosition[i] : 0.f);
  for (int k = 0; k < 3; k++) out[k] = float(R[0][k] * d[0] + R[1][k] * d[1] + R[2][k] * d[2]);
}

/** The settings with the lights moved into domain coordinates. */
DCGridRenderSettings domainLights(const DCGridRenderSettings& world) {
  double R[3][3];
  if (!domainRotation(world, R)) return world;
  DCGridRenderSettings s = world;
  for (uint32_t i = 0; i < std::min(world.lightCount, uint32_t(DCGRID_MAX_LIGHTS)); i++) {
    toDomain(R, world, world.lights[i].position, s.lights[i].position, true);
    toDomain(R, world, world.lights[i].direction, s.lights[i].direction, false);
  }
  return s;
}

/** The camera in domain coordinates: the inverse of the settings' domain transform applied to it. */
DCGridCamera domainCamera(const DCGridCamera& world, const DCGridRenderSettings& s) {
  double R[3][3];
  if (!domainRotation(s, R)) return world;
  auto toDomain = [&](const float* v, float* out, bool point) { ::toDomain(R, s, v, out, point); };
  DCGridCamera c = world;
  if (world.useMatrix) {
    // Domain = D × world with D = [Rᵀ, -Rᵀ position]; the matrix maps clip to world, so D × matrix
    double Dm[4][4] = {};
    for (int r = 0; r < 3; r++) {
      for (int k = 0; k < 3; k++) Dm[r][k] = R[k][r];
      Dm[r][3] = -(R[0][r] * s.domainPosition[0] + R[1][r] * s.domainPosition[1] + R[2][r] * s.domainPosition[2]);
    }
    Dm[3][3] = 1;
    const float* m = world.inverseViewProjection;  // column-major: m[4 * col + row]
    for (int col = 0; col < 4; col++)
      for (int row = 0; row < 4; row++) {
        double v = 0;
        for (int k = 0; k < 4; k++) v += Dm[row][k] * m[4 * col + k];
        c.inverseViewProjection[4 * col + row] = float(v);
      }
  }
  toDomain(world.eye, c.eye, true);
  toDomain(world.right, c.right, false);
  toDomain(world.up, c.up, false);
  toDomain(world.forward, c.forward, false);
  toDomain(world.sunDirection, c.sunDirection, false);
  return c;
}
}  // namespace

void Renderer::prepare(const DCGridRenderSettings& settings) {
  if (settings.lightResolution > 1024) throw std::invalid_argument("The light volume has at most 1024 voxels per axis");
  const uint32_t voxels = settings.lightResolution ? settings.lightResolution : 128;
  if (voxels != lightVoxels_) resizeLight(voxels);
  if (settings.lightCount > DCGRID_MAX_LIGHTS) throw std::invalid_argument("At most 4 lights besides the sun");
  for (uint32_t i = 0; i < settings.lightCount; i++)
    if (settings.lights[i].type > DCGRID_LIGHT_SPOT) throw std::invalid_argument("Unknown light type");
  if (settings.emissionField > 1 + sim_.desc_.scalarCount)
    throw std::invalid_argument("The emission field is 0 (none), 1 (density) or 2 + an extra scalar field");
  if (settings.smokeRampCount > 4 || settings.emissionRampCount > 4) throw std::invalid_argument("Ramps have at most 4 stops");
}

void Renderer::recordLightDensity() {
  {
    ProfilePhase phase("empty space");
    sim_.prepareEmptySpace();
  }
  ProfilePhase phase("light volume");
  auto [x, y, z] = lightSize_;
  const std::array<uint32_t, 3> wg = {(x + 3) / 4, (y + 3) / 4, (z + 3) / 4};
  sim_.runner_.dispatch(build_->pipelines.at("light_density"), sim_.group_, wg, {x, y, z, lightFactor_},
                        {sim_.sceneGroup_, densityGroup_}, "light_density");
}

void Renderer::recordLightVolume(bool foreign) {
  ProfilePhase phase("light volume");
  (void)foreign;
  auto [x, y, z] = lightSize_;
  const std::array<uint32_t, 3> wg = {(x + 3) / 4, (y + 3) / 4, (z + 3) / 4};
  sim_.runner_.dispatch(build_->pipelines.at("light_volume"), sim_.group_, wg, {x, y, z, lightFactor_},
                        {sim_.sceneGroup_, lightGroup_}, "light_volume");
}

void Renderer::render(const DCGridCamera& worldCamera, const DCGridRenderSettings& settings,
                      const DCGridRenderTargets& targets) {
  const DCGridCamera camera = domainCamera(worldCamera, settings);
  const WGPUTexture target = targets.color;
  if (!target) throw std::invalid_argument("A render needs a color target");
  const WGPUTextureFormat format = wgpuTextureGetFormat(target);
  if (format != WGPUTextureFormat_RGBA8Unorm && format != WGPUTextureFormat_RGBA16Float)
    throw std::invalid_argument("Render targets must be rgba8unorm or rgba16float");
  const bool hdr = format == WGPUTextureFormat_RGBA16Float;
  if (!(wgpuTextureGetUsage(target) & WGPUTextureUsage_StorageBinding))
    throw std::invalid_argument("Render targets need the storage binding usage");
  const uint32_t w = wgpuTextureGetWidth(target), h = wgpuTextureGetHeight(target);
  if (targets.depth) {
    if (!camera.useMatrix) throw std::invalid_argument("A depth input needs a matrix camera (the projection that wrote it)");
    const WGPUTextureFormat f = wgpuTextureGetFormat(targets.depth);
    if (f != WGPUTextureFormat_Depth32Float && f != WGPUTextureFormat_Depth24Plus && f != WGPUTextureFormat_Depth16Unorm &&
        f != WGPUTextureFormat_Depth24PlusStencil8 && f != WGPUTextureFormat_Depth32FloatStencil8)
      throw std::invalid_argument("The depth input needs a depth format");
    if (!(wgpuTextureGetUsage(targets.depth) & WGPUTextureUsage_TextureBinding))
      throw std::invalid_argument("The depth input needs the texture binding usage");
  }
  if (targets.depthOut) {
    if (wgpuTextureGetFormat(targets.depthOut) != WGPUTextureFormat_R32Float ||
        !(wgpuTextureGetUsage(targets.depthOut) & WGPUTextureUsage_StorageBinding))
      throw std::invalid_argument("The depth output must be r32float with the storage binding usage");
    if (wgpuTextureGetWidth(targets.depthOut) != w || wgpuTextureGetHeight(targets.depthOut) != h)
      throw std::invalid_argument("The depth output needs the color target's size");
  }
  prepare(settings);
  ViewState& view = sim_.view_;
  view.camera = camera;
  view.settings = domainLights(settings);
  view.hostDepth = targets.depth != nullptr;
  view.depthOutput = targets.depthOut != nullptr;
  view.resolution = {w, h};
  view.slabCount = view.boxCount = view.foreignCount = 0;
  sim_.writeParams();
  auto& pipelines = build_->pipelines;
  Runner& runner = sim_.runner_;
  // The light volume depends on the simulation state, the sun and the render settings
  const bool sunMoved = std::memcmp(lightSun_.data(), camera.sunDirection, sizeof lightSun_) != 0;
  const bool settingsChanged = std::memcmp(&lightSettings_, &settings, sizeof settings) != 0;
  if (lightVersion_ != sim_.version_ || sunMoved || settingsChanged || !multiKey_.empty()) {
    multiKey_.clear();
    lightVersion_ = sim_.version_;
    std::memcpy(lightSun_.data(), camera.sunDirection, sizeof lightSun_);
    lightSettings_ = settings;
    recordLightDensity();
    recordLightVolume(false);
  }
  // Created per render: cheap, and never refers to a texture the caller has since replaced
  TextureView out(wgpuTextureCreateView(target, nullptr));
  TextureView depthIn, depthOut;
  if (targets.depth) {
    WGPUTextureViewDescriptor d = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
    d.aspect = WGPUTextureAspect_DepthOnly;
    depthIn = TextureView(wgpuTextureCreateView(targets.depth, &d));
  }
  if (targets.depthOut) depthOut = TextureView(wgpuTextureCreateView(targets.depthOut, nullptr));
  BindGroup group = createGroup(sim_.ctx_, renderLayout_,
                                {{0, hdr ? noImage_.view : out.get()},
                                 {1, lightTexture_.view},
                                 {2, nullptr, sampler_},
                                 {7, hdr ? out.get() : noHdr_.view},
                                 {8, targets.depth ? depthIn.get() : noDepth_.view},
                                 {9, targets.depthOut ? depthOut.get() : noDepthOut_.view},
                                 {10, noSlabsView_.get()}});
  ProfilePhase phase("raymarch");
  const char* entry = hdr ? "render_hdr" : "render";
  runner.dispatch(pipelines.at(entry), sim_.group_, {(w + 7) / 8, (h + 7) / 8, 1}, {}, {sim_.sceneGroup_, group}, entry);
  submitted(runner.submit());
}

// ------------------------------------------------------------------ several simulations in one image

namespace {
/** Where a domain lies: world = R (cells × dx) + position. */
struct DomainFrame {
  double R[3][3];
  double p[3];
  double dx;
  double g[3];
};

DomainFrame domainFrame(const DCGridDesc& d, const DCGridRenderSettings& s) {
  DomainFrame f{};
  if (!domainRotation(s, f.R))
    for (int i = 0; i < 3; i++) f.R[i][i] = 1;
  for (int i = 0; i < 3; i++) f.p[i] = s.domainPosition[i], f.g[i] = d.size[i];
  f.dx = d.cellSize;
  return f;
}

/** Rows mapping domain a's cells to domain b's unit cube: u = (Rbᵀ (Ra c dxa + pa - pb) / dxb) / gb. */
void domainRows(const DomainFrame& a, const DomainFrame& b, float* rows) {
  for (int r = 0; r < 3; r++) {
    const double scale = 1 / (b.dx * b.g[r]);
    for (int c = 0; c < 3; c++) {
      double v = 0;
      for (int k = 0; k < 3; k++) v += b.R[k][r] * a.R[k][c];
      rows[4 * r + c] = float(v * a.dx * scale);
    }
    double o = 0;
    for (int k = 0; k < 3; k++) o += b.R[k][r] * (a.p[k] - b.p[k]);
    rows[4 * r + 3] = float(o * scale);
  }
}

template <typename T>
void appendBytes(std::vector<uint8_t>& out, const T& value) {
  const auto* b = reinterpret_cast<const uint8_t*>(&value);
  out.insert(out.end(), b, b + sizeof value);
}
}  // namespace

void Renderer::renderMulti(const std::vector<Layer>& layers, const DCGridCamera& worldCamera,
                           const DCGridRenderTargets& targets, uint32_t slabs) {
  const size_t n = layers.size();
  if (n < 1 || n > DCGRID_MAX_RENDER_LAYERS)
    throw std::invalid_argument("A multi render draws 1 to " + std::to_string(DCGRID_MAX_RENDER_LAYERS) + " simulations");
  if (slabs > 32) throw std::invalid_argument("A multi render has at most 32 slabs");
  if (slabs == 0) slabs = 16;
  Renderer& first = *layers[0].renderer;
  for (size_t i = 0; i < n; i++) {
    const Renderer& r = *layers[i].renderer;
    if (r.sim_.ctx_.device != first.sim_.ctx_.device)
      throw std::invalid_argument("The simulations of a multi render share a device");
    for (size_t j = 0; j < i; j++)
      if (&layers[j].renderer->sim_ == &r.sim_) throw std::invalid_argument("A simulation appears twice in a multi render");
  }
  const WGPUTexture target = targets.color;
  const WGPUTextureFormat format = wgpuTextureGetFormat(target);
  if (format != WGPUTextureFormat_RGBA8Unorm && format != WGPUTextureFormat_RGBA16Float)
    throw std::invalid_argument("Render targets must be rgba8unorm or rgba16float");
  if (!(wgpuTextureGetUsage(target) & WGPUTextureUsage_StorageBinding))
    throw std::invalid_argument("Render targets need the storage binding usage");
  if (targets.depthOut) throw std::invalid_argument("Multi renders have no depth output");
  if (targets.depth && !worldCamera.useMatrix)
    throw std::invalid_argument("A depth input needs a matrix camera (the projection that wrote it)");
  const bool hdr = format == WGPUTextureFormat_RGBA16Float;
  const uint32_t w = wgpuTextureGetWidth(target), h = wgpuTextureGetHeight(target);

  std::vector<DomainFrame> frames;
  for (const Layer& l : layers) frames.push_back(domainFrame(l.renderer->sim_.desc_, *l.settings));
  // The light volumes depend on every simulation, every placement and the sun
  std::vector<uint8_t> key;
  for (const Layer& l : layers) {
    appendBytes(key, l.renderer->sim_.version_);
    appendBytes(key, *l.settings);
  }
  appendBytes(key, worldCamera.sunDirection);
  bool dirty = false;
  for (const Layer& l : layers) dirty |= l.renderer->multiKey_ != key;

  // Phase 1: parameters and each domain's density volume
  for (size_t i = 0; i < n; i++) {
    Renderer& r = *layers[i].renderer;
    const DCGridRenderSettings& settings = *layers[i].settings;
    r.prepare(settings);
    ViewState& view = r.sim_.view_;
    view.camera = domainCamera(worldCamera, settings);
    view.settings = domainLights(settings);
    view.hostDepth = targets.depth != nullptr;
    view.depthOutput = false;
    view.resolution = {w, h};
    view.slabCount = slabs;
    view.boxCount = uint32_t(n);
    view.foreignCount = uint32_t(n - 1);
    view.boxXform.fill(0);
    view.foreignXform.fill(0);
    for (size_t j = 0, k = 0; j < n; j++) {
      domainRows(frames[i], frames[j], &view.boxXform[12 * j]);
      if (j != i) domainRows(frames[i], frames[j], &view.foreignXform[12 * k++]);
    }
    r.sim_.writeParams();
    if (dirty) r.recordLightDensity();
    r.sim_.runner_.submit();
  }

  // Phase 2: shadows through the other domains, light volumes, each domain's slabs
  TextureView depthIn;
  if (targets.depth) {
    WGPUTextureViewDescriptor d = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
    d.aspect = WGPUTextureAspect_DepthOnly;
    depthIn = TextureView(wgpuTextureCreateView(targets.depth, &d));
  }
  for (size_t i = 0; i < n; i++) {
    Renderer& r = *layers[i].renderer;
    const GpuContext& ctx = r.sim_.ctx_;
    Runner& runner = r.sim_.runner_;
    auto& pipelines = r.build_->pipelines;
    if (dirty) {
      auto [x, y, z] = r.lightSize_;
      const std::array<uint32_t, 3> wg = {(x + 3) / 4, (y + 3) / 4, (z + 3) / 4};
      if (n > 1) {
        std::vector<GroupEntry> entries = {{11, r.foreignTexture_.view}, {15, nullptr, r.sampler_}};
        for (uint32_t j = 0, k = 0; k < 3; j++) {
          if (j == i) continue;
          entries.push_back({12 + k, j < n ? layers[j].renderer->densityTexture_.view : r.densityTexture_.view});
          k++;
        }
        BindGroup foreign = createGroup(ctx, r.foreignLayout_, entries);
        ProfilePhase phase("light volume");
        runner.dispatch(pipelines.at("light_foreign"), r.sim_.group_, wg, {x, y, z, r.lightFactor_},
                        {r.emptyGroup_, foreign}, "light_foreign");
      }
      r.recordLightVolume(n > 1);
      r.multiKey_ = key;
      r.lightVersion_ = ~0ull;  // single renders recompute it
    }
    if (!r.slabs_.texture || r.slabs_.extent.width != w || r.slabs_.extent.height != h ||
        r.slabs_.extent.depthOrArrayLayers != slabs) {
      if (runner.recording()) runner.submit();
      r.slabs_ = Texture(ctx, WGPUTextureDimension_2D, WGPUTextureFormat_RGBA16Float, {w, h, slabs},
                         WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding);
      r.slabsView_ = arrayView(r.slabs_);
    }
    BindGroup group = createGroup(ctx, r.renderLayout_,
                                  {{0, r.noImage_.view},
                                   {1, r.lightTexture_.view},
                                   {2, nullptr, r.sampler_},
                                   {7, r.noHdr_.view},
                                   {8, targets.depth ? depthIn.get() : r.noDepth_.view},
                                   {9, r.noDepthOut_.view},
                                   {10, r.slabsView_.get()}});
    ProfilePhase phase("raymarch");
    runner.dispatch(pipelines.at("render_slabs"), r.sim_.group_, {(w + 7) / 8, (h + 7) / 8, 1}, {}, {r.sim_.sceneGroup_, group},
                    "render_slabs");
    r.submitted(runner.submit());
  }

  // Phase 3: the slabs front to back into the target, on the first simulation's queue submissions
  const uint32_t params[4] = {uint32_t(n), slabs, layers[0].settings->premultiplied != 0, hdr};
  Runner& runner = first.sim_.runner_;
  runner.write(first.compositeParams_, 0, params, sizeof params);
  TextureView out(wgpuTextureCreateView(target, nullptr));
  std::vector<GroupEntry> entries = {{0, nullptr, nullptr, first.compositeParams_.buffer, 16},
                                     {5, hdr ? first.noImage_.view : out.get()},
                                     {6, hdr ? out.get() : first.noHdr_.view}};
  for (uint32_t i = 0; i < DCGRID_MAX_RENDER_LAYERS; i++)
    entries.push_back({1 + i, i < n ? layers[i].renderer->slabsView_.get() : first.noSlabsView_.get()});
  BindGroup group = createGroup(first.sim_.ctx_, first.compositeLayout_, entries);
  ProfilePhase phase("composite");
  runner.dispatch(first.compositeBuild_->pipelines.at("composite"), group, {(w + 7) / 8, (h + 7) / 8, 1}, {}, {}, "composite");
  first.submitted(runner.submit());
}
