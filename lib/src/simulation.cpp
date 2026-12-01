// Port of web/src/simulation.ts
#include "simulation.h"

#include <algorithm>
#include <cmath>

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

WGPUBindGroupLayoutEntry sampledTexture3d(uint32_t binding) {
  WGPUBindGroupLayoutEntry e = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
  e.binding = binding;
  e.visibility = WGPUShaderStage_Compute;
  e.texture.sampleType = WGPUTextureSampleType_Float;
  e.texture.viewDimension = WGPUTextureViewDimension_3D;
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
};

BindGroup createGroup(const GpuContext& ctx, WGPUBindGroupLayout layout, const std::vector<GroupEntry>& entries) {
  std::vector<WGPUBindGroupEntry> e;
  for (const GroupEntry& g : entries) {
    WGPUBindGroupEntry b = WGPU_BIND_GROUP_ENTRY_INIT;
    b.binding = g.binding;
    b.textureView = g.view;
    b.sampler = g.sampler;
    e.push_back(b);
  }
  WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  desc.layout = layout;
  desc.entryCount = e.size();
  desc.entries = e.data();
  return BindGroup(wgpuDeviceCreateBindGroup(ctx.device, &desc));
}
}  // namespace

RenderLayouts::RenderLayouts(const GpuContext& ctx) {
  render = createLayout(ctx, {storageTexture(0, WGPUTextureFormat_RGBA8Unorm, WGPUTextureViewDimension_2D),
                              sampledTexture3d(1), filteringSampler(2)});
  light = createLayout(ctx, {storageTexture(3, WGPUTextureFormat_RGBA16Float, WGPUTextureViewDimension_3D),
                             sampledTexture3d(5), filteringSampler(6)});
  lightDensity = createLayout(ctx, {storageTexture(4, WGPUTextureFormat_RGBA16Float, WGPUTextureViewDimension_3D)});
  WGPUSamplerDescriptor s = WGPU_SAMPLER_DESCRIPTOR_INIT;
  s.magFilter = WGPUFilterMode_Linear;
  s.minFilter = WGPUFilterMode_Linear;
  sampler = Sampler(wgpuDeviceCreateSampler(ctx.device, &s));
}

FluidSimulation::FluidSimulation(const GpuContext& ctx, const RenderLayouts& layouts, const SimParams& params,
                                 int storageBuffers)
    : ctx_(ctx),
      params_(params),
      runner_(ctx),
      paramsBuffer_(ctx, paramsSize(), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, "params"),
      layouts_(layouts) {
  std::vector<WGPUBindGroupLayoutEntry> entries;
  for (int i = 0; i <= storageBuffers; i++) {
    WGPUBindGroupLayoutEntry e = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
    e.binding = uint32_t(i);
    e.visibility = WGPUShaderStage_Compute;
    e.buffer.type = i == 0 ? WGPUBufferBindingType_Uniform : WGPUBufferBindingType_Storage;
    entries.push_back(e);
  }
  groupLayout_ = createLayout(ctx, entries);
  computeLayout_ = createPipelineLayout(ctx, {groupLayout_, runner_.argsLayout()});
  renderLayout_ = createPipelineLayout(ctx, {groupLayout_, runner_.argsLayout(), layouts.render});
  lightLayout_ = createPipelineLayout(ctx, {groupLayout_, runner_.argsLayout(), layouts.light});
  lightDensityLayout_ = createPipelineLayout(ctx, {groupLayout_, runner_.argsLayout(), layouts.lightDensity});

  // Light volume of at most 128 voxels along each axis
  const int grid[3] = {params.gx, params.gy, params.gz};
  lightFactor_ = std::max(1u, uint32_t(std::ceil(*std::max_element(grid, grid + 3) / 128.0)));
  for (int i = 0; i < 3; i++) lightSize_[i] = std::max(1u, uint32_t(std::ceil(grid[i] / double(lightFactor_))));
  const WGPUExtent3D size = {lightSize_[0], lightSize_[1], lightSize_[2]};
  const WGPUTextureUsage usage = WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding;
  lightTexture_ = Texture(ctx, WGPUTextureDimension_3D, WGPUTextureFormat_RGBA16Float, size, usage);
  densityTexture_ = Texture(ctx, WGPUTextureDimension_3D, WGPUTextureFormat_RGBA16Float, size, usage);
  lightGroup_ = createGroup(ctx, layouts.light,
                            {{3, lightTexture_.view}, {5, densityTexture_.view}, {6, nullptr, layouts.sampler}});
  densityGroup_ = createGroup(ctx, layouts.lightDensity, {{4, densityTexture_.view}});
}

FluidSimulation::~FluidSimulation() { runner_.waitIdle(); }

void FluidSimulation::buildPipelines(const std::string& source, const std::string& label) {
  auto pipelines = createComputePipelines(ctx_, source, label, [&](const std::string& entry) -> WGPUPipelineLayout {
    if (entry == "render") return renderLayout_;
    if (entry == "light_volume") return lightLayout_;
    if (entry == "light_density") return lightDensityLayout_;
    return computeLayout_;
  });
  for (auto& [name, p] : pipelines) pipelines_[name] = std::move(p);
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
  if (!profiler.enabled) return runner_.dispatch(it->second, group_, workgroups, args);
  // Multigrid and per-level kernels are labelled with their level (args.a)
  static const std::vector<std::string> perLevel = {"jacobi", "prolongate", "accumulate", "restrict_divergence",
                                                    "set_fluidity", "propagate_values", "surface_mip"};
  std::string label = name;
  if (std::find(perLevel.begin(), perLevel.end(), name) != perLevel.end()) label += " L" + std::to_string(args[0]);
  runner_.dispatch(it->second, group_, workgroups, args, nullptr, label.c_str());
}

void FluidSimulation::writeParams(const SimParams& params, const CameraState& camera) {
  ProfilePhase phase("params upload");
  auto bytes = packParams(params, camera, tables());
  runner_.write(paramsBuffer_, 0, bytes.data(), bytes.size());
}

uint64_t FluidSimulation::submitStep(std::function<void()> onComplete) {
  lastStep_ = runner_.submit(std::move(onComplete));
  if (lastStep_) stepsInFlight_.push_back(lastStep_);
  return lastStep_;
}

bool FluidSimulation::stepping() { return !runner_.done(lastStep_); }

int FluidSimulation::stepsInFlight() {
  runner_.poll();
  std::erase_if(stepsInFlight_, [&](uint64_t id) { return runner_.done(id); });
  return int(stepsInFlight_.size());
}

bool FluidSimulation::rendering() { return !runner_.done(lastRender_); }

void FluidSimulation::render(const Texture& out) {
  if (lightDirty_) {
    // The extinction bounds depend on the simulation state too, which only changes in steps (and
    // steps invalidate the light volume)
    {
      ProfilePhase phase("empty space");
      prepareEmptySpace();
    }
    ProfilePhase phase("light volume");
    lightDirty_ = false;
    auto [x, y, z] = lightSize_;
    const std::array<uint32_t, 3> wg = {(x + 3) / 4, (y + 3) / 4, (z + 3) / 4};
    runner_.dispatch(pipelines_.at("light_density"), group_, wg, {x, y, z, lightFactor_}, densityGroup_,
                     "light_density");
    runner_.dispatch(pipelines_.at("light_volume"), group_, wg, {x, y, z, lightFactor_}, lightGroup_, "light_volume");
  }
  // Created per render: cheap, and never refers to a texture the caller has since replaced
  {
    renderGroup_ = createGroup(ctx_, layouts_.render,
                               {{0, out.view}, {1, lightTexture_.view}, {2, nullptr, layouts_.sampler}});
  }
  ProfilePhase phase("raymarch");
  runner_.dispatch(pipelines_.at("render"), group_, {(out.extent.width + 7) / 8, (out.extent.height + 7) / 8, 1}, {},
                   renderGroup_, "render");
  lastRender_ = runner_.submit();
}
