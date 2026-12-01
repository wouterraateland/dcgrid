#include "simulation.h"

#include <algorithm>
#include <cmath>

RenderLayouts renderLayouts;

namespace {
VkDescriptorSetLayout createSetLayout(const std::vector<VkDescriptorSetLayoutBinding>& bindings) {
  VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  info.bindingCount = uint32_t(bindings.size());
  info.pBindings = bindings.data();
  VkDescriptorSetLayout layout;
  VK_CHECK(vkCreateDescriptorSetLayout(gpu.device, &info, nullptr, &layout));
  return layout;
}

VkDescriptorSetLayoutBinding computeBinding(uint32_t binding, VkDescriptorType type) {
  return {binding, type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
}

VkPipelineLayout createPipelineLayout(const std::vector<VkDescriptorSetLayout>& sets) {
  VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
  VkPipelineLayoutCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  info.setLayoutCount = uint32_t(sets.size());
  info.pSetLayouts = sets.data();
  info.pushConstantRangeCount = 1;
  info.pPushConstantRanges = &range;
  VkPipelineLayout layout;
  VK_CHECK(vkCreatePipelineLayout(gpu.device, &info, nullptr, &layout));
  return layout;
}
}  // namespace

void RenderLayouts::create() {
  empty = createSetLayout({});
  render = createSetLayout({
      computeBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
      computeBinding(1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
      computeBinding(2, VK_DESCRIPTOR_TYPE_SAMPLER),
  });
  light = createSetLayout({
      computeBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
      computeBinding(5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
      computeBinding(6, VK_DESCRIPTOR_TYPE_SAMPLER),
  });
  lightDensity = createSetLayout({computeBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)});
  VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  info.magFilter = info.minFilter = VK_FILTER_LINEAR;
  info.addressModeU = info.addressModeV = info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  VK_CHECK(vkCreateSampler(gpu.device, &info, nullptr, &sampler));
}

void RenderLayouts::destroy() {
  vkDestroySampler(gpu.device, sampler, nullptr);
  for (auto l : {empty, render, light, lightDensity}) vkDestroyDescriptorSetLayout(gpu.device, l, nullptr);
}

FluidSimulation::FluidSimulation(const SimParams& params, std::vector<VkDescriptorType> bindings)
    : params_(params), paramsBuffer_(PARAMS_SIZE, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT) {
  std::vector<VkDescriptorSetLayoutBinding> layoutBindings;
  for (uint32_t i = 0; i < bindings.size(); i++) layoutBindings.push_back(computeBinding(i, bindings[i]));
  setLayout_ = createSetLayout(layoutBindings);
  computeLayout_ = createPipelineLayout({setLayout_, renderLayouts.empty});
  renderLayout_ = createPipelineLayout({setLayout_, renderLayouts.empty, renderLayouts.render});
  lightLayout_ = createPipelineLayout({setLayout_, renderLayouts.empty, renderLayouts.light});
  lightDensityLayout_ = createPipelineLayout({setLayout_, renderLayouts.empty, renderLayouts.lightDensity});

  std::vector<VkDescriptorPoolSize> sizes = {
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, uint32_t(bindings.size())},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 3},
      {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2},
      {VK_DESCRIPTOR_TYPE_SAMPLER, 2},
  };
  VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  poolInfo.maxSets = 4;
  poolInfo.poolSizeCount = uint32_t(sizes.size());
  poolInfo.pPoolSizes = sizes.data();
  VK_CHECK(vkCreateDescriptorPool(gpu.device, &poolInfo, nullptr, &pool_));
  VkDescriptorSetLayout layouts[] = {setLayout_, renderLayouts.light, renderLayouts.render, renderLayouts.lightDensity};
  VkDescriptorSet sets[4];
  VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  alloc.descriptorPool = pool_;
  alloc.descriptorSetCount = 4;
  alloc.pSetLayouts = layouts;
  VK_CHECK(vkAllocateDescriptorSets(gpu.device, &alloc, sets));
  set_ = sets[0];
  lightWriteSet_ = sets[1];
  renderSet_ = sets[2];
  densityWriteSet_ = sets[3];

  // Light volume of at most 128 voxels along each axis
  const int grid[3] = {params.gx, params.gy, params.gz};
  lightFactor_ = std::max(1u, uint32_t(std::ceil(*std::max_element(grid, grid + 3) / 128.0)));
  for (int i = 0; i < 3; i++) lightSize_[i] = std::max(1u, uint32_t(std::ceil(grid[i] / double(lightFactor_))));
  lightTexture_ = Image(VK_IMAGE_TYPE_3D, VK_FORMAT_R16G16B16A16_SFLOAT, {lightSize_[0], lightSize_[1], lightSize_[2]},
                        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
  densityTexture_ = Image(VK_IMAGE_TYPE_3D, VK_FORMAT_R16G16B16A16_SFLOAT, {lightSize_[0], lightSize_[1], lightSize_[2]},
                          VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
  const VkDescriptorImageInfo images[] = {
      {VK_NULL_HANDLE, lightTexture_.view, VK_IMAGE_LAYOUT_GENERAL},
      {VK_NULL_HANDLE, densityTexture_.view, VK_IMAGE_LAYOUT_GENERAL},
      {renderLayouts.sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED},
      {VK_NULL_HANDLE, densityTexture_.view, VK_IMAGE_LAYOUT_GENERAL},
  };
  const struct {
    VkDescriptorSet set;
    uint32_t binding;
    VkDescriptorType type;
  } targets[] = {
      {lightWriteSet_, 3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
      {lightWriteSet_, 5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE},
      {lightWriteSet_, 6, VK_DESCRIPTOR_TYPE_SAMPLER},
      {densityWriteSet_, 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
  };
  VkWriteDescriptorSet writes[4];
  for (int i = 0; i < 4; i++) {
    writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    writes[i].dstSet = targets[i].set;
    writes[i].dstBinding = targets[i].binding;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = targets[i].type;
    writes[i].pImageInfo = &images[i];
  }
  vkUpdateDescriptorSets(gpu.device, 4, writes, 0, nullptr);
}

FluidSimulation::~FluidSimulation() {
  runner_.waitIdle();
  for (auto& [name, p] : pipelines_) vkDestroyPipeline(gpu.device, p, nullptr);
  for (auto m : modules_) vkDestroyShaderModule(gpu.device, m, nullptr);
  for (auto l : {computeLayout_, renderLayout_, lightLayout_, lightDensityLayout_}) vkDestroyPipelineLayout(gpu.device, l, nullptr);
  vkDestroyDescriptorPool(gpu.device, pool_, nullptr);
  vkDestroyDescriptorSetLayout(gpu.device, setLayout_, nullptr);
}

void FluidSimulation::buildPipelines(const std::string& source, const std::vector<std::string>& entryPoints,
                                     const std::string& label) {
  VkShaderModule module = compileWgsl(argsAsPushConstants(source), label);
  modules_.push_back(module);
  auto pipelines = createComputePipelines(module, entryPoints, [&](const std::string& entry) {
    if (entry == "render") return renderLayout_;
    if (entry == "light_volume") return lightLayout_;
    if (entry == "light_density") return lightDensityLayout_;
    return computeLayout_;
  });
  pipelines_.insert(pipelines.begin(), pipelines.end());
}

void FluidSimulation::bindBuffers(const std::vector<const Buffer*>& buffers) {
  std::vector<VkDescriptorBufferInfo> infos;
  for (const Buffer* b : buffers) infos.push_back({b->buffer, 0, VK_WHOLE_SIZE});
  std::vector<VkWriteDescriptorSet> writes;
  for (uint32_t i = 0; i < buffers.size(); i++) {
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = set_;
    w.dstBinding = i;
    w.descriptorCount = 1;
    w.descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &infos[i];
    writes.push_back(w);
  }
  vkUpdateDescriptorSets(gpu.device, uint32_t(writes.size()), writes.data(), 0, nullptr);
}

void FluidSimulation::run(const std::string& name, std::array<uint32_t, 3> workgroups, std::array<uint32_t, 4> args) {
  auto it = pipelines_.find(name);
  if (it == pipelines_.end()) throw std::runtime_error("Unknown kernel " + name);
  if (!profiler.enabled) return runner_.dispatch(it->second, computeLayout_, set_, workgroups, args);
  // Multigrid and per-level kernels are labelled with their level (args.a)
  static const std::vector<std::string> perLevel = {"jacobi", "prolongate", "accumulate", "restrict_divergence",
                                                    "set_fluidity", "propagate_values", "surface_mip"};
  std::string label = name;
  if (std::find(perLevel.begin(), perLevel.end(), name) != perLevel.end()) label += " L" + std::to_string(args[0]);
  runner_.dispatch(it->second, computeLayout_, set_, workgroups, args, VK_NULL_HANDLE, label.c_str());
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

void FluidSimulation::render(const Image& out) {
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
    runner_.dispatch(pipelines_.at("light_density"), lightDensityLayout_, set_, {(x + 3) / 4, (y + 3) / 4, (z + 3) / 4},
                     {x, y, z, lightFactor_}, densityWriteSet_, "light_density");
    runner_.dispatch(pipelines_.at("light_volume"), lightLayout_, set_, {(x + 3) / 4, (y + 3) / 4, (z + 3) / 4},
                     {x, y, z, lightFactor_}, lightWriteSet_, "light_volume");
  }
  // The output image only changes after the caller waited for the GPU, so the set is not in use
  if (renderSetView_ != out.view) {
    renderSetView_ = out.view;
    VkDescriptorImageInfo images[3] = {
        {VK_NULL_HANDLE, out.view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, lightTexture_.view, VK_IMAGE_LAYOUT_GENERAL},
        {renderLayouts.sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED},
    };
    VkDescriptorType types[3] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                 VK_DESCRIPTOR_TYPE_SAMPLER};
    VkWriteDescriptorSet writes[3];
    for (uint32_t i = 0; i < 3; i++) {
      writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      writes[i].dstSet = renderSet_;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = types[i];
      writes[i].pImageInfo = &images[i];
    }
    vkUpdateDescriptorSets(gpu.device, 3, writes, 0, nullptr);
  }
  ProfilePhase phase("raymarch");
  runner_.dispatch(pipelines_.at("render"), renderLayout_, set_, {(out.extent.width + 7) / 8, (out.extent.height + 7) / 8, 1},
                   {}, renderSet_, "render");
  lastRender_ = runner_.submit();
}
