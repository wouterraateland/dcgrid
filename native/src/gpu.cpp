#include "gpu.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <unistd.h>
#include <cstring>
#include <future>
#include <iostream>

Gpu gpu;
Profiler profiler;

// ------------------------------------------------------------------ device

void Gpu::createInstance(const std::vector<const char*>& windowExtensions) {
  uint32_t count = 0;
  vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
  std::vector<VkExtensionProperties> available(count);
  vkEnumerateInstanceExtensionProperties(nullptr, &count, available.data());
  auto has = [&](const char* name) {
    return std::any_of(available.begin(), available.end(), [&](auto& e) { return strcmp(e.extensionName, name) == 0; });
  };

  std::vector<const char*> extensions = windowExtensions;
  VkInstanceCreateFlags flags = 0;
  // MoltenVK is a portability driver; the loader only lists it when asked to
  if (has(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
    extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
    flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
  }
  if (has(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME))
    extensions.push_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);

  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "DCGrid";
  app.apiVersion = VK_API_VERSION_1_2;
  VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  info.flags = flags;
  info.pApplicationInfo = &app;
  info.enabledExtensionCount = uint32_t(extensions.size());
  info.ppEnabledExtensionNames = extensions.data();
  VkResult result = vkCreateInstance(&info, nullptr, &instance);
  if (result == VK_ERROR_INCOMPATIBLE_DRIVER)
    throw std::runtime_error("No Vulkan driver found. On macOS, install MoltenVK (brew install molten-vk vulkan-loader).");
  VK_CHECK(result);
}

void Gpu::createDevice(VkSurfaceKHR surface) {
  uint32_t count = 0;
  vkEnumeratePhysicalDevices(instance, &count, nullptr);
  std::vector<VkPhysicalDevice> devices(count);
  vkEnumeratePhysicalDevices(instance, &count, devices.data());

  int bestScore = -1;
  for (VkPhysicalDevice d : devices) {
    uint32_t n = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(d, &n, nullptr);
    std::vector<VkQueueFamilyProperties> families(n);
    vkGetPhysicalDeviceQueueFamilyProperties(d, &n, families.data());
    for (uint32_t f = 0; f < n; f++) {
      VkBool32 present = surface ? VK_FALSE : VK_TRUE;
      if (surface) vkGetPhysicalDeviceSurfaceSupportKHR(d, f, surface, &present);
      const VkQueueFlags need = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
      if (!present || (families[f].queueFlags & need) != need) continue;
      VkPhysicalDeviceProperties p;
      vkGetPhysicalDeviceProperties(d, &p);
      int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2 : 1;
      if (score > bestScore) {
        bestScore = score;
        physical = d;
        queueFamily = f;
      }
      break;
    }
  }
  if (!physical) throw std::runtime_error("No Vulkan device can compute and present to the window.");
  vkGetPhysicalDeviceProperties(physical, &props);
  vkGetPhysicalDeviceMemoryProperties(physical, &memProps);
  std::cout << "GPU: " << props.deviceName << "\n";

  vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr);
  std::vector<VkExtensionProperties> available(count);
  vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, available.data());
  std::vector<const char*> extensions;
  if (surface) extensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
  for (auto& e : available)
    if (strcmp(e.extensionName, "VK_KHR_portability_subset") == 0) extensions.push_back("VK_KHR_portability_subset");

  VkPhysicalDeviceFeatures supported;
  vkGetPhysicalDeviceFeatures(physical, &supported);
  VkPhysicalDeviceFeatures features{};
  features.robustBufferAccess = supported.robustBufferAccess;

  float priority = 1.0f;
  VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  queueInfo.queueFamilyIndex = queueFamily;
  queueInfo.queueCount = 1;
  queueInfo.pQueuePriorities = &priority;
  VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  info.queueCreateInfoCount = 1;
  info.pQueueCreateInfos = &queueInfo;
  info.enabledExtensionCount = uint32_t(extensions.size());
  info.ppEnabledExtensionNames = extensions.data();
  info.pEnabledFeatures = &features;
  VK_CHECK(vkCreateDevice(physical, &info, nullptr, &device));
  vkGetDeviceQueue(device, queueFamily, 0, &queue);

  VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  poolInfo.queueFamilyIndex = queueFamily;
  VK_CHECK(vkCreateCommandPool(device, &poolInfo, nullptr, &pool));
}

void Gpu::destroy() {
  if (device) {
    vkDestroyCommandPool(device, pool, nullptr);
    vkDestroyDevice(device, nullptr);
  }
  if (instance) vkDestroyInstance(instance, nullptr);
  device = VK_NULL_HANDLE;
  instance = VK_NULL_HANDLE;
}

uint32_t Gpu::memoryType(uint32_t bits, VkMemoryPropertyFlags flags) const {
  for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & flags) == flags) return i;
  throw std::runtime_error("No suitable Vulkan memory type");
}

void Gpu::immediate(const std::function<void(VkCommandBuffer)>& record) const {
  VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  alloc.commandPool = pool;
  alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  alloc.commandBufferCount = 1;
  VkCommandBuffer cmd;
  VK_CHECK(vkAllocateCommandBuffers(device, &alloc, &cmd));
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cmd, &begin);
  record(cmd);
  vkEndCommandBuffer(cmd);
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;
  VK_CHECK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
  VK_CHECK(vkQueueWaitIdle(queue));
  vkFreeCommandBuffers(device, pool, 1, &cmd);
}

// ------------------------------------------------------------------ resources

Buffer::Buffer(VkDeviceSize size_, VkBufferUsageFlags usage, bool hostVisible) : size(size_) {
  VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  info.size = std::max<VkDeviceSize>(size, 4);
  info.usage = usage;
  VK_CHECK(vkCreateBuffer(gpu.device, &info, nullptr, &buffer));
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(gpu.device, buffer, &req);
  VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  alloc.allocationSize = req.size;
  alloc.memoryTypeIndex = gpu.memoryType(req.memoryTypeBits, hostVisible
                                                                 ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                                                 : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  VK_CHECK(vkAllocateMemory(gpu.device, &alloc, nullptr, &memory));
  VK_CHECK(vkBindBufferMemory(gpu.device, buffer, memory, 0));
  if (hostVisible) VK_CHECK(vkMapMemory(gpu.device, memory, 0, VK_WHOLE_SIZE, 0, &mapped));
}

Buffer& Buffer::operator=(Buffer&& o) noexcept {
  std::swap(buffer, o.buffer);
  std::swap(memory, o.memory);
  std::swap(size, o.size);
  std::swap(mapped, o.mapped);
  return *this;
}

Buffer::~Buffer() {
  if (buffer) vkDestroyBuffer(gpu.device, buffer, nullptr);
  if (memory) vkFreeMemory(gpu.device, memory, nullptr);
}

Image::Image(VkImageType type, VkFormat format, VkExtent3D extent_, VkImageUsageFlags usage) : extent(extent_) {
  VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  info.imageType = type;
  info.format = format;
  info.extent = extent;
  info.mipLevels = 1;
  info.arrayLayers = 1;
  info.samples = VK_SAMPLE_COUNT_1_BIT;
  info.tiling = VK_IMAGE_TILING_OPTIMAL;
  info.usage = usage;
  info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  VK_CHECK(vkCreateImage(gpu.device, &info, nullptr, &image));
  VkMemoryRequirements req;
  vkGetImageMemoryRequirements(gpu.device, image, &req);
  VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  alloc.allocationSize = req.size;
  alloc.memoryTypeIndex = gpu.memoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  VK_CHECK(vkAllocateMemory(gpu.device, &alloc, nullptr, &memory));
  VK_CHECK(vkBindImageMemory(gpu.device, image, memory, 0));

  VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  viewInfo.image = image;
  viewInfo.viewType = type == VK_IMAGE_TYPE_3D ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D;
  viewInfo.format = format;
  viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  VK_CHECK(vkCreateImageView(gpu.device, &viewInfo, nullptr, &view));

  gpu.immediate([&](VkCommandBuffer cmd) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = viewInfo.subresourceRange;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &b);
  });
}

Image& Image::operator=(Image&& o) noexcept {
  std::swap(image, o.image);
  std::swap(memory, o.memory);
  std::swap(view, o.view);
  std::swap(extent, o.extent);
  return *this;
}

Image::~Image() {
  if (view) vkDestroyImageView(gpu.device, view, nullptr);
  if (image) vkDestroyImage(gpu.device, image, nullptr);
  if (memory) vkFreeMemory(gpu.device, memory, nullptr);
}

// ------------------------------------------------------------------ shaders

extern "C" {
struct WgslResult {
  uint32_t* words;
  size_t len;
  char* error;
};
WgslResult wgsl_to_spirv(const char* src, uint32_t flags);
void wgsl_result_free(WgslResult result);
}

ShaderOptions shaderOptions;

namespace {
/** Runs spirv-opt -O through temporary files (benchmarking only). */
std::vector<uint32_t> optimizeSpirv(const std::vector<uint32_t>& words) {
  char in[] = "/tmp/dcgrid_XXXXXX";
  int fd = mkstemp(in);
  if (fd < 0) throw std::runtime_error("mkstemp failed");
  close(fd);
  const std::string inPath = in, outPath = inPath + ".opt";
  if (FILE* f = fopen(inPath.c_str(), "wb")) {
    fwrite(words.data(), 4, words.size(), f);
    fclose(f);
  }
  const std::string cmd = "spirv-opt -O --target-env=vulkan1.1 '" + inPath + "' -o '" + outPath + "' 2>&1";
  std::string output;
  FILE* p = popen(cmd.c_str(), "r");
  if (!p) throw std::runtime_error("Could not run spirv-opt");
  char buf[256];
  while (fgets(buf, sizeof buf, p)) output += buf;
  int status = pclose(p);
  std::vector<uint32_t> result;
  if (FILE* f = fopen(outPath.c_str(), "rb")) {
    fseek(f, 0, SEEK_END);
    result.resize(size_t(ftell(f)) / 4);
    fseek(f, 0, SEEK_SET);
    result.resize(fread(result.data(), 4, result.size(), f));
    fclose(f);
  }
  remove(inPath.c_str());
  remove(outPath.c_str());
  if (status != 0 || result.empty()) throw std::runtime_error("spirv-opt failed (is spirv-tools installed?): " + output);
  return result;
}
}  // namespace

VkShaderModule compileWgsl(const std::string& source, const std::string& label) {
  auto start = std::chrono::steady_clock::now();
  WgslResult r = wgsl_to_spirv(source.c_str(), shaderOptions.boundsChecks ? 0 : 1);
  if (r.error) {
    std::string msg = label + ": " + r.error;
    wgsl_result_free(r);
    throw std::runtime_error(msg);
  }
  std::vector<uint32_t> words(r.words, r.words + r.len);
  wgsl_result_free(r);
  if (shaderOptions.spirvOpt) words = optimizeSpirv(words);
  shaderOptions.compileSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

  VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  info.codeSize = words.size() * 4;
  info.pCode = words.data();
  VkShaderModule module;
  VK_CHECK(vkCreateShaderModule(gpu.device, &info, nullptr, &module));
  return module;
}

std::string argsAsPushConstants(std::string source) {
  const std::string from = "@group(1) @binding(0) var<uniform> args: Args;";
  size_t pos = source.find(from);
  if (pos == std::string::npos) throw std::runtime_error("WGSL args declaration not found");
  return source.replace(pos, from.size(), "var<immediate> args: Args;");
}

std::unordered_map<std::string, VkPipeline> createComputePipelines(
    VkShaderModule module, const std::vector<std::string>& entryPoints,
    const std::function<VkPipelineLayout(const std::string&)>& layoutFor) {
  std::vector<std::future<VkPipeline>> futures;
  for (const std::string& entry : entryPoints) {
    VkPipelineLayout layout = layoutFor(entry);
    futures.push_back(std::async(std::launch::async, [module, layout, entry]() {
      VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
      info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
      info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
      info.stage.module = module;
      info.stage.pName = entry.c_str();
      info.layout = layout;
      VkPipeline pipeline;
      VkResult result = vkCreateComputePipelines(gpu.device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
      if (result != VK_SUCCESS)
        throw std::runtime_error("Creating compute pipeline " + entry + " failed (" + std::to_string(result) + ")");
      return pipeline;
    }));
  }
  std::unordered_map<std::string, VkPipeline> pipelines;
  for (size_t i = 0; i < entryPoints.size(); i++) pipelines[entryPoints[i]] = futures[i].get();
  return pipelines;
}

// ------------------------------------------------------------------ runner

Runner::~Runner() {
  waitIdle();
  if (current_) vkFreeCommandBuffers(gpu.device, gpu.pool, 1, &current_);
  if (queries_) vkDestroyQueryPool(gpu.device, queries_, nullptr);
}

VkCommandBuffer Runner::cmd() {
  if (!current_) {
    VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    alloc.commandPool = gpu.pool;
    alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(gpu.device, &alloc, &current_));
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(current_, &begin);
    if (profiler.enabled) {
      VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
      info.queryType = VK_QUERY_TYPE_TIMESTAMP;
      info.queryCount = MAX_QUERIES;
      VK_CHECK(vkCreateQueryPool(gpu.device, &info, nullptr, &queries_));
      vkCmdResetQueryPool(current_, queries_, 0, MAX_QUERIES);
      vkCmdWriteTimestamp(current_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries_, 0);
    }
  }
  return current_;
}

void Runner::mark(const char* label) {
  if (!queries_ || labels_.size() + 1 >= MAX_QUERIES) return;
  labels_.push_back({profiler.phase, label, 0});
  vkCmdWriteTimestamp(current_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries_, uint32_t(labels_.size()));
}

void Runner::barrier() {
  // Also orders against earlier submissions on the queue
  VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  vkCmdPipelineBarrier(cmd(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &b, 0,
                       nullptr, 0, nullptr);
}

void Runner::dispatch(VkPipeline pipeline, VkPipelineLayout layout, VkDescriptorSet set0,
                      std::array<uint32_t, 3> wg, std::array<uint32_t, 4> args, VkDescriptorSet set2,
                      const char* label) {
  if (!pipeline) throw std::runtime_error("Dispatch of a missing pipeline");
  barrier();
  VkCommandBuffer c = cmd();
  vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
  vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set0, 0, nullptr);
  if (set2) vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 2, 1, &set2, 0, nullptr);
  vkCmdPushConstants(c, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args), args.data());
  vkCmdDispatch(c, std::max(1u, wg[0]), std::max(1u, wg[1]), std::max(1u, wg[2]));
  mark(label);
}

void Runner::copy(const Buffer& src, VkDeviceSize srcOffset, const Buffer& dst, VkDeviceSize dstOffset,
                  VkDeviceSize size) {
  if (size == 0) return;
  barrier();
  VkBufferCopy region{srcOffset, dstOffset, size};
  vkCmdCopyBuffer(cmd(), src.buffer, dst.buffer, 1, &region);
  mark("copy");
}

void Runner::fill(const Buffer& buffer, VkDeviceSize offset, VkDeviceSize size, uint32_t value) {
  barrier();
  vkCmdFillBuffer(cmd(), buffer.buffer, offset, size, value);
  mark("fill");
}

void Runner::write(const Buffer& buffer, VkDeviceSize offset, const void* data, VkDeviceSize size) {
  if (size == 0) return;
  barrier();
  if (size <= 65536 && size % 4 == 0) {
    vkCmdUpdateBuffer(cmd(), buffer.buffer, offset, size, data);
    mark("write");
    return;
  }
  auto staging = std::make_unique<Buffer>(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
  memcpy(staging->mapped, data, size);
  VkBufferCopy region{0, offset, size};
  vkCmdCopyBuffer(cmd(), staging->buffer, buffer.buffer, 1, &region);
  mark("write");
  staging_.push_back(std::move(staging));
}

uint64_t Runner::submit(std::function<void()> onComplete) {
  if (!current_) {
    if (onComplete) onComplete();
    return 0;
  }
  // Make results visible to the host for readbacks
  VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  vkCmdPipelineBarrier(current_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &b, 0, nullptr,
                       0, nullptr);
  VK_CHECK(vkEndCommandBuffer(current_));

  Submission s{nextId_++, current_, VK_NULL_HANDLE, std::move(staging_), std::move(onComplete), queries_,
               std::move(labels_)};
  current_ = VK_NULL_HANDLE;
  queries_ = VK_NULL_HANDLE;
  staging_.clear();
  labels_.clear();
  VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VK_CHECK(vkCreateFence(gpu.device, &fenceInfo, nullptr, &s.fence));
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &s.cmd;
  VK_CHECK(vkQueueSubmit(gpu.queue, 1, &submit, s.fence));
  inFlight_.push_back(std::move(s));
  return inFlight_.back().id;
}

void Runner::finish(Submission& s) {
  if (s.queries) {
    const uint32_t n = uint32_t(s.labels.size()) + 1;
    std::vector<uint64_t> t(n);
    VK_CHECK(vkGetQueryPoolResults(gpu.device, s.queries, 0, n, 8 * n, t.data(), 8,
                                   VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    const double period = gpu.props.limits.timestampPeriod * 1e-6;  // ns per tick -> ms
    for (uint32_t i = 0; i < s.labels.size(); i++) {
      s.labels[i].ms = double(t[i + 1] - t[i]) * period;
      profiler.gpu.push_back(std::move(s.labels[i]));
    }
    vkDestroyQueryPool(gpu.device, s.queries, nullptr);
  }
  vkDestroyFence(gpu.device, s.fence, nullptr);
  vkFreeCommandBuffers(gpu.device, gpu.pool, 1, &s.cmd);
  s.staging.clear();
  completed_ = std::max(completed_, s.id);
  if (s.onComplete) s.onComplete();
}

void Runner::poll() {
  // Submissions on one queue complete in order
  while (!inFlight_.empty() && vkGetFenceStatus(gpu.device, inFlight_.front().fence) == VK_SUCCESS) {
    Submission s = std::move(inFlight_.front());
    inFlight_.erase(inFlight_.begin());
    finish(s);
  }
}

bool Runner::done(uint64_t id) {
  poll();
  return id <= completed_;
}

void Runner::waitIdle() {
  while (!inFlight_.empty()) {
    Submission s = std::move(inFlight_.front());
    inFlight_.erase(inFlight_.begin());
    VK_CHECK(vkWaitForFences(gpu.device, 1, &s.fence, VK_TRUE, UINT64_MAX));
    finish(s);
  }
}
