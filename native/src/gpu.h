// Vulkan helpers mirroring web/src/gpu.ts: device setup, buffers, images, WGSL pipelines and a
// Runner that records compute dispatches like CUDA kernel launches.
#pragma once

#include <vulkan/vulkan.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#define VK_CHECK(expr)                                                                              \
  do {                                                                                              \
    VkResult vkCheckResult_ = (expr);                                                               \
    if (vkCheckResult_ != VK_SUCCESS)                                                               \
      throw std::runtime_error(std::string(#expr) + " failed (" + std::to_string(vkCheckResult_) + ")"); \
  } while (0)

struct Gpu {
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physical = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  uint32_t queueFamily = 0;
  VkQueue queue = VK_NULL_HANDLE;
  VkCommandPool pool = VK_NULL_HANDLE;
  VkPhysicalDeviceProperties props{};
  VkPhysicalDeviceMemoryProperties memProps{};

  /** Creates the instance with the extensions the window system needs. */
  void createInstance(const std::vector<const char*>& extensions);
  /** Picks a device that can present to the surface (any device if null) and creates the queue. */
  void createDevice(VkSurfaceKHR surface);
  void destroy();

  uint32_t memoryType(uint32_t bits, VkMemoryPropertyFlags flags) const;
  /** Records and runs commands, waiting for them to finish. */
  void immediate(const std::function<void(VkCommandBuffer)>& record) const;
};

extern Gpu gpu;

struct Buffer {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  void* mapped = nullptr;

  Buffer() = default;
  /** Storage buffers are device-local; host-visible buffers stay mapped. */
  Buffer(VkDeviceSize size, VkBufferUsageFlags usage, bool hostVisible = false);
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& o) noexcept { *this = std::move(o); }
  Buffer& operator=(Buffer&& o) noexcept;
  ~Buffer();
};

/** Storage buffer that can be copied to and from, like GPUBufferUsage.STORAGE | COPY_SRC | COPY_DST. */
inline Buffer storageBuffer(VkDeviceSize size) {
  return Buffer(size,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
}

struct Image {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkExtent3D extent{};

  Image() = default;
  /** Creates the image and moves it to VK_IMAGE_LAYOUT_GENERAL, the layout it is always used in. */
  Image(VkImageType type, VkFormat format, VkExtent3D extent, VkImageUsageFlags usage);
  Image(const Image&) = delete;
  Image& operator=(const Image&) = delete;
  Image(Image&& o) noexcept { *this = std::move(o); }
  Image& operator=(Image&& o) noexcept;
  ~Image();
};

/** How WGSL is turned into SPIR-V; the defaults are what the app uses, the rest is for --benchmark. */
struct ShaderOptions {
  /** Clamp buffer and array indices like WebGPU does. */
  bool boundsChecks = true;
  /** Run `spirv-opt -O` (SPIRV-Tools) on the SPIR-V, as a glslang build would. */
  bool spirvOpt = false;
  /** Accumulated time spent in naga (and spirv-opt), in seconds. */
  double compileSeconds = 0;
};
extern ShaderOptions shaderOptions;

/** Compiles WGSL to a shader module (see wgsl/src/lib.rs). */
VkShaderModule compileWgsl(const std::string& source, const std::string& label);

/**
 * WGSL sources address dispatch arguments as `@group(1) @binding(0) var<uniform> args`. Vulkan
 * passes them as push constants instead, so no uniform buffer slot per dispatch is needed.
 */
std::string argsAsPushConstants(std::string source);

constexpr uint32_t MAX_WORKGROUPS = 65535;

/** Splits a 1D workgroup count over x and y so it stays below the per-dimension limit. */
inline std::array<uint32_t, 3> wg1d(uint32_t n) {
  if (n <= MAX_WORKGROUPS) return {std::max(1u, n), 1, 1};
  return {MAX_WORKGROUPS, (n + MAX_WORKGROUPS - 1) / MAX_WORKGROUPS, 1};
}

/**
 * Profiling for dcgrid --benchmark --profile: a GPU timestamp after every recorded command, tagged
 * with the current phase and the command's label, and accumulated CPU timers. Off by default.
 */
struct Profiler {
  struct GpuSample {
    std::string phase, label;
    double ms;
  };
  bool enabled = false;
  /** Algorithm the commands recorded next belong to. */
  std::string phase = "other";
  std::vector<GpuSample> gpu;
  std::unordered_map<std::string, std::vector<double>> cpu;
  void clear() {
    gpu.clear();
    cpu.clear();
  }
};
extern Profiler profiler;

/** Sets profiler.phase for the lifetime of the scope. */
struct ProfilePhase {
  std::string previous;
  explicit ProfilePhase(std::string phase) : previous(std::move(profiler.phase)) { profiler.phase = std::move(phase); }
  ~ProfilePhase() { profiler.phase = std::move(previous); }
};

/** Adds the scope's CPU time to profiler.cpu[name] when profiling. */
struct CpuTimer {
  const char* name;
  std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
  explicit CpuTimer(const char* n) : name(n) {}
  ~CpuTimer() {
    if (profiler.enabled)
      profiler.cpu[name].push_back(
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
  }
};

/**
 * Records compute dispatches, copies and buffer writes into a command buffer and submits it. Every
 * command is separated by a full memory barrier, matching WebGPU's implicit synchronization.
 * Submissions complete asynchronously; poll() runs their completion callbacks.
 */
class Runner {
 public:
  Runner() = default;
  Runner(const Runner&) = delete;
  ~Runner();

  void dispatch(VkPipeline pipeline, VkPipelineLayout layout, VkDescriptorSet set0, std::array<uint32_t, 3> workgroups,
                std::array<uint32_t, 4> args = {}, VkDescriptorSet set2 = VK_NULL_HANDLE, const char* label = "dispatch");
  void copy(const Buffer& src, VkDeviceSize srcOffset, const Buffer& dst, VkDeviceSize dstOffset, VkDeviceSize size);
  void fill(const Buffer& buffer, VkDeviceSize offset = 0, VkDeviceSize size = VK_WHOLE_SIZE, uint32_t value = 0);
  /** Writes data at this point in the command stream (queue.writeBuffer). */
  void write(const Buffer& buffer, VkDeviceSize offset, const void* data, VkDeviceSize size);

  /** Submits recorded commands; returns an id for done(), or 0 if nothing was recorded. */
  uint64_t submit(std::function<void()> onComplete = {});
  /** Runs completion callbacks of finished submissions. */
  void poll();
  bool done(uint64_t id);
  void waitIdle();

 private:
  struct Submission {
    uint64_t id;
    VkCommandBuffer cmd;
    VkFence fence;
    std::vector<std::unique_ptr<Buffer>> staging;
    std::function<void()> onComplete;
    VkQueryPool queries = VK_NULL_HANDLE;
    std::vector<Profiler::GpuSample> labels;
  };
  VkCommandBuffer cmd();
  void barrier();
  /** Timestamp after the command just recorded (profiling only). */
  void mark(const char* label);
  void finish(Submission& s);

  static constexpr uint32_t MAX_QUERIES = 4096;
  VkCommandBuffer current_ = VK_NULL_HANDLE;
  VkQueryPool queries_ = VK_NULL_HANDLE;
  std::vector<Profiler::GpuSample> labels_;
  std::vector<std::unique_ptr<Buffer>> staging_;
  std::vector<Submission> inFlight_;
  uint64_t nextId_ = 1;
  uint64_t completed_ = 0;
};

/** Pipelines for the entry points of one WGSL module, created in parallel. */
std::unordered_map<std::string, VkPipeline> createComputePipelines(
    VkShaderModule module, const std::vector<std::string>& entryPoints,
    const std::function<VkPipelineLayout(const std::string&)>& layoutFor);
