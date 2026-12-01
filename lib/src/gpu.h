// WebGPU helpers over webgpu.h, mirroring web/src/gpu.ts: buffers, WGSL pipelines and a Runner that
// records compute dispatches like CUDA kernel launches. The library does not create the device: the
// host passes one in a GpuContext, with a function that processes WebGPU callbacks.
#pragma once

#include <webgpu/webgpu.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "layout.h"

inline WGPUStringView sv(const char* s) { return {s, WGPU_STRLEN}; }
inline WGPUStringView sv(const std::string& s) { return {s.data(), s.size()}; }
inline std::string str(WGPUStringView s) {
  if (!s.data) return {};
  return s.length == WGPU_STRLEN ? std::string(s.data) : std::string(s.data, s.length);
}

/** The device the library records into, provided by the host. */
struct GpuContext {
  WGPUInstance instance = nullptr;
  WGPUDevice device = nullptr;
  WGPUQueue queue = nullptr;
  /**
   * Processes pending WebGPU callbacks (buffer maps, finished submissions, pipelines) without
   * blocking. The library only calls this with wait = false; with wait = true (native tools only)
   * it may block until the GPU has made progress.
   */
  std::function<void(bool wait)> poll;
  /** The device was created with the timestamp-query feature (for profiling). */
  bool timestamps = false;
  /** The device's limits (zero: unknown, not checked). */
  WGPULimits limits = WGPU_LIMITS_INIT;
};

/** Polls (blocking) until `done` returns true. Native tools only: a browser cannot block. */
template <typename Done>
void waitUntil(const GpuContext& ctx, Done done) {
  while (!done()) ctx.poll(true);
}

/** Owning WebGPU handle (released on destruction). */
template <typename T, void (*Release)(T)>
class GpuHandle {
 public:
  GpuHandle() = default;
  explicit GpuHandle(T h) : h_(h) {}
  GpuHandle(const GpuHandle&) = delete;
  GpuHandle& operator=(const GpuHandle&) = delete;
  GpuHandle(GpuHandle&& o) noexcept : h_(o.h_) { o.h_ = nullptr; }
  GpuHandle& operator=(GpuHandle&& o) noexcept {
    if (this != &o) {
      reset();
      h_ = o.h_;
      o.h_ = nullptr;
    }
    return *this;
  }
  ~GpuHandle() { reset(); }
  void reset() {
    if (h_) Release(h_);
    h_ = nullptr;
  }
  T get() const { return h_; }
  operator T() const { return h_; }
  explicit operator bool() const { return h_ != nullptr; }

 private:
  T h_ = nullptr;
};

using BindGroup = GpuHandle<WGPUBindGroup, wgpuBindGroupRelease>;
using BindGroupLayout = GpuHandle<WGPUBindGroupLayout, wgpuBindGroupLayoutRelease>;
using ComputePipeline = GpuHandle<WGPUComputePipeline, wgpuComputePipelineRelease>;
using PipelineLayout = GpuHandle<WGPUPipelineLayout, wgpuPipelineLayoutRelease>;
using Sampler = GpuHandle<WGPUSampler, wgpuSamplerRelease>;
using ShaderModule = GpuHandle<WGPUShaderModule, wgpuShaderModuleRelease>;
using TextureView = GpuHandle<WGPUTextureView, wgpuTextureViewRelease>;

/** GPU buffer, destroyed with its owner. */
struct Buffer {
  WGPUBuffer buffer = nullptr;
  uint64_t size = 0;

  Buffer() = default;
  Buffer(const GpuContext& ctx, uint64_t size, WGPUBufferUsage usage, const char* label = nullptr);
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& o) noexcept { *this = std::move(o); }
  Buffer& operator=(Buffer&& o) noexcept;
  ~Buffer();
};

/** Storage buffer that can be copied to and from (STORAGE | COPY_SRC | COPY_DST). */
Buffer storageBuffer(const GpuContext& ctx, uint64_t size, const char* label = nullptr);

/** 2D or 3D texture with a default view. */
struct Texture {
  WGPUTexture texture = nullptr;
  WGPUTextureView view = nullptr;
  WGPUExtent3D extent{};
  WGPUTextureFormat format = WGPUTextureFormat_Undefined;

  Texture() = default;
  Texture(const GpuContext& ctx, WGPUTextureDimension dimension, WGPUTextureFormat format, WGPUExtent3D extent,
          WGPUTextureUsage usage);
  Texture(const Texture&) = delete;
  Texture& operator=(const Texture&) = delete;
  Texture(Texture&& o) noexcept { *this = std::move(o); }
  Texture& operator=(Texture&& o) noexcept;
  ~Texture();
};

constexpr uint32_t MAX_WORKGROUPS = 65535;

/** Splits a 1D workgroup count over x and y so it stays below the per-dimension limit. */
inline std::array<uint32_t, 3> wg1d(uint32_t n) {
  if (n <= MAX_WORKGROUPS) return {n < 1 ? 1u : n, 1, 1};
  return {MAX_WORKGROUPS, (n + MAX_WORKGROUPS - 1) / MAX_WORKGROUPS, 1};
}

/**
 * Profiling for dcgrid --profile: GPU time of every dispatch from timestamp queries, tagged with the
 * current phase and the dispatch's label, and accumulated CPU timers. Off by default.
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
 * Records compute dispatches, copies and buffer writes into a command encoder and submits it. Each
 * dispatch gets its own small uniform (a dynamic offset into one buffer), like CUDA kernel launches
 * with by-value arguments. Buffer writes happen at their place in the command stream. Submissions
 * complete asynchronously; poll() runs their completion callbacks. Never blocks: destroying a
 * runner with work in flight is safe (pending callbacks only touch state they keep alive).
 */
class Runner {
 public:
  explicit Runner(const GpuContext& ctx);
  Runner(const Runner&) = delete;
  ~Runner();

  /** Layout of @group(1): the dispatch arguments. */
  WGPUBindGroupLayout argsLayout() const { return argsLayout_; }

  /** groups: bind groups from @group(2) on (null entries are skipped). */
  void dispatch(WGPUComputePipeline pipeline, WGPUBindGroup group0, std::array<uint32_t, 3> workgroups,
                std::array<uint32_t, 4> args = {}, std::initializer_list<WGPUBindGroup> groups = {},
                const char* label = "dispatch");
  void copy(const Buffer& src, uint64_t srcOffset, const Buffer& dst, uint64_t dstOffset, uint64_t size);
  /** Copies a whole texture into a buffer, rows `bytesPerRow` apart (a multiple of 256). */
  void copyTexture(const Texture& src, const Buffer& dst, uint32_t bytesPerRow);
  /** Fills with a 32-bit value (zero by default). */
  void fill(const Buffer& buffer, uint64_t offset = 0, uint64_t size = WGPU_WHOLE_SIZE, uint32_t value = 0);
  /** Writes data at this point in the command stream. */
  void write(const Buffer& buffer, uint64_t offset, const void* data, uint64_t size);
  /** True if commands were recorded since the last submit. */
  bool recording() const { return encoder_ != nullptr; }

  /** Submits recorded commands; returns an id for done(), or 0 if nothing was recorded. */
  uint64_t submit(std::function<void()> onComplete = {});
  /** Runs completion callbacks of finished submissions. */
  void poll();
  bool done(uint64_t id);
  bool idle() const { return inFlight_.empty(); }
  /** Blocks until all submissions finished (native tools only). */
  void waitIdle();

 private:
  struct Submission;
  WGPUCommandEncoder encoder();
  WGPUComputePassEncoder pass();
  void endPass();

  const GpuContext& ctx_;
  WGPUCommandEncoder encoder_ = nullptr;
  WGPUComputePassEncoder pass_ = nullptr;
  Buffer argsBuffer_;
  /** Staging for copies within one buffer. */
  Buffer scratch_;
  BindGroupLayout argsLayout_;
  BindGroup argsGroup_;
  std::vector<uint32_t> argsData_;
  uint32_t slot_ = 0;

  // Profiling: a timestamp pair per dispatch
  WGPUQuerySet queries_ = nullptr;
  std::vector<Profiler::GpuSample> labels_;

  std::vector<std::shared_ptr<Submission>> inFlight_;
  uint64_t nextId_ = 1;
  uint64_t completed_ = 0;
};

/**
 * Pipelines being created asynchronously for the `@compute` entry points of a WGSL module that
 * `include` accepts. Each gets the layout `layoutFor` returns. Callbacks keep this alive.
 */
struct PipelineBuild {
  std::unordered_map<std::string, ComputePipeline> pipelines;
  int pending = 0;
  /** The first pipeline error, or empty. */
  std::string error;
  /** Shader compiler errors with line numbers, or empty. */
  std::string compilerErrors;
  bool done() const { return pending == 0; }
  bool failed() const { return !error.empty() || !compilerErrors.empty(); }
  std::string message() const { return compilerErrors.empty() ? error : compilerErrors; }
};

std::shared_ptr<PipelineBuild> createComputePipelines(
    const GpuContext& ctx, const std::string& source, const std::string& label,
    const std::function<WGPUPipelineLayout(const std::string&)>& layoutFor,
    const std::function<bool(const std::string&)>& include = {});

/** Blocks (polling) until the buffer is mapped for reading; returns the mapped bytes. Native tools only. */
const void* mapRead(const GpuContext& ctx, WGPUBuffer buffer, uint64_t offset, uint64_t size);

/**
 * Checks a host struct layout against the device's shader compiler: a generated shader copies every
 * component of a uniform of `struct <name>` to a storage buffer, and the host checks it reads back
 * what it packed at the offsets it computed. Throws on a mismatch. Blocks (native tools only).
 */
void checkStructLayout(const GpuContext& ctx, const StructLayout& layout, const std::string& source,
                       const std::string& name);

/** Copies an rgba8 texture to the host (tightly packed rows). Blocks (native tools only). */
std::vector<uint8_t> readTexture(const GpuContext& ctx, const Texture& texture);
