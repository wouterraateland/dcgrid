#include "gpu.h"

#include <algorithm>
#include <cstring>

#include "layout.h"

Profiler profiler;

namespace {
constexpr uint32_t ARGS_STRIDE = 256;
constexpr uint32_t ARGS_SLOTS = 4096;
/** WebGPU limits a query set to 4096 queries: 2048 timed dispatches per submit. */
constexpr uint32_t MAX_QUERIES = 4096;
}  // namespace

// ------------------------------------------------------------------ resources

Buffer::Buffer(const GpuContext& ctx, uint64_t size, WGPUBufferUsage usage, const char* label) : size(size) {
  WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
  desc.label = label ? sv(label) : WGPUStringView{nullptr, WGPU_STRLEN};
  desc.size = (size + 3) / 4 * 4;
  desc.usage = usage;
  buffer = wgpuDeviceCreateBuffer(ctx.device, &desc);
  if (!buffer) throw std::runtime_error("Could not create a buffer of " + std::to_string(size) + " bytes");
}

Buffer& Buffer::operator=(Buffer&& o) noexcept {
  if (this != &o) {
    this->~Buffer();
    buffer = o.buffer;
    size = o.size;
    o.buffer = nullptr;
    o.size = 0;
  }
  return *this;
}

Buffer::~Buffer() {
  if (buffer) {
    wgpuBufferDestroy(buffer);
    wgpuBufferRelease(buffer);
  }
  buffer = nullptr;
}

Buffer storageBuffer(const GpuContext& ctx, uint64_t size, const char* label) {
  return Buffer(ctx, size, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst, label);
}

Texture::Texture(const GpuContext& ctx, WGPUTextureDimension dimension, WGPUTextureFormat format, WGPUExtent3D extent,
                 WGPUTextureUsage usage)
    : extent(extent), format(format) {
  WGPUTextureDescriptor desc = WGPU_TEXTURE_DESCRIPTOR_INIT;
  desc.dimension = dimension;
  desc.format = format;
  desc.size = extent;
  desc.usage = usage;
  texture = wgpuDeviceCreateTexture(ctx.device, &desc);
  if (!texture) throw std::runtime_error("Could not create a texture");
  view = wgpuTextureCreateView(texture, nullptr);
}

Texture& Texture::operator=(Texture&& o) noexcept {
  if (this != &o) {
    this->~Texture();
    texture = o.texture;
    view = o.view;
    extent = o.extent;
    format = o.format;
    o.texture = nullptr;
    o.view = nullptr;
  }
  return *this;
}

Texture::~Texture() {
  if (view) wgpuTextureViewRelease(view);
  if (texture) {
    wgpuTextureDestroy(texture);
    wgpuTextureRelease(texture);
  }
  view = nullptr;
  texture = nullptr;
}

// ------------------------------------------------------------------ runner

struct Runner::Submission {
  uint64_t id = 0;
  bool gpuDone = false;
  std::function<void()> onComplete;
  // Profiling: resolved timestamps (kept until the GPU is done) and the labels of their dispatches
  std::unique_ptr<Buffer> resolved, timestamps;
  std::vector<Profiler::GpuSample> labels;
};

Runner::Runner(const GpuContext& ctx)
    : ctx_(ctx),
      argsBuffer_(ctx, uint64_t(ARGS_SLOTS) * ARGS_STRIDE, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, "args"),
      argsData_(ARGS_SLOTS * ARGS_STRIDE / 4, 0) {
  WGPUBindGroupLayoutEntry entry = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
  entry.binding = 0;
  entry.visibility = WGPUShaderStage_Compute;
  entry.buffer.type = WGPUBufferBindingType_Uniform;
  entry.buffer.hasDynamicOffset = true;
  entry.buffer.minBindingSize = 16;
  WGPUBindGroupLayoutDescriptor layout = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
  layout.entryCount = 1;
  layout.entries = &entry;
  argsLayout_ = BindGroupLayout(wgpuDeviceCreateBindGroupLayout(ctx.device, &layout));

  WGPUBindGroupEntry bind = WGPU_BIND_GROUP_ENTRY_INIT;
  bind.binding = 0;
  bind.buffer = argsBuffer_.buffer;
  bind.size = 16;
  WGPUBindGroupDescriptor group = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  group.layout = argsLayout_;
  group.entryCount = 1;
  group.entries = &bind;
  argsGroup_ = BindGroup(wgpuDeviceCreateBindGroup(ctx.device, &group));
}

Runner::~Runner() {
  waitIdle();
  if (pass_) wgpuComputePassEncoderRelease(pass_);
  if (encoder_) wgpuCommandEncoderRelease(encoder_);
  // Release only: destroying first makes wgpu-native 29 release the query set twice
  if (queries_) wgpuQuerySetRelease(queries_);
}

WGPUCommandEncoder Runner::encoder() {
  if (!encoder_) encoder_ = wgpuDeviceCreateCommandEncoder(ctx_.device, nullptr);
  return encoder_;
}

WGPUComputePassEncoder Runner::pass() {
  if (!pass_) pass_ = wgpuCommandEncoderBeginComputePass(encoder(), nullptr);
  return pass_;
}

void Runner::endPass() {
  if (!pass_) return;
  wgpuComputePassEncoderEnd(pass_);
  wgpuComputePassEncoderRelease(pass_);
  pass_ = nullptr;
}

void Runner::dispatch(WGPUComputePipeline pipeline, WGPUBindGroup group0, std::array<uint32_t, 3> workgroups,
                      std::array<uint32_t, 4> args, WGPUBindGroup group2, const char* label) {
  if (slot_ >= ARGS_SLOTS) throw std::runtime_error("Too many dispatches in one submit");
  std::copy(args.begin(), args.end(), argsData_.begin() + slot_ * (ARGS_STRIDE / 4));

  WGPUComputePassEncoder p;
  const bool timed = profiler.enabled && ctx_.timestamps && 2 * labels_.size() + 2 <= MAX_QUERIES;
  if (timed) {
    // One pass per dispatch, with timestamps at its start and end
    if (!queries_) {
      WGPUQuerySetDescriptor desc = WGPU_QUERY_SET_DESCRIPTOR_INIT;
      desc.type = WGPUQueryType_Timestamp;
      desc.count = MAX_QUERIES;
      queries_ = wgpuDeviceCreateQuerySet(ctx_.device, &desc);
    }
    endPass();
    const uint32_t q = uint32_t(2 * labels_.size());
    WGPUPassTimestampWrites writes = WGPU_PASS_TIMESTAMP_WRITES_INIT;
    writes.querySet = queries_;
    writes.beginningOfPassWriteIndex = q;
    writes.endOfPassWriteIndex = q + 1;
    WGPUComputePassDescriptor desc = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
    desc.timestampWrites = &writes;
    pass_ = wgpuCommandEncoderBeginComputePass(encoder(), &desc);
    labels_.push_back({profiler.phase, label, 0});
    p = pass_;
  } else {
    p = pass();
  }
  const uint32_t offset = slot_ * ARGS_STRIDE;
  wgpuComputePassEncoderSetPipeline(p, pipeline);
  wgpuComputePassEncoderSetBindGroup(p, 0, group0, 0, nullptr);
  wgpuComputePassEncoderSetBindGroup(p, 1, argsGroup_, 1, &offset);
  if (group2) wgpuComputePassEncoderSetBindGroup(p, 2, group2, 0, nullptr);
  wgpuComputePassEncoderDispatchWorkgroups(p, workgroups[0], workgroups[1], workgroups[2]);
  slot_++;
  if (timed) endPass();
}

void Runner::copy(const Buffer& src, uint64_t srcOffset, const Buffer& dst, uint64_t dstOffset, uint64_t size) {
  endPass();
  if (src.buffer != dst.buffer) {
    wgpuCommandEncoderCopyBufferToBuffer(encoder(), src.buffer, srcOffset, dst.buffer, dstOffset, size);
    return;
  }
  // WebGPU cannot copy within one buffer, so stage through a scratch buffer
  if (scratch_.size < size) scratch_ = Buffer(ctx_, size, WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst, "scratch");
  wgpuCommandEncoderCopyBufferToBuffer(encoder(), src.buffer, srcOffset, scratch_.buffer, 0, size);
  wgpuCommandEncoderCopyBufferToBuffer(encoder(), scratch_.buffer, 0, dst.buffer, dstOffset, size);
}

void Runner::fill(const Buffer& buffer, uint64_t offset, uint64_t size, uint32_t value) {
  if (size == WGPU_WHOLE_SIZE) size = buffer.size - offset;
  if (value == 0) {
    endPass();
    wgpuCommandEncoderClearBuffer(encoder(), buffer.buffer, offset, size);
    return;
  }
  std::vector<uint32_t> words(size / 4, value);
  write(buffer, offset, words.data(), size);
}

void Runner::write(const Buffer& buffer, uint64_t offset, const void* data, uint64_t size) {
  if (size == 0) return;
  endPass();
  WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
  desc.size = (size + 3) / 4 * 4;
  desc.usage = WGPUBufferUsage_CopySrc;
  desc.mappedAtCreation = true;
  WGPUBuffer staging = wgpuDeviceCreateBuffer(ctx_.device, &desc);
  std::memcpy(wgpuBufferGetMappedRange(staging, 0, desc.size), data, size);
  wgpuBufferUnmap(staging);
  wgpuCommandEncoderCopyBufferToBuffer(encoder(), staging, 0, buffer.buffer, offset, desc.size);
  wgpuBufferRelease(staging);  // the encoder keeps it alive
}

uint64_t Runner::submit(std::function<void()> onComplete) {
  endPass();
  if (!encoder_) {
    if (onComplete) onComplete();
    return 0;
  }
  auto s = std::make_unique<Submission>();
  s->id = nextId_++;
  s->onComplete = std::move(onComplete);
  if (!labels_.empty()) {
    const uint64_t bytes = 16 * labels_.size();
    s->resolved = std::make_unique<Buffer>(ctx_, bytes, WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc);
    s->timestamps = std::make_unique<Buffer>(ctx_, bytes, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
    wgpuCommandEncoderResolveQuerySet(encoder_, queries_, 0, uint32_t(2 * labels_.size()), s->resolved->buffer, 0);
    wgpuCommandEncoderCopyBufferToBuffer(encoder_, s->resolved->buffer, 0, s->timestamps->buffer, 0, bytes);
    s->labels = std::move(labels_);
    labels_.clear();
  }
  if (slot_ > 0) wgpuQueueWriteBuffer(ctx_.queue, argsBuffer_.buffer, 0, argsData_.data(), uint64_t(slot_) * ARGS_STRIDE);
  WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder_, nullptr);
  wgpuCommandEncoderRelease(encoder_);
  encoder_ = nullptr;
  slot_ = 0;
  wgpuQueueSubmit(ctx_.queue, 1, &commands);
  wgpuCommandBufferRelease(commands);

  WGPUQueueWorkDoneCallbackInfo done = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
  done.mode = WGPUCallbackMode_AllowProcessEvents;
  done.callback = [](WGPUQueueWorkDoneStatus, WGPUStringView, void* submission, void*) {
    static_cast<Submission*>(submission)->gpuDone = true;
  };
  done.userdata1 = s.get();
  wgpuQueueOnSubmittedWorkDone(ctx_.queue, done);
  const uint64_t id = s->id;
  inFlight_.push_back(std::move(s));
  return id;
}

void Runner::poll() {
  ctx_.poll(false);
  // Submissions finish in order; run their callbacks in order
  while (!inFlight_.empty() && inFlight_.front()->gpuDone) {
    std::unique_ptr<Submission> s = std::move(inFlight_.front());
    inFlight_.erase(inFlight_.begin());
    if (s->timestamps) {
      const auto* ticks = static_cast<const uint64_t*>(mapRead(ctx_, s->timestamps->buffer, 0, s->timestamps->size));
      for (size_t i = 0; i < s->labels.size(); i++) {
        s->labels[i].ms = ticks[2 * i + 1] > ticks[2 * i] ? double(ticks[2 * i + 1] - ticks[2 * i]) * 1e-6 : 0;
        profiler.gpu.push_back(std::move(s->labels[i]));
      }
      wgpuBufferUnmap(s->timestamps->buffer);
    }
    completed_ = s->id;
    if (s->onComplete) s->onComplete();
  }
}

bool Runner::done(uint64_t id) {
  poll();
  return id == 0 || completed_ >= id;
}

void Runner::waitIdle() {
  while (!inFlight_.empty()) {
    ctx_.poll(true);
    poll();
  }
}

// ------------------------------------------------------------------ pipelines and readback

std::unordered_map<std::string, ComputePipeline> createComputePipelines(
    const GpuContext& ctx, const std::string& source, const std::string& label,
    const std::function<WGPUPipelineLayout(const std::string&)>& layoutFor) {
  wgpuDevicePushErrorScope(ctx.device, WGPUErrorFilter_Validation);
  WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
  wgsl.code = sv(source);
  WGPUShaderModuleDescriptor desc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  desc.nextInChain = &wgsl.chain;
  desc.label = sv(label);
  ShaderModule module(wgpuDeviceCreateShaderModule(ctx.device, &desc));

  std::unordered_map<std::string, ComputePipeline> pipelines;
  for (const std::string& entry : entryPoints(source)) {
    WGPUComputePipelineDescriptor pipeline = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    const std::string name = label + ":" + entry;
    pipeline.label = sv(name);
    pipeline.layout = layoutFor(entry);
    pipeline.compute.module = module;
    pipeline.compute.entryPoint = sv(entry);
    pipelines.emplace(entry, ComputePipeline(wgpuDeviceCreateComputePipeline(ctx.device, &pipeline)));
  }

  struct Result {
    bool done = false;
    WGPUErrorType type = WGPUErrorType_NoError;
    std::string message;
  } result;
  WGPUPopErrorScopeCallbackInfo pop = WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
  pop.mode = WGPUCallbackMode_AllowProcessEvents;
  pop.callback = [](WGPUPopErrorScopeStatus, WGPUErrorType type, WGPUStringView message, void* r, void*) {
    auto* res = static_cast<Result*>(r);
    res->done = true;
    res->type = type;
    res->message = str(message);
  };
  pop.userdata1 = &result;
  wgpuDevicePopErrorScope(ctx.device, pop);
  while (!result.done) ctx.poll(true);
  if (result.type != WGPUErrorType_NoError) throw std::runtime_error(label + ": " + result.message);
  return pipelines;
}

const void* mapRead(const GpuContext& ctx, WGPUBuffer buffer, uint64_t offset, uint64_t size) {
  struct State {
    bool done = false;
    WGPUMapAsyncStatus status = WGPUMapAsyncStatus_Error;
    std::string message;
  } state;
  WGPUBufferMapCallbackInfo info = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
  info.mode = WGPUCallbackMode_AllowProcessEvents;
  info.callback = [](WGPUMapAsyncStatus status, WGPUStringView message, void* s, void*) {
    auto* st = static_cast<State*>(s);
    st->done = true;
    st->status = status;
    st->message = str(message);
  };
  info.userdata1 = &state;
  wgpuBufferMapAsync(buffer, WGPUMapMode_Read, offset, size, info);
  while (!state.done) ctx.poll(true);
  if (state.status != WGPUMapAsyncStatus_Success) throw std::runtime_error("Mapping a buffer failed: " + state.message);
  return wgpuBufferGetConstMappedRange(buffer, offset, size);
}

std::vector<uint8_t> readTexture(const GpuContext& ctx, const Texture& texture) {
  const uint32_t w = texture.extent.width, h = texture.extent.height;
  const uint32_t rowBytes = 4 * w, stride = (rowBytes + 255) / 256 * 256;
  Buffer staging(ctx, uint64_t(stride) * h, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
  WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(ctx.device, nullptr);
  WGPUTexelCopyTextureInfo src = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
  src.texture = texture.texture;
  WGPUTexelCopyBufferInfo dst = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
  dst.buffer = staging.buffer;
  dst.layout.bytesPerRow = stride;
  dst.layout.rowsPerImage = h;
  const WGPUExtent3D size = {w, h, 1};
  wgpuCommandEncoderCopyTextureToBuffer(encoder, &src, &dst, &size);
  WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
  wgpuQueueSubmit(ctx.queue, 1, &commands);
  wgpuCommandBufferRelease(commands);
  wgpuCommandEncoderRelease(encoder);
  const auto* px = static_cast<const uint8_t*>(mapRead(ctx, staging.buffer, 0, staging.size));
  std::vector<uint8_t> pixels(size_t(rowBytes) * h);
  for (uint32_t y = 0; y < h; y++) std::memcpy(pixels.data() + size_t(y) * rowBytes, px + size_t(y) * stride, rowBytes);
  wgpuBufferUnmap(staging.buffer);
  return pixels;
}

void checkStructLayout(const GpuContext& ctx, const StructLayout& layout, const std::string& source,
                       const std::string& name) {
  std::string code = structSource(source, name) + "\n@group(0) @binding(0) var<uniform> u: " + name +
                     ";\n@group(0) @binding(1) var<storage, read_write> o: array<u32>;\n"
                     "@compute @workgroup_size(1) fn check_layout() {\n";
  std::vector<uint8_t> packed(layout.size, 0);
  std::vector<std::string> names;
  for (const auto& f : layout.fields)
    for (size_t c = 0; c < f.components.size(); c++) {
      const uint32_t k = uint32_t(names.size());
      code += "  o[" + std::to_string(k) + "] = bitcast<u32>(u." + f.name + f.accessors[c] + ");\n";
      const uint32_t marker = 0x40000000u + k;  // a normal float, so it survives f32 loads unchanged
      std::memcpy(packed.data() + f.offset + f.components[c], &marker, 4);
      names.push_back(f.name + f.accessors[c]);
    }
  code += "}\n";

  Buffer uniform(ctx, layout.size, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
  Buffer out(ctx, 4 * names.size(), WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
  Buffer readback(ctx, 4 * names.size(), WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
  wgpuQueueWriteBuffer(ctx.queue, uniform.buffer, 0, packed.data(), packed.size());
  auto pipelines = createComputePipelines(ctx, code, "check " + name, [](const std::string&) { return nullptr; });
  WGPUComputePipeline pipeline = pipelines.at("check_layout");

  WGPUBindGroupEntry entries[2] = {WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT};
  entries[0].binding = 0;
  entries[0].buffer = uniform.buffer;
  entries[1].binding = 1;
  entries[1].buffer = out.buffer;
  BindGroupLayout groupLayout(wgpuComputePipelineGetBindGroupLayout(pipeline, 0));
  WGPUBindGroupDescriptor group = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  group.layout = groupLayout;
  group.entryCount = 2;
  group.entries = entries;
  BindGroup bindGroup(wgpuDeviceCreateBindGroup(ctx.device, &group));

  WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(ctx.device, nullptr);
  WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(encoder, nullptr);
  wgpuComputePassEncoderSetPipeline(pass, pipeline);
  wgpuComputePassEncoderSetBindGroup(pass, 0, bindGroup, 0, nullptr);
  wgpuComputePassEncoderDispatchWorkgroups(pass, 1, 1, 1);
  wgpuComputePassEncoderEnd(pass);
  wgpuComputePassEncoderRelease(pass);
  wgpuCommandEncoderCopyBufferToBuffer(encoder, out.buffer, 0, readback.buffer, 0, readback.size);
  WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
  wgpuQueueSubmit(ctx.queue, 1, &commands);
  wgpuCommandBufferRelease(commands);
  wgpuCommandEncoderRelease(encoder);

  const auto* values = static_cast<const uint32_t*>(mapRead(ctx, readback.buffer, 0, readback.size));
  std::string mismatches;
  for (uint32_t k = 0; k < names.size(); k++)
    if (values[k] != 0x40000000u + k) mismatches += " " + names[k];
  wgpuBufferUnmap(readback.buffer);
  if (!mismatches.empty())
    throw std::runtime_error("struct " + name + " layout differs from the shader compiler's at:" + mismatches);
}
