#include "device.h"

#ifdef DCGRID_WEBGPU_WGPU
#include <webgpu/wgpu.h>
#endif

#include <cstdio>
#include <stdexcept>
#include <thread>

#include "params.h"

Device::Device() {
  WGPUInstanceDescriptor desc = WGPU_INSTANCE_DESCRIPTOR_INIT;
  instance = wgpuCreateInstance(&desc);
  if (!instance) throw std::runtime_error("Could not create a WebGPU instance");
#ifdef DCGRID_WEBGPU_WGPU
  wgpuSetLogCallback([](WGPULogLevel, WGPUStringView msg, void*) { std::fprintf(stderr, "wgpu: %s\n", str(msg).c_str()); },
                     nullptr);
  wgpuSetLogLevel(WGPULogLevel_Warn);
#endif
}

Device::~Device() {
  if (queue) wgpuQueueRelease(queue);
  if (device) wgpuDeviceRelease(device);
  if (adapter) wgpuAdapterRelease(adapter);
  if (instance) wgpuInstanceRelease(instance);
}

void Device::create(WGPUSurface surface, bool defaultLimits) {
  WGPURequestAdapterOptions options = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
  options.powerPreference = WGPUPowerPreference_HighPerformance;
  options.compatibleSurface = surface;
  struct AdapterResult {
    bool done = false;
    WGPUAdapter adapter = nullptr;
    std::string message;
  } a;
  WGPURequestAdapterCallbackInfo adapterInfo = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
  adapterInfo.mode = WGPUCallbackMode_AllowProcessEvents;
  adapterInfo.callback = [](WGPURequestAdapterStatus, WGPUAdapter adapter, WGPUStringView message, void* r, void*) {
    auto* res = static_cast<AdapterResult*>(r);
    res->done = true;
    res->adapter = adapter;
    res->message = str(message);
  };
  adapterInfo.userdata1 = &a;
  wgpuInstanceRequestAdapter(instance, &options, adapterInfo);
  while (!a.done) wgpuInstanceProcessEvents(instance);
  if (!a.adapter) throw std::runtime_error("No WebGPU adapter found: " + a.message);
  adapter = a.adapter;

  WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
  wgpuAdapterGetInfo(adapter, &info);
  adapterName = str(info.device);
  if (adapterName.empty()) adapterName = str(info.description);
  wgpuAdapterInfoFreeMembers(info);

  // Ask for everything the adapter supports: large grids need large storage buffers
  WGPULimits limits = WGPU_LIMITS_INIT;
  wgpuAdapterGetLimits(adapter, &limits);
  const bool timestamps = wgpuAdapterHasFeature(adapter, WGPUFeatureName_TimestampQuery);
  WGPUFeatureName features[] = {WGPUFeatureName_TimestampQuery};

  WGPUDeviceDescriptor desc = WGPU_DEVICE_DESCRIPTOR_INIT;
  desc.label = sv("dcgrid");
  desc.requiredLimits = defaultLimits ? nullptr : &limits;
  desc.requiredFeatureCount = timestamps ? 1 : 0;
  desc.requiredFeatures = features;
  desc.uncapturedErrorCallbackInfo.callback = [](WGPUDevice const*, WGPUErrorType, WGPUStringView message, void*, void*) {
    std::fprintf(stderr, "WebGPU error: %s\n", str(message).c_str());
  };
  desc.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowProcessEvents;
  desc.deviceLostCallbackInfo.callback = [](WGPUDevice const*, WGPUDeviceLostReason reason, WGPUStringView message,
                                            void*, void*) {
    if (reason != WGPUDeviceLostReason_Destroyed) std::fprintf(stderr, "WebGPU device lost: %s\n", str(message).c_str());
  };
#ifdef DCGRID_WEBGPU_DAWN
  // Full-resolution timestamps for profiling (Chrome rounds them to 100 µs)
  const char* disabled[] = {"timestamp_quantization"};
  WGPUDawnTogglesDescriptor toggles = WGPU_DAWN_TOGGLES_DESCRIPTOR_INIT;
  toggles.disabledToggleCount = 1;
  toggles.disabledToggles = disabled;
  desc.nextInChain = &toggles.chain;
#endif
  struct DeviceResult {
    bool done = false;
    WGPUDevice device = nullptr;
    std::string message;
  } d;
  WGPURequestDeviceCallbackInfo deviceInfo = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
  deviceInfo.mode = WGPUCallbackMode_AllowProcessEvents;
  deviceInfo.callback = [](WGPURequestDeviceStatus, WGPUDevice device, WGPUStringView message, void* r, void*) {
    auto* res = static_cast<DeviceResult*>(r);
    res->done = true;
    res->device = device;
    res->message = str(message);
  };
  deviceInfo.userdata1 = &d;
  wgpuAdapterRequestDevice(adapter, &desc, deviceInfo);
  while (!d.done) wgpuInstanceProcessEvents(instance);
  if (!d.device) throw std::runtime_error("Could not create a WebGPU device: " + d.message);
  device = d.device;
  queue = wgpuDeviceGetQueue(device);

  ctx.instance = instance;
  ctx.device = device;
  ctx.queue = queue;
  ctx.timestamps = timestamps;
#ifdef DCGRID_WEBGPU_WGPU
  ctx.poll = [device = device, instance = instance](bool wait) {
    wgpuDevicePoll(device, wait, nullptr);
    wgpuInstanceProcessEvents(instance);
  };
#else
  // Callers that wait poll in a loop until their callback fired
  ctx.poll = [instance = instance](bool wait) {
    wgpuInstanceProcessEvents(instance);
    if (wait) std::this_thread::yield();
  };
#endif
  // Fail early if the host packs the params uniform differently from how this compiler lays it out
  checkParamsLayout(ctx);
}
