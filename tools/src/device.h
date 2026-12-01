// The native WebGPU device (wgpu-native) the tools run the library on.
#pragma once

#include <webgpu/webgpu.h>

#include <string>

#include "gpu.h"

struct Device {
  WGPUInstance instance = nullptr;
  WGPUAdapter adapter = nullptr;
  WGPUDevice device = nullptr;
  WGPUQueue queue = nullptr;
  GpuContext ctx;
  std::string adapterName;

  Device();
  ~Device();
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;

  /**
   * Picks an adapter (one that can present to `surface`, if given) and creates the device, with the
   * adapter's limits or WebGPU's defaults.
   */
  void create(WGPUSurface surface = nullptr, bool defaultLimits = false);
};
