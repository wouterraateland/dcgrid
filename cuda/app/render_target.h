// Image the render kernels write to (an RGBA float CUDA surface), with a download to 8-bit RGBA.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

class RenderTarget {
 public:
  RenderTarget() = default;
  RenderTarget(const RenderTarget&) = delete;
  RenderTarget& operator=(const RenderTarget&) = delete;
  ~RenderTarget() { release(); }

  /** Reallocates when the size changes. */
  void resize(int width, int height);
  int2 size() const { return size_; }
  cudaSurfaceObject_t surface() const { return surface_; }
  /**
   * RGBA8 pixels composited over `background`, top row first (the kernels write straight alpha,
   * bottom row first).
   */
  const std::vector<uint8_t>& download(float3 background);

 private:
  void release();
  int2 size_ = make_int2(0, 0);
  cudaArray_t array_ = nullptr;
  cudaSurfaceObject_t surface_ = 0;
  uchar4* pixels_ = nullptr;
  std::vector<uint8_t> host_;
};
