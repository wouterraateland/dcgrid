#include "render_target.h"

#include <helper_cuda.h>

namespace {
__global__ void k_to_rgba8(cudaSurfaceObject_t src, uchar4* dst, int2 size, float3 bg) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= size.x || y >= size.y) return;
  const float4 c = surf2Dread<float4>(src, sizeof(float4) * x, y);
  auto u8 = [](float v) { return (unsigned char)(fminf(fmaxf(v, 0.f), 1.f) * 255.f + .5f); };
  const float a = c.w;
  dst[(size.y - 1 - y) * size.x + x] =
      make_uchar4(u8(c.x * a + bg.x * (1 - a)), u8(c.y * a + bg.y * (1 - a)), u8(c.z * a + bg.z * (1 - a)), 255);
}
}  // namespace

void RenderTarget::resize(int width, int height) {
  if (width == size_.x && height == size_.y && array_) return;
  release();
  size_ = make_int2(width, height);
  const cudaChannelFormatDesc format = cudaCreateChannelDesc<float4>();
  checkCudaErrors(cudaMallocArray(&array_, &format, width, height, cudaArraySurfaceLoadStore));
  cudaResourceDesc resource{};
  resource.resType = cudaResourceTypeArray;
  resource.res.array.array = array_;
  checkCudaErrors(cudaCreateSurfaceObject(&surface_, &resource));
  checkCudaErrors(cudaMalloc(&pixels_, sizeof(uchar4) * width * height));
}

const std::vector<uint8_t>& RenderTarget::download(float3 background) {
  const dim3 block(16, 16);
  const dim3 grid((size_.x + block.x - 1) / block.x, (size_.y + block.y - 1) / block.y);
  k_to_rgba8<<<grid, block>>>(surface_, pixels_, size_, background);
  host_.resize(size_t(4) * size_.x * size_.y);
  checkCudaErrors(cudaMemcpy(host_.data(), pixels_, host_.size(), cudaMemcpyDeviceToHost));
  return host_;
}

void RenderTarget::release() {
  if (surface_) cudaDestroySurfaceObject(surface_);
  if (array_) cudaFreeArray(array_);
  if (pixels_) cudaFree(pixels_);
  surface_ = 0;
  array_ = nullptr;
  pixels_ = nullptr;
}
