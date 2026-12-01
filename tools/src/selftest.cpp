// dcgrid --selftest: exercises the public API on both grids (sources, solids, inflow maps, field
// output, resets and argument errors) and checks the results numerically. Exits non-zero on failure.
#include <dcgrid/render.h>
#include <dcgrid/webgpu.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "device.h"
#include "gpu.h"
#include "session.h"

namespace {
int failures = 0;

void expect(bool ok, const std::string& what) {
  std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) failures++;
}

/** Reads a 3D float texture (r32float or rgba32float) back to the host. */
std::vector<float> readVolume(const GpuContext& ctx, WGPUTexture texture, uint32_t channels) {
  const uint32_t w = wgpuTextureGetWidth(texture), h = wgpuTextureGetHeight(texture),
                 d = wgpuTextureGetDepthOrArrayLayers(texture);
  const uint32_t rowBytes = 4 * channels * w, stride = (rowBytes + 255) / 256 * 256;
  Buffer staging(ctx, uint64_t(stride) * h * d, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
  WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(ctx.device, nullptr);
  WGPUTexelCopyTextureInfo src = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
  src.texture = texture;
  WGPUTexelCopyBufferInfo dst = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
  dst.buffer = staging.buffer;
  dst.layout.bytesPerRow = stride;
  dst.layout.rowsPerImage = h;
  const WGPUExtent3D size = {w, h, d};
  wgpuCommandEncoderCopyTextureToBuffer(encoder, &src, &dst, &size);
  WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
  wgpuQueueSubmit(ctx.queue, 1, &commands);
  wgpuCommandBufferRelease(commands);
  wgpuCommandEncoderRelease(encoder);
  const auto* bytes = static_cast<const uint8_t*>(mapRead(ctx, staging.buffer, 0, staging.size));
  std::vector<float> out(size_t(channels) * w * h * d);
  for (uint32_t z = 0; z < d; z++)
    for (uint32_t y = 0; y < h; y++)
      std::memcpy(&out[(size_t(z) * h + y) * w * channels], bytes + (size_t(z) * h + y) * stride, rowBytes);
  wgpuBufferUnmap(staging.buffer);
  return out;
}

Texture fieldTexture(const GpuContext& ctx, uint32_t n, WGPUTextureFormat format) {
  return Texture(ctx, WGPUTextureDimension_3D, format, {n, n, n},
                 WGPUTextureUsage_StorageBinding | WGPUTextureUsage_CopySrc);
}

/** Samples a field (waiting for the field pipelines on first use). */
std::vector<float> sample(const Device& gpu, DCGridSimulation* sim, DCGridField field, const Texture& t,
                          uint32_t channels) {
  DCGridResult r;
  waitUntil(gpu.ctx, [&] {
    dcgridPoll(sim);
    r = dcgridSampleFieldWebGPU(sim, field, t.texture);
    return r != DCGRID_ERROR_NOT_READY;
  });
  check(r);
  dcgridFlush(sim);
  return readVolume(gpu.ctx, t.texture, channels);
}

void waitReady(const Device& gpu, DCGridSimulation* sim) {
  waitUntil(gpu.ctx, [&] {
    dcgridPoll(sim);
    const DCGridResult s = dcgridGetStatus(sim);
    if (s != DCGRID_SUCCESS && s != DCGRID_ERROR_NOT_READY) throw std::runtime_error(dcgridGetLastError());
    return s == DCGRID_SUCCESS;
  });
}

void steps(const Device& gpu, DCGridSimulation* sim, int n) {
  for (int i = 0; i < n; i++) check(dcgridStep(sim));
  waitUntil(gpu.ctx, [&] {
    dcgridPoll(sim);
    return dcgridStepsInFlight(sim) == 0;
  });
}

/** A ball of radius r (fraction of the domain) at the center as a scalar volume of n³ voxels. */
std::vector<float> ball(uint32_t n, float r, float inside, float outside) {
  std::vector<float> v(size_t(n) * n * n);
  for (uint32_t z = 0; z < n; z++)
    for (uint32_t y = 0; y < n; y++)
      for (uint32_t x = 0; x < n; x++) {
        const float dx = float(x) / (n - 1) - .5f, dy = float(y) / (n - 1) - .5f, dz = float(z) / (n - 1) - .5f;
        v[(size_t(z) * n + y) * n + x] = std::sqrt(dx * dx + dy * dy + dz * dz) < r ? inside : outside;
      }
  return v;
}

void testGrid(const Device& gpu, DCGridGrid grid) {
  std::printf("%s grid\n", grid == DCGRID_GRID_ADAPTIVE ? "Adaptive" : "Uniform");
  const GpuContext& ctx = gpu.ctx;
  DCGridDesc desc;
  dcgridDescDefaults(&desc);
  desc.grid = grid;
  desc.size[0] = desc.size[1] = desc.size[2] = 64;
  desc.cellSize = 100;
  // Fewer blocks than the 4096 of the finest level: the grid has to choose where to refine
  desc.maxBlocks = 1500;
  desc.dt = 1;
  // Refine towards the center: deterministic, unlike vorticity in a few steps
  desc.criterion = DCGRID_CRITERION_STATIC;
  DCGridSimulation* sim = nullptr;
  check(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim));
  expect(!dcgridIsReady(sim), "not ready right after creation");
  expect(dcgridStep(sim) == DCGRID_ERROR_NOT_READY, "stepping before ready reports NOT_READY");
  waitReady(gpu, sim);
  expect(true, "built and reset");

  const uint32_t n = 32;
  Texture scalar = fieldTexture(ctx, n, WGPUTextureFormat_R32Float);
  Texture vector = fieldTexture(ctx, n, WGPUTextureFormat_RGBA32Float);
  auto sum = [](const std::vector<float>& v, uint32_t stride, uint32_t c) {
    double s = 0;
    for (size_t i = c; i < v.size(); i += stride) s += v[i];
    return s;
  };

  // Sources: density in a ball at the center, upward acceleration everywhere
  const uint32_t sn = 16;
  std::vector<float> density = ball(sn, .2f, .01f, 0);
  std::vector<float> lift(size_t(4) * sn * sn * sn, 0);
  for (size_t i = 0; i < lift.size(); i += 4) lift[i + 1] = 1;
  DCGridHostVolume d{{sn, sn, sn}, 1, density.data()}, v{{sn, sn, sn}, 4, lift.data()};
  check(dcgridSetSources(sim, &d, &v));
  steps(gpu, sim, 5);
  const auto rho = sample(gpu, sim, DCGRID_FIELD_DENSITY, scalar, 1);
  const auto vel = sample(gpu, sim, DCGRID_FIELD_VELOCITY, vector, 4);
  bool finite = true;
  for (float x : rho) finite &= std::isfinite(x);
  for (float x : vel) finite &= std::isfinite(x);
  expect(finite, "density and velocity are finite");
  expect(sum(rho, 1, 0) > 0, "the density source adds density (sum " + std::to_string(sum(rho, 1, 0)) + ")");
  expect(sum(vel, 4, 1) > 0, "the velocity source accelerates upwards (sum of v.y " + std::to_string(sum(vel, 4, 1)) + ")");
  const float center = rho[(size_t(n / 2) * n + n / 2) * n + n / 2], corner = rho[0];
  expect(center > corner, "density is highest at the source");

  // Solids: fluidity drops inside a ball (signed distance in meters)
  std::vector<float> sdf(size_t(sn) * sn * sn);
  for (uint32_t z = 0; z < sn; z++)
    for (uint32_t y = 0; y < sn; y++)
      for (uint32_t x = 0; x < sn; x++) {
        const float dx = float(x) / (sn - 1) - .5f, dy = float(y) / (sn - 1) - .5f, dz = float(z) / (sn - 1) - .5f;
        sdf[(size_t(z) * sn + y) * sn + x] = (std::sqrt(dx * dx + dy * dy + dz * dz) - .25f) * 6400;
      }
  DCGridHostVolume solid{{sn, sn, sn}, 1, sdf.data()};
  check(dcgridSetSolids(sim, &solid));
  steps(gpu, sim, 1);
  const auto fluid = sample(gpu, sim, DCGRID_FIELD_FLUIDITY, scalar, 1);
  expect(fluid[(size_t(n / 2) * n + n / 2) * n + n / 2] < .01f,
         "no fluid at the solid's center (" + std::to_string(fluid[(size_t(n / 2) * n + n / 2) * n + n / 2]) + ")");
  expect(fluid[0] > .99f, "fluid away from the solid");

  // Cell size: adaptive grids refine below the coarsest level
  const auto cellSize = sample(gpu, sim, DCGRID_FIELD_CELL_SIZE, scalar, 1);
  float minSize = 1e9f, maxSize = 0;
  for (float x : cellSize) minSize = std::min(minSize, x), maxSize = std::max(maxSize, x);
  if (grid == DCGRID_GRID_ADAPTIVE)
    expect(minSize >= 1 && maxSize > minSize, "cell sizes vary (" + std::to_string(minSize) + " to " + std::to_string(maxSize) + ")");
  else
    expect(minSize == 1 && maxSize == 1, "uniform cells are size 1");

  // Inflow faces: a map on an inflow face; errors on other faces
  DCGridStepParams p;
  dcgridGetStepParams(sim, &p);
  expect(dcgridSetInflowMap(sim, DCGRID_FACE_NEGATIVE_X, std::vector<float>(4 * 64 * 64, 1).data()) ==
             DCGRID_ERROR_INVALID_ARGUMENT,
         "inflow maps need an inflow face");
  p.faces[DCGRID_FACE_NEGATIVE_X] = {DCGRID_FACE_INFLOW, {20, 0, 0}, 0};
  p.faces[DCGRID_FACE_POSITIVE_X] = {DCGRID_FACE_OUTFLOW, {0, 0, 0}, 0};
  check(dcgridSetStepParams(sim, &p));
  std::vector<float> map(4 * 64 * 64, 0);
  for (size_t i = 0; i < map.size(); i += 4) map[i] = 20, map[i + 3] = .01f;
  check(dcgridSetInflowMap(sim, DCGRID_FACE_NEGATIVE_X, map.data()));
  check(dcgridSetSources(sim, nullptr, nullptr));
  check(dcgridSetSolids(sim, nullptr));
  check(dcgridReset(sim));
  expect(!dcgridIsReady(sim) || grid == DCGRID_GRID_UNIFORM, "resetting");
  waitReady(gpu, sim);
  steps(gpu, sim, 10);
  const auto wind = sample(gpu, sim, DCGRID_FIELD_VELOCITY, vector, 4);
  const auto smoke = sample(gpu, sim, DCGRID_FIELD_DENSITY, scalar, 1);
  expect(sum(wind, 4, 0) / (n * n * n) > 1, "inflow drives wind along +x (mean v.x " + std::to_string(sum(wind, 4, 0) / (n * n * n)) + ")");
  expect(smoke[(size_t(n / 2) * n + n / 2) * n] > 0, "inflow carries density in");

  DCGridStats stats;
  dcgridGetStats(sim, &stats);
  expect(stats.steps == 16, "16 steps counted");
  dcgridDestroy(sim);
}

void testErrors(const Device& gpu) {
  std::printf("Arguments\n");
  DCGridDesc desc;
  dcgridDescDefaults(&desc);
  DCGridSimulation* sim = nullptr;
  desc.size[1] = 2;
  expect(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim) == DCGRID_ERROR_INVALID_ARGUMENT && !sim,
         std::string("too small a grid is rejected: ") + dcgridGetLastError());
  dcgridDescDefaults(&desc);
  desc.grid = DCGRID_GRID_UNIFORM;
  desc.extensions = DCGRID_EXTENSION_WEATHER;
  expect(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim) == DCGRID_ERROR_INVALID_ARGUMENT,
         std::string("weather on the uniform grid is rejected: ") + dcgridGetLastError());
  dcgridDescDefaults(&desc);
  desc.maxBlocks = 0;
  expect(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim) == DCGRID_ERROR_INVALID_ARGUMENT,
         std::string("too few blocks are rejected: ") + dcgridGetLastError());
  dcgridDescDefaults(&desc);
  check(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim));
  dcgridDestroy(sim);
  expect(true, "destroying a simulation that is still building");
}
}  // namespace

int runSelfTest() {
  Device gpu;
  gpu.create();
  std::printf("Self-test on %s\n", gpu.adapterName.c_str());
  try {
    testGrid(gpu, DCGRID_GRID_ADAPTIVE);
    testGrid(gpu, DCGRID_GRID_UNIFORM);
    testErrors(gpu);
  } catch (const std::exception& e) {
    expect(false, std::string("unexpected error: ") + e.what());
  }
  std::printf(failures ? "%d failures\n" : "All checks passed\n", failures);
  return failures ? 1 : 0;
}
