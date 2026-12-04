// dcgrid --selftest: exercises the public API on both grids (sources, solids, inflow maps, field
// output, resets and argument errors) and checks the results numerically. Exits non-zero on failure.
#include <dcgrid/render.h>
#include <dcgrid/webgpu.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "camera.h"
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
  DCGridStepParams p{};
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

/** Signed distance volume (meters, for a cubic box of `boxSize` m) of n³ voxels over [0, 1]³. */
std::vector<float> sdfVolume(uint32_t n, float boxSize, const std::function<float(float, float, float)>& local) {
  std::vector<float> v(size_t(n) * n * n);
  for (uint32_t z = 0; z < n; z++)
    for (uint32_t y = 0; y < n; y++)
      for (uint32_t x = 0; x < n; x++)
        v[(size_t(z) * n + y) * n + x] = local(float(x) / (n - 1), float(y) / (n - 1), float(z) / (n - 1)) * boxSize;
  return v;
}

DCGridPlacement box(float x, float y, float z, float size, std::array<float, 4> rotation = {0, 0, 0, 0}) {
  DCGridPlacement p{};
  p.center[0] = x, p.center[1] = y, p.center[2] = z;
  p.size[0] = p.size[1] = p.size[2] = size;
  std::copy(rotation.begin(), rotation.end(), p.rotation);
  return p;
}

/** Solid and source slots with placements: union, rotation, moving, errors. */
void testSlots(const Device& gpu, DCGridGrid grid) {
  std::printf("%s grid: solid and source slots\n", grid == DCGRID_GRID_ADAPTIVE ? "Adaptive" : "Uniform");
  const GpuContext& ctx = gpu.ctx;
  DCGridDesc desc;
  dcgridDescDefaults(&desc);
  desc.grid = grid;
  desc.size[0] = desc.size[1] = desc.size[2] = 64;
  desc.cellSize = 100;  // a 6400 m cube
  desc.maxBlocks = 4096 + 512 + 64 + 8 + 1;  // room to refine every level
  desc.dt = 1;
  desc.criterion = DCGRID_CRITERION_STATIC;
  DCGridSimulation* sim = nullptr;
  check(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim));
  waitReady(gpu, sim);
  const uint32_t n = 32;  // texel i at (i + 1/2) · 200 m
  Texture scalar = fieldTexture(ctx, n, WGPUTextureFormat_R32Float);
  auto at = [&](const std::vector<float>& v, float x, float y, float z) {
    auto i = [&](float m) { return std::min(n - 1, uint32_t(m / 200)); };
    return v[(size_t(i(z)) * n + i(y)) * n + i(x)];
  };

  // Two balls from one volume, in boxes of 2400 m at x = 1600 and 4800
  const std::vector<float> ball = sdfVolume(16, 2400, [](float x, float y, float z) {
    return std::sqrt((x - .5f) * (x - .5f) + (y - .5f) * (y - .5f) + (z - .5f) * (z - .5f)) - .4f;
  });
  DCGridHostVolume ballVolume{{16, 16, 16}, 1, ball.data()};
  DCGridSolid a{box(1600, 3200, 3200, 2400)}, b{box(4800, 3200, 3200, 2400)};
  check(dcgridSetSolid(sim, 0, &ballVolume, &a));
  check(dcgridSetSolid(sim, 3, &ballVolume, &b));
  steps(gpu, sim, 1);
  auto fluid = sample(gpu, sim, DCGRID_FIELD_FLUIDITY, scalar, 1);
  expect(at(fluid, 1600, 3200, 3200) < .01f && at(fluid, 4800, 3200, 3200) < .01f, "two placed solids");
  expect(at(fluid, 3200, 3200, 3200) > .99f, "fluid between them");

  // Move solid 3 down: its old place is fluid again
  b.placement.center[1] = 1600;
  check(dcgridPlaceSolid(sim, 3, &b));
  steps(gpu, sim, 1);
  fluid = sample(gpu, sim, DCGRID_FIELD_FLUIDITY, scalar, 1);
  expect(at(fluid, 4800, 3200, 3200) > .99f && at(fluid, 4800, 1600, 3200) < .01f, "a moved solid");

  // A slab thin along the box's x, rotated 90° about z: thin along y in the domain
  const std::vector<float> slab = sdfVolume(16, 3200, [](float x, float, float) { return std::abs(x - .5f) - .1f; });
  DCGridHostVolume slabVolume{{16, 16, 16}, 1, slab.data()};
  const float s = std::sqrt(.5f);
  DCGridSolid rotated{box(3200, 3200, 3200, 3200, {0, 0, s, s})};
  check(dcgridSetSolid(sim, 0, &slabVolume, &rotated));
  check(dcgridSetSolid(sim, 3, nullptr, nullptr));
  steps(gpu, sim, 1);
  fluid = sample(gpu, sim, DCGRID_FIELD_FLUIDITY, scalar, 1);
  expect(at(fluid, 3200 + 1000, 3200, 3200) < .01f && at(fluid, 3200, 3200 + 1000, 3200) > .99f,
         "a rotated solid (" + std::to_string(at(fluid, 4200, 3200, 3200)) + ", " + std::to_string(at(fluid, 3200, 4200, 3200)) + ")");
  expect(at(fluid, 3200, 3200, 3200 + 2000) > .99f, "nothing outside a solid's box");

  // A density source in a box at one corner only
  check(dcgridSetSolids(sim, nullptr));
  const std::vector<float> ones(8, 1);
  DCGridHostVolume one{{2, 2, 2}, 1, ones.data()};
  const DCGridPlacement corner = box(1200, 1200, 1200, 1600);
  check(dcgridSetSource(sim, 2, &one, &corner));
  steps(gpu, sim, 1);
  auto rho = sample(gpu, sim, DCGRID_FIELD_DENSITY, scalar, 1);
  expect(at(rho, 1200, 1200, 1200) > .5f && at(rho, 5200, 5200, 5200) == 0, "a placed source (" + std::to_string(at(rho, 1200, 1200, 1200)) + ")");
  const DCGridPlacement other = box(5200, 5200, 5200, 1600);
  check(dcgridPlaceSource(sim, 2, &other));
  steps(gpu, sim, 1);
  rho = sample(gpu, sim, DCGRID_FIELD_DENSITY, scalar, 1);
  expect(at(rho, 5200, 5200, 5200) > .5f, "a moved source");

  expect(dcgridSetSolid(sim, DCGRID_MAX_SOLIDS, &ballVolume, nullptr) == DCGRID_ERROR_INVALID_ARGUMENT, "solid index out of range");
  expect(dcgridPlaceSolid(sim, 5, &a) == DCGRID_ERROR_INVALID_ARGUMENT, "moving an unset solid");
  DCGridSolid flat = a;
  flat.placement.size[1] = 0;
  expect(dcgridSetSolid(sim, 1, &ballVolume, &flat) == DCGRID_ERROR_INVALID_ARGUMENT, "a box without height");
  expect(dcgridSetSource(sim, DCGRID_MAX_SOURCES, &one, nullptr) == DCGRID_ERROR_INVALID_ARGUMENT, "source index out of range");
  dcgridDestroy(sim);
}

/** Moving solids push the fluid: translation and rotation. */
void testMovingSolids(const Device& gpu, DCGridGrid grid) {
  std::printf("%s grid: moving solids\n", grid == DCGRID_GRID_ADAPTIVE ? "Adaptive" : "Uniform");
  const GpuContext& ctx = gpu.ctx;
  DCGridDesc desc;
  dcgridDescDefaults(&desc);
  desc.grid = grid;
  desc.size[0] = desc.size[1] = desc.size[2] = 64;
  desc.cellSize = 100;
  desc.maxBlocks = 4096 + 512 + 64 + 8 + 1;
  desc.dt = 1;
  desc.criterion = DCGRID_CRITERION_STATIC;
  DCGridSimulation* sim = nullptr;
  check(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim));
  waitReady(gpu, sim);
  const uint32_t n = 32;
  Texture vector = fieldTexture(ctx, n, WGPUTextureFormat_RGBA32Float);
  auto vx = [&](const std::vector<float>& v, float x, float y, float z) {
    auto i = [&](float m) { return std::min(n - 1, uint32_t(m / 200)); };
    return v[4 * ((size_t(i(z)) * n + i(y)) * n + i(x))];
  };
  auto maxSpeed = [](const std::vector<float>& v) {
    float m = 0;
    for (size_t i = 0; i < v.size(); i += 4) m = std::max(m, std::hypot(v[i], v[i + 1], v[i + 2]));
    return m;
  };

  // A ball of radius 960 m at the center moving along +x at 50 m/s
  const std::vector<float> ball = sdfVolume(16, 2400, [](float x, float y, float z) {
    return std::sqrt((x - .5f) * (x - .5f) + (y - .5f) * (y - .5f) + (z - .5f) * (z - .5f)) - .4f;
  });
  DCGridHostVolume ballVolume{{16, 16, 16}, 1, ball.data()};
  DCGridSolid still{box(3200, 3200, 3200, 2400)};
  check(dcgridSetSolid(sim, 0, &ballVolume, &still));
  steps(gpu, sim, 1);
  expect(maxSpeed(sample(gpu, sim, DCGRID_FIELD_VELOCITY, vector, 4)) < 1e-3f, "a still solid leaves the air still");
  DCGridSolid moving = still;
  moving.velocity[0] = 50;
  check(dcgridPlaceSolid(sim, 0, &moving));
  // The projection is approximate per step; the flow settles over a few
  steps(gpu, sim, 5);
  auto v = sample(gpu, sim, DCGRID_FIELD_VELOCITY, vector, 4);
  const float front = vx(v, 3200 + 1100, 3200, 3200), side = vx(v, 3200, 3200 + 1500, 3200);
  // Potential flow past a sphere: 50 m/s × (960 / 1100)³ ≈ 33 m/s at the sampled point
  expect(front > 20 && front < 50, "the air ahead moves with the solid (v.x " + std::to_string(front) + ", about 33 expected)");
  expect(side < 0, "the air flows back around it (v.x " + std::to_string(side) + ")");

  // A slab in the yz plane turning about y: its +z half moves along +x, its -z half along -x
  check(dcgridReset(sim));
  waitReady(gpu, sim);
  const std::vector<float> slab = sdfVolume(16, 3200, [](float x, float, float) { return std::abs(x - .5f) - .1f; });
  DCGridHostVolume slabVolume{{16, 16, 16}, 1, slab.data()};
  DCGridSolid turning{box(3200, 3200, 3200, 3200)};
  turning.angularVelocity[1] = .05f;
  check(dcgridSetSolid(sim, 0, &slabVolume, &turning));
  steps(gpu, sim, 5);
  v = sample(gpu, sim, DCGRID_FIELD_VELOCITY, vector, 4);
  const float pushed = vx(v, 3200 + 700, 3200, 3200 + 1000), pulled = vx(v, 3200 + 700, 3200, 3200 - 1000);
  expect(pushed > 5 && pulled < -5, "a turning solid pushes on one side and pulls on the other (" + std::to_string(pushed) + ", " +
                                        std::to_string(pulled) + ")");
  DCGridSolid fast = turning;
  fast.velocity[0] = INFINITY;
  expect(dcgridPlaceSolid(sim, 0, &fast) == DCGRID_ERROR_INVALID_ARGUMENT, "infinite velocities are rejected");
  dcgridDestroy(sim);
}

/** The weather extension with solids, sources and faces of the caller's. */
void testWeatherScene(const Device& gpu) {
  std::printf("Weather with solids, sources and faces\n");
  const GpuContext& ctx = gpu.ctx;
  uint32_t wildfire = 0;
  while (wildfire < dcgridSceneCount() && std::strcmp(dcgridSceneName(wildfire), "Wildfire") != 0) wildfire++;
  DCGridDesc desc;
  dcgridDescDefaults(&desc);
  desc.maxBlocks = 4096 + 512 + 64 + 8 + 1;
  // The scene fills a weather struct of ours
  DCGridWeatherDesc weather;
  dcgridWeatherDescDefaults(&weather);
  desc.nextInChain = &weather.chain;
  check(dcgridSceneDescribe(wildfire, 64, &desc, nullptr));
  expect(desc.nextInChain == &weather.chain && weather.ignite == 1, "the scene fills the weather struct in the chain");
  expect(desc.faces[DCGRID_FACE_NEGATIVE_X].type == DCGRID_FACE_WIND && desc.faces[DCGRID_FACE_NEGATIVE_Y].type == DCGRID_FACE_FREE_SLIP,
         "the preset blows its wind through wind faces");
  weather.wind[0] = 10;
  DCGridSimulation* sim = nullptr;
  check(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim));
  weather.wind[0] = 99;  // copied at creation
  check(dcgridSceneApply(sim, wildfire));
  waitReady(gpu, sim);
  {
    DCGridWeatherStepParams ws{};
    ws.chain.sType = DCGRID_STYPE_WEATHER_STEP_PARAMS;
    DCGridStepParams p{};
    p.nextInChain = &ws.chain;
    dcgridGetStepParams(sim, &p);
    expect(p.nextInChain == &ws.chain && ws.wind[0] == 10 && ws.emitHeat == weather.emitHeat,
           "step params fill the weather struct in their chain");
    p.nextInChain = nullptr;
    check(dcgridSetStepParams(sim, &p));
    p.nextInChain = &ws.chain;
    dcgridGetStepParams(sim, &p);
    expect(ws.wind[0] == 10, "without it the weather settings stay");
  }
  const uint32_t n = 32;
  const float cell = desc.cellSize;  // meters (the scene's extent / 64)
  Texture scalar = fieldTexture(ctx, n, WGPUTextureFormat_R32Float);
  Texture vector = fieldTexture(ctx, n, WGPUTextureFormat_RGBA32Float);
  auto at = [&](const std::vector<float>& v, uint32_t channels, float fx, float fy, float fz) {
    auto i = [&](float f) { return std::min(n - 1, uint32_t(f * n)); };
    return v[channels * ((size_t(i(fz)) * n + i(fy)) * n + i(fx))];
  };
  auto meanX = [](const std::vector<float>& v) {
    double s = 0;
    for (size_t i = 0; i < v.size(); i += 4) s += v[i];
    return s / double(v.size() / 4);
  };

  // A ball high above the terrain, and smoke from a source next to it
  const float side = 64 * cell;
  const std::vector<float> ball = sdfVolume(16, side / 4, [](float x, float y, float z) {
    return std::sqrt((x - .5f) * (x - .5f) + (y - .5f) * (y - .5f) + (z - .5f) * (z - .5f)) - .4f;
  });
  DCGridHostVolume ballVolume{{16, 16, 16}, 1, ball.data()};
  DCGridSolid high{box(side * .5f, side * .75f, side * .5f, side / 4)};
  check(dcgridSetSolid(sim, 0, &ballVolume, &high));
  const std::vector<float> ones(8, 1e-3f);
  DCGridHostVolume one{{2, 2, 2}, 1, ones.data()};
  const DCGridPlacement source = box(side * .3f, side * .75f, side * .5f, side / 8);
  check(dcgridSetSource(sim, 0, &one, &source));
  steps(gpu, sim, 5);
  const auto fluid = sample(gpu, sim, DCGRID_FIELD_FLUIDITY, scalar, 1);
  expect(at(fluid, 1, .5f, .75f, .5f) < .01f && at(fluid, 1, .5f, .5f, .5f) > .99f, "a solid in a weather scene");
  expect(at(fluid, 1, .5f, .01f, .5f) < .5f, "the terrain is still solid");
  const auto smoke = sample(gpu, sim, DCGRID_FIELD_DENSITY, scalar, 1);
  double total = 0;
  for (float x : smoke) total += x;
  expect(total > 0, "a source adds smoke to a weather scene");
  const double windy = meanX(sample(gpu, sim, DCGRID_FIELD_VELOCITY, vector, 4));

  // The same scene with no-slip sides: the wind no longer blows in
  DCGridStepParams p{};
  dcgridGetStepParams(sim, &p);
  for (int f : {DCGRID_FACE_NEGATIVE_X, DCGRID_FACE_POSITIVE_X, DCGRID_FACE_NEGATIVE_Z, DCGRID_FACE_POSITIVE_Z})
    p.faces[f] = {DCGRID_FACE_NO_SLIP, {0, 0, 0}, 0};
  check(dcgridSetStepParams(sim, &p));
  check(dcgridReset(sim));
  waitReady(gpu, sim);
  steps(gpu, sim, 5);
  const double walled = meanX(sample(gpu, sim, DCGRID_FIELD_VELOCITY, vector, 4));
  expect(windy > 5 && std::abs(walled) < windy / 4,
         "weather follows the faces (mean v.x " + std::to_string(windy) + " with wind, " + std::to_string(walled) + " walled in)");
  dcgridDestroy(sim);

  dcgridDescDefaults(&desc);
  desc.faces[0].type = DCGRID_FACE_WIND;
  expect(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim) == DCGRID_ERROR_INVALID_ARGUMENT,
         std::string("wind faces need the weather extension: ") + dcgridGetLastError());
}

/** A weather terrain of the caller's. */
void testTerrain(const Device& gpu) {
  std::printf("Weather terrain from a height map\n");
  const GpuContext& ctx = gpu.ctx;
  uint32_t wildfire = 0;
  while (wildfire < dcgridSceneCount() && std::strcmp(dcgridSceneName(wildfire), "Wildfire") != 0) wildfire++;
  DCGridDesc desc;
  dcgridDescDefaults(&desc);
  desc.maxBlocks = 4096 + 512 + 64 + 8 + 1;
  check(dcgridSceneDescribe(wildfire, 64, &desc, nullptr));
  DCGridSimulation* sim = nullptr;
  check(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim));
  check(dcgridSceneApply(sim, wildfire));
  waitReady(gpu, sim);
  const uint32_t n = 32;
  Texture scalar = fieldTexture(ctx, n, WGPUTextureFormat_R32Float);
  auto at = [&](const std::vector<float>& v, float fx, float fy, float fz) {
    auto i = [&](float f) { return std::min(n - 1, uint32_t(f * n)); };
    return v[(size_t(i(fz)) * n + i(fy)) * n + i(fx)];
  };

  // A plateau 3 km high over the middle of a flat 10 km footprint
  const uint32_t tn = 33;
  std::vector<float> height(size_t(tn) * tn), fuel(size_t(tn) * tn, 0);
  for (uint32_t z = 0; z < tn; z++)
    for (uint32_t x = 0; x < tn; x++) {
      const bool middle = std::abs(float(x) / (tn - 1) - .5f) < .2f && std::abs(float(z) / (tn - 1) - .5f) < .2f;
      height[z * tn + x] = middle ? 3000 : 0;
    }
  DCGridTerrainMap plateau{{tn, tn}, height.data(), fuel.data(), nullptr, nullptr};
  check(dcgridSetTerrain(sim, &plateau));
  steps(gpu, sim, 1);
  auto fluid = sample(gpu, sim, DCGRID_FIELD_FLUIDITY, scalar, 1);
  expect(at(fluid, .5f, .2f, .5f) < .01f && at(fluid, .1f, .2f, .1f) > .99f, "a plateau from a height map");
  check(dcgridReset(sim));
  waitReady(gpu, sim);
  steps(gpu, sim, 1);
  fluid = sample(gpu, sim, DCGRID_FIELD_FLUIDITY, scalar, 1);
  expect(at(fluid, .5f, .2f, .5f) < .01f, "the terrain is kept across resets");
  check(dcgridSetTerrain(sim, nullptr));
  steps(gpu, sim, 1);
  fluid = sample(gpu, sim, DCGRID_FIELD_FLUIDITY, scalar, 1);
  expect(at(fluid, .5f, .2f, .5f) > .99f, "back to the preset's hill");

  DCGridTerrainMap tiny{{1, 5}, height.data(), nullptr, nullptr, nullptr};
  expect(dcgridSetTerrain(sim, &tiny) == DCGRID_ERROR_INVALID_ARGUMENT, "too few terrain samples");
  dcgridDestroy(sim);
  dcgridDescDefaults(&desc);
  check(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim));
  expect(dcgridSetTerrain(sim, &plateau) == DCGRID_ERROR_INVALID_ARGUMENT, "terrains need the weather extension");
  dcgridDestroy(sim);
}

/** IEEE half of a float in the normal range (test data only). */
uint16_t toHalf(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t exponent = int32_t((x >> 23) & 0xff) - 112;
  if (exponent <= 0) return uint16_t(sign);
  return uint16_t(sign | (uint32_t(exponent) << 10) | ((x >> 13) & 0x3ffu));
}

/** A half-float 3D texture of the caller's, written from floats (1 or 4 channels). */
Texture halfTexture(const GpuContext& ctx, uint32_t n, uint32_t channels, const std::vector<float>& values) {
  Texture t(ctx, WGPUTextureDimension_3D, channels == 1 ? WGPUTextureFormat_R16Float : WGPUTextureFormat_RGBA16Float,
            {n, n, n}, WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst | WGPUTextureUsage_CopySrc);
  std::vector<uint16_t> half(values.size());
  for (size_t i = 0; i < values.size(); i++) half[i] = toHalf(values[i]);
  WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
  dst.texture = t.texture;
  WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
  layout.bytesPerRow = 2 * channels * n;
  layout.rowsPerImage = n;
  const WGPUExtent3D size = {n, n, n};
  wgpuQueueWriteTexture(ctx.queue, &dst, half.data(), half.size() * 2, &layout, &size);
  return t;
}

/** Volumes from textures the caller owns, and region updates of host volumes. */
void testTextures(const Device& gpu, DCGridGrid grid) {
  std::printf("%s grid: volume textures and region updates\n", grid == DCGRID_GRID_ADAPTIVE ? "Adaptive" : "Uniform");
  const GpuContext& ctx = gpu.ctx;
  DCGridDesc desc;
  dcgridDescDefaults(&desc);
  desc.grid = grid;
  desc.size[0] = desc.size[1] = desc.size[2] = 64;
  desc.cellSize = 100;
  desc.maxBlocks = 4096 + 512 + 64 + 8 + 1;
  desc.dt = 1;
  desc.criterion = DCGRID_CRITERION_STATIC;
  DCGridSimulation* sim = nullptr;
  check(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim));
  waitReady(gpu, sim);
  const uint32_t n = 32;
  Texture scalar = fieldTexture(ctx, n, WGPUTextureFormat_R32Float);
  Texture vector = fieldTexture(ctx, n, WGPUTextureFormat_RGBA32Float);
  const size_t center = (size_t(n / 2) * n + n / 2) * n + n / 2;

  // A ball written by the caller into a texture; then cleared, with dcgridPlaceSolid to refresh
  const uint32_t sn = 16;
  const std::vector<float> ball = sdfVolume(sn, 6400, [](float x, float y, float z) {
    return std::sqrt((x - .5f) * (x - .5f) + (y - .5f) * (y - .5f) + (z - .5f) * (z - .5f)) - .25f;
  });
  Texture sdf = halfTexture(ctx, sn, 1, ball);
  DCGridSolid whole{};
  check(dcgridSetSolidTextureWebGPU(sim, 2, sdf.texture, &whole));
  steps(gpu, sim, 1);
  auto fluid = sample(gpu, sim, DCGRID_FIELD_FLUIDITY, scalar, 1);
  expect(fluid[center] < .01f && fluid[0] > .99f, "a solid from a texture of the caller's");
  Texture empty = halfTexture(ctx, sn, 1, std::vector<float>(size_t(sn) * sn * sn, 1000));
  WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(ctx.device, nullptr);
  WGPUTexelCopyTextureInfo from = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT, to = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
  from.texture = empty.texture;
  to.texture = sdf.texture;
  const WGPUExtent3D extent = {sn, sn, sn};
  wgpuCommandEncoderCopyTextureToTexture(encoder, &from, &to, &extent);
  WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
  wgpuQueueSubmit(ctx.queue, 1, &commands);
  wgpuCommandBufferRelease(commands);
  wgpuCommandEncoderRelease(encoder);
  check(dcgridPlaceSolid(sim, 2, &whole));
  steps(gpu, sim, 1);
  fluid = sample(gpu, sim, DCGRID_FIELD_FLUIDITY, scalar, 1);
  expect(fluid[center] > .99f, "the solid follows the texture's new contents");

  // A velocity source from an rgba16float texture: 10 m/s² along +x
  std::vector<float> push(size_t(4) * sn * sn * sn, 0);
  for (size_t i = 0; i < push.size(); i += 4) push[i] = 10;
  Texture pushTexture = halfTexture(ctx, sn, 4, push);
  check(dcgridSetSourceTextureWebGPU(sim, 1, pushTexture.texture, nullptr));
  steps(gpu, sim, 1);
  const auto vel = sample(gpu, sim, DCGRID_FIELD_VELOCITY, vector, 4);
  expect(vel[4 * center] > 5, "a velocity source from a texture (v.x " + std::to_string(vel[4 * center]) + ")");

  Texture flat(ctx, WGPUTextureDimension_2D, WGPUTextureFormat_R16Float, {sn, sn, 1}, WGPUTextureUsage_TextureBinding);
  expect(dcgridSetSolidTextureWebGPU(sim, 0, flat.texture, nullptr) == DCGRID_ERROR_INVALID_ARGUMENT, "2D textures are rejected");
  expect(dcgridSetSolidTextureWebGPU(sim, 0, pushTexture.texture, nullptr) == DCGRID_ERROR_INVALID_ARGUMENT,
         "vector textures are rejected for solids");
  Texture bytes(ctx, WGPUTextureDimension_3D, WGPUTextureFormat_RGBA8Unorm, {sn, sn, sn}, WGPUTextureUsage_TextureBinding);
  expect(dcgridSetSourceTextureWebGPU(sim, 0, bytes.texture, nullptr) == DCGRID_ERROR_INVALID_ARGUMENT,
         "unfiltered formats are rejected");

  // Region updates: an empty host volume, then a solid block written into its middle
  check(dcgridSetSourceTextureWebGPU(sim, 1, pushTexture.texture, nullptr));
  check(dcgridSetSource(sim, 1, nullptr, nullptr));
  const std::vector<float> clear(size_t(sn) * sn * sn, 1000), block(64, -1000);
  DCGridHostVolume clearVolume{{sn, sn, sn}, 1, clear.data()}, blockVolume{{4, 4, 4}, 1, block.data()};
  check(dcgridSetSolid(sim, 2, &clearVolume, nullptr));
  const uint32_t middle[3] = {6, 6, 6};
  check(dcgridUpdateSolid(sim, 2, middle, &blockVolume));
  steps(gpu, sim, 1);
  fluid = sample(gpu, sim, DCGRID_FIELD_FLUIDITY, scalar, 1);
  expect(fluid[center] < .01f && fluid[0] > .99f, "a region written into a solid");
  const uint32_t past[3] = {14, 0, 0};
  expect(dcgridUpdateSolid(sim, 2, past, &blockVolume) == DCGRID_ERROR_INVALID_ARGUMENT, "regions past the volume are rejected");
  expect(dcgridUpdateSource(sim, 0, middle, &blockVolume) == DCGRID_ERROR_INVALID_ARGUMENT, "updating an unset source");
  check(dcgridSetSolidTextureWebGPU(sim, 3, sdf.texture, nullptr));
  expect(dcgridUpdateSolid(sim, 3, middle, &blockVolume) == DCGRID_ERROR_INVALID_ARGUMENT, "updating a texture of the caller's");
  dcgridDestroy(sim);
}

/** A simulation of n³ cells (100 m) with the static criterion, ready to step. */
DCGridSimulation* smallSim(const Device& gpu, DCGridGrid grid, uint32_t n = 64,
                           const std::function<void(DCGridDesc&)>& edit = {}) {
  DCGridDesc desc;
  dcgridDescDefaults(&desc);
  desc.grid = grid;
  desc.size[0] = desc.size[1] = desc.size[2] = n;
  desc.cellSize = 100;
  desc.maxBlocks = 1500;
  desc.dt = 1;
  desc.criterion = DCGRID_CRITERION_STATIC;
  if (edit) edit(desc);
  DCGridSimulation* sim = nullptr;
  check(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim));
  waitReady(gpu, sim);
  return sim;
}

/** Mean absolute central-difference divergence (per cell) of a sampled velocity field of n³ texels. */
double meanDivergence(const std::vector<float>& v, uint32_t n) {
  auto at = [&](uint32_t x, uint32_t y, uint32_t z, int c) { return v[4 * ((size_t(z) * n + y) * n + x) + c]; };
  double sum = 0;
  for (uint32_t z = 1; z + 1 < n; z++)
    for (uint32_t y = 1; y + 1 < n; y++)
      for (uint32_t x = 1; x + 1 < n; x++)
        sum += std::abs(at(x + 1, y, z, 0) - at(x - 1, y, z, 0) + at(x, y + 1, z, 1) - at(x, y - 1, z, 1) +
                        at(x, y, z + 1, 2) - at(x, y, z - 1, 2)) * .5;
  return sum / std::pow(double(n - 2), 3);
}

void testSolver(const Device& gpu, DCGridGrid grid) {
  std::printf("Pressure solver (%s)\n", grid == DCGRID_GRID_ADAPTIVE ? "adaptive" : "uniform");
  DCGridSimulation* sim = smallSim(gpu, grid);
  // Upward acceleration in a ball: divergent until projected
  const uint32_t sn = 16, n = 32;
  const std::vector<float> lift = ball(sn, .2f, 5, 0);
  std::vector<float> push(size_t(4) * sn * sn * sn, 0);
  for (size_t i = 0; i < lift.size(); i++) push[4 * i + 1] = lift[i];
  DCGridHostVolume v{{sn, sn, sn}, 4, push.data()};
  check(dcgridSetSource(sim, 0, &v, nullptr));
  Texture vector = fieldTexture(gpu.ctx, n, WGPUTextureFormat_RGBA32Float);
  auto divergenceWith = [&](uint32_t smoothing, uint32_t coarse) {
    DCGridStepParams p{};
    dcgridGetStepParams(sim, &p);
    p.pressureSmoothing = smoothing;
    p.pressureCoarseSmoothing = coarse;
    check(dcgridSetStepParams(sim, &p));
    check(dcgridReset(sim));
    waitReady(gpu, sim);
    steps(gpu, sim, 3);
    return meanDivergence(sample(gpu, sim, DCGRID_FIELD_VELOCITY, vector, 4), n);
  };
  const double few = divergenceWith(1, 1), many = divergenceWith(40, 40);
  expect(std::isfinite(few) && std::isfinite(many), "divergence is finite");
  expect(many < few * .8, "more iterations leave less divergence (" + std::to_string(few) + " with 1, " +
                              std::to_string(many) + " with 40)");
  DCGridStepParams p{};
  dcgridGetStepParams(sim, &p);
  p.pressureSmoothing = 101;
  expect(dcgridSetStepParams(sim, &p) == DCGRID_ERROR_INVALID_ARGUMENT, "too many iterations are rejected");
  dcgridDestroy(sim);
}

double total(const std::vector<float>& v) {
  double s = 0;
  for (float x : v) s += x;
  return s;
}

void testDissipation(const Device& gpu, DCGridGrid grid) {
  std::printf("Density dissipation (%s)\n", grid == DCGRID_GRID_ADAPTIVE ? "adaptive" : "uniform");
  DCGridSimulation* sim = smallSim(gpu, grid);
  const uint32_t sn = 16, n = 32;
  const std::vector<float> rate = ball(sn, .2f, .01f, 0);
  DCGridHostVolume d{{sn, sn, sn}, 1, rate.data()};
  check(dcgridSetSource(sim, 0, &d, nullptr));
  Texture scalar = fieldTexture(gpu.ctx, n, WGPUTextureFormat_R32Float);
  // Totals after 20 and 30 steps under the constant source
  auto growth = [&](float dissipation) {
    DCGridStepParams p{};
    dcgridGetStepParams(sim, &p);
    p.densityDissipation = dissipation;
    check(dcgridSetStepParams(sim, &p));
    check(dcgridReset(sim));
    waitReady(gpu, sim);
    steps(gpu, sim, 20);
    const double a = total(sample(gpu, sim, DCGRID_FIELD_DENSITY, scalar, 1));
    steps(gpu, sim, 10);
    const double b = total(sample(gpu, sim, DCGRID_FIELD_DENSITY, scalar, 1));
    return std::pair{a, b};
  };
  const auto [a0, b0] = growth(0);
  expect(b0 > a0 * 1.2, "without dissipation the density keeps growing (" + std::to_string(a0) + " to " +
                            std::to_string(b0) + ")");
  const auto [a1, b1] = growth(.5f);
  expect(a1 > 0 && std::abs(b1 - a1) < .02 * a1,
         "with dissipation it settles (" + std::to_string(a1) + " to " + std::to_string(b1) + ")");
  DCGridStepParams p{};
  dcgridGetStepParams(sim, &p);
  p.densityDissipation = -1;
  expect(dcgridSetStepParams(sim, &p) == DCGRID_ERROR_INVALID_ARGUMENT, "negative dissipation is rejected");
  dcgridDestroy(sim);
}

/** Mean vorticity magnitude (1/s per texel spacing) of a sampled velocity field of n³ texels. */
double meanVorticity(const std::vector<float>& v, uint32_t n) {
  auto at = [&](uint32_t x, uint32_t y, uint32_t z, int c) { return v[4 * ((size_t(z) * n + y) * n + x) + c]; };
  double sum = 0;
  for (uint32_t z = 1; z + 1 < n; z++)
    for (uint32_t y = 1; y + 1 < n; y++)
      for (uint32_t x = 1; x + 1 < n; x++) {
        const double wx = (at(x, y + 1, z, 2) - at(x, y - 1, z, 2)) - (at(x, y, z + 1, 1) - at(x, y, z - 1, 1));
        const double wy = (at(x, y, z + 1, 0) - at(x, y, z - 1, 0)) - (at(x + 1, y, z, 2) - at(x - 1, y, z, 2));
        const double wz = (at(x + 1, y, z, 1) - at(x - 1, y, z, 1)) - (at(x, y + 1, z, 0) - at(x, y - 1, z, 0));
        sum += .5 * std::sqrt(wx * wx + wy * wy + wz * wz);
      }
  return sum / std::pow(double(n - 2), 3);
}

void testVorticityConfinement(const Device& gpu, DCGridGrid grid) {
  std::printf("Vorticity confinement (%s)\n", grid == DCGRID_GRID_ADAPTIVE ? "adaptive" : "uniform");
  // Wind past a ball
  DCGridSimulation* sim = smallSim(gpu, grid, 64, [](DCGridDesc& d) {
    d.faces[DCGRID_FACE_NEGATIVE_X] = {DCGRID_FACE_INFLOW, {20, 0, 0}, 0};
    d.faces[DCGRID_FACE_POSITIVE_X] = {DCGRID_FACE_OUTFLOW, {0, 0, 0}, 0};
  });
  const uint32_t sn = 16, n = 32;
  std::vector<float> sdf(size_t(sn) * sn * sn);
  for (uint32_t z = 0; z < sn; z++)
    for (uint32_t y = 0; y < sn; y++)
      for (uint32_t x = 0; x < sn; x++) {
        const float dx = float(x) / (sn - 1) - .5f, dy = float(y) / (sn - 1) - .5f, dz = float(z) / (sn - 1) - .5f;
        sdf[(size_t(z) * sn + y) * sn + x] = (std::sqrt(dx * dx + dy * dy + dz * dz) - .15f) * 6400;
      }
  DCGridHostVolume solid{{sn, sn, sn}, 1, sdf.data()};
  check(dcgridSetSolids(sim, &solid));
  Texture vector = fieldTexture(gpu.ctx, n, WGPUTextureFormat_RGBA32Float);
  auto vorticityWith = [&](float strength) {
    DCGridStepParams p{};
    dcgridGetStepParams(sim, &p);
    p.vorticityConfinement = strength;
    check(dcgridSetStepParams(sim, &p));
    check(dcgridReset(sim));
    waitReady(gpu, sim);
    steps(gpu, sim, 15);
    return meanVorticity(sample(gpu, sim, DCGRID_FIELD_VELOCITY, vector, 4), n);
  };
  const double off = vorticityWith(0), on = vorticityWith(20), again = vorticityWith(0);
  expect(std::isfinite(on) && on > off * 1.1,
         "confinement strengthens the swirls (" + std::to_string(off) + " without, " + std::to_string(on) + " with)");
  expect(again == off, "strength 0 reproduces the run without confinement");
  DCGridStepParams p{};
  dcgridGetStepParams(sim, &p);
  p.vorticityConfinement = -1;
  expect(dcgridSetStepParams(sim, &p) == DCGRID_ERROR_INVALID_ARGUMENT, "negative confinement is rejected");
  dcgridDestroy(sim);
}

void testScalars(const Device& gpu, DCGridGrid grid) {
  std::printf("Extra scalar fields (%s)\n", grid == DCGRID_GRID_ADAPTIVE ? "adaptive" : "uniform");
  DCGridSimulation* sim = smallSim(gpu, grid, 64, [](DCGridDesc& d) {
    d.scalarCount = 2;
    d.faces[DCGRID_FACE_POSITIVE_Y] = {DCGRID_FACE_INFLOW, {0, -100, 0}, 0, {0, .5f}};
    d.faces[DCGRID_FACE_NEGATIVE_Y] = {DCGRID_FACE_OUTFLOW, {0, 0, 0}, 0};
  });
  // Scalar 0 from a source on the left, scalar 1 from one on the right
  const std::vector<float> one(8, 1);
  DCGridHostVolume v{{2, 2, 2}, 1, one.data()};
  const DCGridPlacement left = box(1600, 3200, 3200, 1200), right = box(4800, 3200, 3200, 1200);
  check(dcgridSetSource(sim, 0, &v, &left));
  check(dcgridSetSource(sim, 1, &v, &right));
  check(dcgridSetSourceField(sim, 0, 1));
  check(dcgridSetSourceField(sim, 1, 2));
  steps(gpu, sim, 3);
  const uint32_t n = 32;
  Texture scalar = fieldTexture(gpu.ctx, n, WGPUTextureFormat_R32Float);
  const auto a = sample(gpu, sim, DCGridField(DCGRID_FIELD_SCALAR_0), scalar, 1);
  const auto b = sample(gpu, sim, DCGridField(DCGRID_FIELD_SCALAR_0 + 1), scalar, 1);
  const auto rho = sample(gpu, sim, DCGRID_FIELD_DENSITY, scalar, 1);
  auto at = [&](const std::vector<float>& f, float x, float y, float z) {
    return f[(size_t(z / 6400 * n) * n + size_t(y / 6400 * n)) * n + size_t(x / 6400 * n)];
  };
  expect(at(a, 1600, 3200, 3200) > .5f && at(a, 4800, 3200, 3200) == 0, "scalar 0 comes from the left source only");
  expect(at(b, 4800, 3200, 3200) > .5f && at(b, 1600, 3200, 3200) < .01f, "scalar 1 comes from the right source");
  expect(total(rho) == 0, "the density stays empty");
  expect(at(b, 3200, 6300, 3200) > .2f && at(a, 3200, 6300, 3200) == 0,
         "the inflow face brings in its scalar 1 (" + std::to_string(at(b, 3200, 6300, 3200)) + ")");

  // Dissipation per field
  DCGridStepParams p{};
  dcgridGetStepParams(sim, &p);
  p.scalars[0].dissipation = 2;
  check(dcgridSetStepParams(sim, &p));
  const double before = total(a);
  check(dcgridSetSource(sim, 0, nullptr, nullptr));
  steps(gpu, sim, 2);
  expect(total(sample(gpu, sim, DCGridField(DCGRID_FIELD_SCALAR_0), scalar, 1)) < before * .05,
         "scalar 0 fades with its dissipation");

  expect(dcgridSetSourceField(sim, 1, 3) == DCGRID_ERROR_INVALID_ARGUMENT, "a source field beyond the scalars is rejected");
  expect(dcgridSampleFieldWebGPU(sim, DCGridField(DCGRID_FIELD_SCALAR_0 + 2), scalar.texture) == DCGRID_ERROR_INVALID_ARGUMENT,
         "sampling a scalar beyond the count is rejected");
  dcgridDestroy(sim);
  DCGridDesc desc;
  dcgridDescDefaults(&desc);
  desc.scalarCount = DCGRID_MAX_SCALARS + 1;
  expect(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim) == DCGRID_ERROR_INVALID_ARGUMENT,
         "too many scalar fields are rejected");
}

void testBuoyancy(const Device& gpu, DCGridGrid grid) {
  std::printf("Buoyancy (%s)\n", grid == DCGRID_GRID_ADAPTIVE ? "adaptive" : "uniform");
  DCGridSimulation* sim = smallSim(gpu, grid, 64, [](DCGridDesc& d) { d.scalarCount = 1; });
  const uint32_t n = 32;
  Texture scalar = fieldTexture(gpu.ctx, n, WGPUTextureFormat_R32Float);
  Texture vector = fieldTexture(gpu.ctx, n, WGPUTextureFormat_RGBA32Float);
  // Vertical velocity just above the source, and the height of the field's centroid in texels
  auto rise = [&](DCGridField field) {
    const auto v = sample(gpu, sim, DCGRID_FIELD_VELOCITY, vector, 4);
    const auto f = sample(gpu, sim, field, scalar, 1);
    double mass = 0, height = 0;
    for (size_t i = 0; i < f.size(); i++) {
      mass += f[i];
      height += f[i] * double((i / n) % n);
    }
    const double above = v[4 * ((size_t(n / 2) * n + 10) * n + n / 2) + 1];
    return std::pair{above, mass > 0 ? height / mass : 0.};
  };
  auto run = [&](float densityBuoyancy, float heatBuoyancy) {
    DCGridStepParams p{};
    dcgridGetStepParams(sim, &p);
    p.densityBuoyancy = densityBuoyancy;
    p.scalars[0].buoyancy = heatBuoyancy;
    check(dcgridSetStepParams(sim, &p));
    check(dcgridReset(sim));
    waitReady(gpu, sim);
    steps(gpu, sim, 12);
  };
  // A heat source alone (10 K/s into scalar field 0) low in the domain
  const std::vector<float> heat(8, 10);
  DCGridHostVolume v{{2, 2, 2}, 1, heat.data()};
  const DCGridPlacement low = box(3200, 1200, 3200, 1200);
  check(dcgridSetSource(sim, 0, &v, &low));
  check(dcgridSetSourceField(sim, 0, 1));
  run(0, 0);
  const auto [still, stay] = rise(DCGridField(DCGRID_FIELD_SCALAR_0));
  expect(std::abs(still) < 1e-6, "without buoyancy the heat does not move the air");
  run(0, .2f);
  const auto [up, height] = rise(DCGridField(DCGRID_FIELD_SCALAR_0));
  expect(up > 1 && height > stay + .5, "a heat source alone makes a rising plume (v.y " + std::to_string(up) +
                                         " m/s above it; heat centroid at texel " + std::to_string(height) +
                                         ", " + std::to_string(stay) + " without buoyancy)");
  // Heavy smoke sinks
  check(dcgridSetSourceField(sim, 0, 0));
  run(-.2f, 0);
  const auto [down, rho] = rise(DCGRID_FIELD_DENSITY);
  expect(rho < stay - .5, "density with negative buoyancy sinks (centroid at texel " + std::to_string(rho) + ")");
  DCGridStepParams p{};
  dcgridGetStepParams(sim, &p);
  p.densityBuoyancy = NAN;
  expect(dcgridSetStepParams(sim, &p) == DCGRID_ERROR_INVALID_ARGUMENT, "non-finite buoyancy is rejected");
  dcgridDestroy(sim);
}

void testAdvection(const Device& gpu, DCGridGrid grid) {
  std::printf("Advection schemes (%s)\n", grid == DCGRID_GRID_ADAPTIVE ? "adaptive" : "uniform");
  // A steady wind along +x (free-slip sides)
  DCGridSimulation* sim = smallSim(gpu, grid, 64, [](DCGridDesc& d) {
    d.scalarCount = 1;
    d.faces[DCGRID_FACE_NEGATIVE_X] = {DCGRID_FACE_INFLOW, {50, 0, 0}, 0};
    d.faces[DCGRID_FACE_POSITIVE_X] = {DCGRID_FACE_OUTFLOW, {0, 0, 0}, 0};
    for (int f = 2; f < 6; f++) d.faces[f].type = DCGRID_FACE_FREE_SLIP;
  });
  const uint32_t n = 32, sn = 16;
  Texture scalar = fieldTexture(gpu.ctx, n, WGPUTextureFormat_R32Float);
  const std::vector<float> puff = ball(sn, .45f, 1, 0);
  DCGridHostVolume v{{sn, sn, sn}, 1, puff.data()};
  const DCGridPlacement at = box(2000, 3200, 3200, 1600);
  // A puff of density and of scalar 0, carried 10 cells downwind: its peak and Σρ²/Σρ (sharpness)
  auto carry = [&](DCGridAdvection scheme) {
    DCGridStepParams p{};
    dcgridGetStepParams(sim, &p);
    p.advection = scheme;
    check(dcgridSetStepParams(sim, &p));
    check(dcgridReset(sim));
    waitReady(gpu, sim);
    check(dcgridSetSource(sim, 0, &v, &at));
    check(dcgridSetSource(sim, 1, &v, &at));
    check(dcgridSetSourceField(sim, 1, 1));
    steps(gpu, sim, 1);
    check(dcgridSetSource(sim, 0, nullptr, nullptr));
    check(dcgridSetSource(sim, 1, nullptr, nullptr));
    steps(gpu, sim, 20);
    std::array<double, 4> r{};
    for (int f = 0; f < 2; f++) {
      const auto rho = sample(gpu, sim, f ? DCGridField(DCGRID_FIELD_SCALAR_0) : DCGRID_FIELD_DENSITY, scalar, 1);
      double sum = 0, sq = 0, peak = 0;
      for (float x : rho) sum += x, sq += double(x) * x, peak = std::max(peak, double(x));
      r[2 * f] = peak;
      r[2 * f + 1] = sum > 0 && std::isfinite(sq) ? sq / sum : 0;
    }
    return r;
  };
  const auto semi = carry(DCGRID_ADVECTION_SEMI_LAGRANGIAN), mac = carry(DCGRID_ADVECTION_MACCORMACK);
  expect(mac[1] > semi[1] * 1.1 && mac[0] <= 1.001,
         "MacCormack keeps the density sharper (Σρ²/Σρ " + std::to_string(semi[1]) + " semi-Lagrangian, " +
             std::to_string(mac[1]) + " MacCormack; peak " + std::to_string(mac[0]) + ")");
  expect(mac[3] > semi[3] * 1.1, "and the scalar field (" + std::to_string(semi[3]) + ", " + std::to_string(mac[3]) + ")");
  const auto again = carry(DCGRID_ADVECTION_SEMI_LAGRANGIAN);
  expect(again == semi, "switching back reproduces the semi-Lagrangian run");
  DCGridStepParams p{};
  dcgridGetStepParams(sim, &p);
  p.advection = DCGridAdvection(2);
  expect(dcgridSetStepParams(sim, &p) == DCGRID_ERROR_INVALID_ARGUMENT, "unknown schemes are rejected");
  dcgridDestroy(sim);
}

void testUserCode(const Device& gpu, DCGridGrid grid) {
  std::printf("WGSL hooks (%s)\n", grid == DCGRID_GRID_ADAPTIVE ? "adaptive" : "uniform");
  // A swirl about the domain's vertical axis, scaled by user parameter 0; refinement in the -x half
  const char* code = R"(
    // fn userForce( in a comment does not count
    fn center() -> vec3f { return .5 * vec3f(f32(params.gx), f32(params.gy), f32(params.gz)) * params.dx; }
    fn userForce(p: vec3f, v: vec3f, density: f32) -> vec3f {
      let r = p - center();
      return userParam(0u) * vec3f(-r.z, 0.0, r.x) / 3200.0;
    }
    fn userScore(p: vec3f, v: vec3f, density: f32) -> f32 { return select(0.0, 1.0, p.x < center().x); }
  )";
  DCGridSimulation* sim = smallSim(gpu, grid, 64, [&](DCGridDesc& d) {
    d.userCode = code;
    d.criterion = DCGRID_CRITERION_USER;
  });
  const uint32_t n = 32;
  Texture vector = fieldTexture(gpu.ctx, n, WGPUTextureFormat_RGBA32Float);
  auto swirl = [&](float strength) {
    DCGridStepParams p{};
    dcgridGetStepParams(sim, &p);
    p.userParams[0] = strength;
    check(dcgridSetStepParams(sim, &p));
    check(dcgridReset(sim));
    waitReady(gpu, sim);
    steps(gpu, sim, 4);
    const auto v = sample(gpu, sim, DCGRID_FIELD_VELOCITY, vector, 4);
    // v.z at +x of the axis, v.x at +z of it
    return std::pair{v[4 * ((size_t(n / 2) * n + n / 2) * n + 24) + 2], v[4 * ((size_t(24) * n + n / 2) * n + n / 2)]};
  };
  const auto [vz, vx] = swirl(2);
  expect(vz > 1 && vx < -1, "userForce swirls the air (v.z " + std::to_string(vz) + ", v.x " + std::to_string(vx) + " m/s)");
  const auto [still, still2] = swirl(0);
  expect(still == 0 && still2 == 0, "user parameter 0 turns it off");
  if (grid == DCGRID_GRID_ADAPTIVE) {
    steps(gpu, sim, 20);
    Texture scalar = fieldTexture(gpu.ctx, n, WGPUTextureFormat_R32Float);
    const auto size = sample(gpu, sim, DCGRID_FIELD_CELL_SIZE, scalar, 1);
    double left = 0, right = 0;
    for (size_t i = 0; i < size.size(); i++) (i % n < n / 2 ? left : right) += size[i];
    expect(left < right, "userScore refines the -x half (mean cell size " + std::to_string(2 * left / size.size()) +
                             " there, " + std::to_string(2 * right / size.size()) + " in the +x half)");
  }
  dcgridDestroy(sim);

  DCGridDesc desc;
  dcgridDescDefaults(&desc);
  desc.grid = grid;
  desc.criterion = DCGRID_CRITERION_USER;
  desc.userCode = "fn userForce(p: vec3f, v: vec3f, density: f32) -> vec3f { return v; }";
  expect(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim) == DCGRID_ERROR_INVALID_ARGUMENT,
         std::string("the user criterion without userScore is rejected: ") + dcgridGetLastError());
  desc.criterion = DCGRID_CRITERION_VORTICITY;
  desc.userCode = "fn userForce(p: vec3f) -> vec3f { return nope; }";
  check(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim));
  DCGridResult status = DCGRID_ERROR_NOT_READY;
  waitUntil(gpu.ctx, [&] {
    dcgridPoll(sim);
    status = dcgridGetStatus(sim);
    return status != DCGRID_ERROR_NOT_READY;
  });
  const std::string error = dcgridGetLastError();
  expect(status == DCGRID_ERROR_DEVICE && error.find("nope") != std::string::npos,
         "a compile error stops the simulation with the shader log");
  dcgridDestroy(sim);
}

void testRefinementScores(const Device& gpu) {
  std::printf("Refinement scores\n");
  DCGridSimulation* sim = smallSim(gpu, DCGRID_GRID_ADAPTIVE, 64, [](DCGridDesc& d) { d.criterion = DCGRID_CRITERION_DENSITY; });
  const uint32_t n = 32;
  // One step at a time: the grid adapts from score readbacks that arrive between steps
  auto adapt = [&](int count) {
    for (int i = 0; i < count; i++) steps(gpu, sim, 1);
  };
  Texture scalar = fieldTexture(gpu.ctx, n, WGPUTextureFormat_R32Float);
  auto sizeAt = [&](const std::vector<float>& f, float x, float y, float z) {
    return f[(size_t(z * n) * n + size_t(y * n)) * n + size_t(x * n)];
  };
  // Smoke in one corner (density criterion), a focus point (a camera, say) in another
  const std::vector<float> rate(8, .05f);
  DCGridHostVolume v{{2, 2, 2}, 1, rate.data()};
  const DCGridPlacement corner = box(1200, 1200, 1200, 1200);
  check(dcgridSetSource(sim, 0, &v, &corner));
  DCGridStepParams p{};
  dcgridGetStepParams(sim, &p);
  p.criterionWeights[DCGRID_CRITERION_STATIC] = 1;
  p.criterionWeights[DCGRID_CRITERION_DENSITY] = .01f;
  p.focusCount = 1;
  const float camera[4] = {.8f, .8f, .8f, 0};
  std::copy(camera, camera + 4, p.focusPoints[0]);
  check(dcgridSetStepParams(sim, &p));
  adapt(30);
  auto size = sample(gpu, sim, DCGRID_FIELD_CELL_SIZE, scalar, 1);
  expect(sizeAt(size, .19f, .19f, .19f) == 1 && sizeAt(size, .8f, .8f, .8f) == 1 && sizeAt(size, .8f, .2f, .8f) > 1,
         "the smoke and the focus point are refined at once (cell sizes " + std::to_string(sizeAt(size, .19f, .19f, .19f)) +
             ", " + std::to_string(sizeAt(size, .8f, .8f, .8f)) + "; elsewhere " + std::to_string(sizeAt(size, .8f, .2f, .8f)) + ")");
  // The focus moves; the refinement follows it while the smoke keeps its own
  p.focusPoints[0][1] = .2f;
  check(dcgridSetStepParams(sim, &p));
  adapt(30);
  size = sample(gpu, sim, DCGRID_FIELD_CELL_SIZE, scalar, 1);
  expect(sizeAt(size, .8f, .2f, .8f) == 1 && sizeAt(size, .8f, .8f, .8f) > 1 && sizeAt(size, .19f, .19f, .19f) == 1,
         "moving the focus point moves the refinement");

  // A score volume in a third place, next to the density criterion alone
  std::fill(p.criterionWeights, p.criterionWeights + DCGRID_CRITERION_COUNT, 0.f);
  p.focusCount = 0;
  check(dcgridSetStepParams(sim, &p));
  const std::vector<float> score(8, 100);
  DCGridHostVolume s{{2, 2, 2}, 1, score.data()};
  const DCGridPlacement region = box(1200, 5000, 5000, 1600);
  check(dcgridSetSource(sim, 1, &s, &region));
  check(dcgridSetSourceField(sim, 1, DCGRID_SOURCE_FIELD_SCORE));
  adapt(30);
  size = sample(gpu, sim, DCGRID_FIELD_CELL_SIZE, scalar, 1);
  const auto rho = sample(gpu, sim, DCGRID_FIELD_DENSITY, scalar, 1);
  expect(sizeAt(size, .19f, .78f, .78f) == 1 && sizeAt(size, .19f, .19f, .19f) == 1,
         "a score volume refines its region next to the smoke");
  expect(sizeAt(rho, .19f, .78f, .78f) == 0, "and adds nothing to the fluid");
  p.focusCount = DCGRID_MAX_FOCUS_POINTS + 1;
  expect(dcgridSetStepParams(sim, &p) == DCGRID_ERROR_INVALID_ARGUMENT, "too many focus points are rejected");
  dcgridDestroy(sim);
}

void testLimits(const Device& gpu) {
  std::printf("Limits\n");
  DCGridDesc desc;
  dcgridDescDefaults(&desc);
  desc.size[0] = 100, desc.size[1] = 60, desc.size[2] = 100;
  desc.cellSize = 100;
  DCGridLimits l;
  check(dcgridQueryLimitsWebGPU(gpu.device, &desc, &l));
  expect(l.levels == 3 && l.maxLevels == 4, "100×60×100 gets 3 of the 4 levels its smallest size allows");
  expect(l.paddedSize[0] == 104 && l.paddedSize[1] == 64 && l.paddedSize[2] == 104, "padding to 104×64×104 gets them");
  desc.maxBlocks = 4000;
  DCGridSimulation* sim = nullptr;
  check(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim));
  waitReady(gpu, sim);
  DCGridStats stats;
  dcgridGetStats(sim, &stats);
  expect(stats.levels == l.levels, "the simulation has the levels the query reported");
  dcgridDestroy(sim);
  std::copy(l.paddedSize, l.paddedSize + 3, desc.size);
  DCGridLimits padded;
  check(dcgridQueryLimitsWebGPU(gpu.device, &desc, &padded));
  expect(padded.levels == l.maxLevels, "the padded size gets the levels");

  WGPULimits deviceLimits = WGPU_LIMITS_INIT;
  wgpuDeviceGetLimits(gpu.device, &deviceLimits);
  const uint64_t bufferLimit = std::min(deviceLimits.maxStorageBufferBindingSize, deviceLimits.maxBufferSize);
  expect(l.maxBlocks > 0 && uint64_t(l.maxBlocks) * 64 * 8 * 4 <= bufferLimit &&
             uint64_t(l.maxBlocks + 1) * 64 * 8 * 4 > bufferLimit,
         "maxBlocks fills the largest storage buffer (" + std::to_string(l.maxBlocks) + " blocks of 2 KiB in " +
             std::to_string(bufferLimit) + " bytes)");
  expect(l.minBlocks == 7 * 4 * 7, "minBlocks covers the coarsest level");
  expect(l.maxCells == bufferLimit / 12, "maxCells fills it with the uniform grid's velocity");
  desc.size[1] = 2;
  expect(dcgridQueryLimitsWebGPU(gpu.device, &desc, &l) == DCGRID_ERROR_INVALID_ARGUMENT, "too small a size is rejected");
}

/** Interpolated output stays continuous where the adaptive grid changes level (no seams at block edges). */
void testLevelSeams(const Device& gpu) {
  std::printf("Interpolation across levels\n");
  DCGridDesc desc;
  dcgridDescDefaults(&desc);
  desc.size[0] = desc.size[1] = desc.size[2] = 64;
  desc.cellSize = 1;
  // Finest cells only around the focus at the center: the levels change along the x axis
  desc.criterion = DCGRID_CRITERION_STATIC;
  desc.maxBlocks = 700;
  DCGridSimulation* sim = nullptr;
  check(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim));
  waitReady(gpu, sim);
  // A density ramp along x: 0 at x = 0, 1 at the far side
  const float ramp[8] = {0, 1, 0, 1, 0, 1, 0, 1};
  const DCGridHostVolume density{{2, 2, 2}, 1, ramp};
  check(dcgridSetFields(sim, &density, nullptr));
  waitReady(gpu, sim);
  const uint32_t n = 256;
  struct Read {
    bool done = false;
    std::vector<float> data;
  } r;
  auto readRow = [&](DCGridField field) {
    r = Read{};
    const uint32_t size[3] = {n, 9, 9};
    check(dcgridReadField(
        sim, field, size,
        [](DCGridResult, const DCGridHostVolume* v, void* u) {
          auto& rr = *static_cast<Read*>(u);
          rr.done = true;
          if (v) rr.data.assign(v->data, v->data + size_t(v->size[0]) * v->size[1] * v->size[2]);
        },
        &r));
    waitUntil(gpu.ctx, [&] {
      dcgridPoll(sim);
      return r.done;
    });
    return r.data;
  };
  const std::vector<float> cells = readRow(DCGRID_FIELD_CELL_SIZE), rho = readRow(DCGRID_FIELD_DENSITY);
  // The middle row (y and z at the center), away from the domain's ends
  const size_t row = (size_t(4) * 9 + 4) * n;
  float minSize = 1e9f, maxSize = 0, worst = 0;
  for (uint32_t x = 8; x + 8 < n; x++) {
    minSize = std::min(minSize, cells[row + x]);
    maxSize = std::max(maxSize, cells[row + x]);
    // A linear ramp has equal steps; compare each with the expected 1 / n
    worst = std::max(worst, std::abs(rho[row + x + 1] - rho[row + x] - 1.f / n) * n);
  }
  expect(maxSize > minSize, "the row crosses levels (cells of " + std::to_string(minSize) + " to " + std::to_string(maxSize) + ")");
  expect(worst < 0.5f, "the density ramp stays smooth across them (worst step off by " + std::to_string(worst) + " of the slope)");
  dcgridDestroy(sim);
}

/** Two domains in one image: the nearer smoke in front, and each shadowing the other from the sun. */
void testRenderMulti(const Device& gpu) {
  std::printf("Several simulations in one image\n");
  // Two 32 m cubes, each holding a ball of smoke at rest
  auto create = [&](float smoke) {
    DCGridDesc desc;
    dcgridDescDefaults(&desc);
    desc.grid = DCGRID_GRID_UNIFORM;
    desc.size[0] = desc.size[1] = desc.size[2] = 32;
    desc.cellSize = 1;
    desc.dt = .1f;
    DCGridSimulation* sim = nullptr;
    check(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim));
    waitReady(gpu, sim);
    const uint32_t m = 33;
    std::vector<float> rho = ball(m, .3f, smoke, 0);
    const DCGridHostVolume density{{m, m, m}, 1, rho.data()};
    check(dcgridSetFields(sim, &density, nullptr));
    waitReady(gpu, sim);
    DCGridRenderer* renderer = nullptr;
    check(dcgridRendererCreate(sim, &renderer));
    waitUntil(gpu.ctx, [&] {
      dcgridPoll(sim);
      return dcgridRendererIsReady(renderer) != 0;
    });
    return std::make_pair(sim, renderer);
  };
  auto [a, ra] = create(1);
  auto [b, rb] = create(1);
  const uint32_t W = 64, H = 64;
  Texture target(gpu.ctx, WGPUTextureDimension_2D, WGPUTextureFormat_RGBA8Unorm, {W, H, 1},
                 WGPUTextureUsage_StorageBinding | WGPUTextureUsage_CopySrc);
  DCGridRenderSettings sa, sb;
  dcgridRenderSettingsDefaults(&sa);
  sa.solids = 0;
  sa.ambient = 1;
  sa.smokeColor[0] = 1, sa.smokeColor[1] = sa.smokeColor[2] = 0;
  sb = sa;
  sb.smokeColor[0] = 0, sb.smokeColor[2] = 1;
  // Looking along +z at the domains' centers; B overlaps A and lies 20 m further back
  DCGridCamera camera{};
  const float eye[3] = {16, 16, -60}, right[3] = {1, 0, 0}, up[3] = {0, 1, 0}, forward[3] = {0, 0, 1}, sun[3] = {0, 1, 0};
  std::copy(eye, eye + 3, camera.eye);
  std::copy(right, right + 3, camera.right);
  std::copy(up, up + 3, camera.up);
  std::copy(forward, forward + 3, camera.forward);
  std::copy(sun, sun + 3, camera.sunDirection);
  camera.fovScale = .3f;
  auto center = [&](float bz) {
    sb.domainPosition[2] = bz;
    sa.domainPosition[2] = 0;
    const DCGridRenderLayer layers[2] = {{ra, &sa}, {rb, &sb}};
    DCGridRenderTargets targets{};
    targets.color = target.texture;
    check(dcgridRenderMulti(layers, 2, &camera, &targets, 0));
    dcgridFlush(a);
    const std::vector<uint8_t> px = readTexture(gpu.ctx, target);
    const size_t i = 4 * (size_t(H / 2) * W + W / 2);
    return std::array<int, 4>{px[i], px[i + 1], px[i + 2], px[i + 3]};
  };
  const auto front = center(20), behind = center(-20);
  expect(front[0] > front[2] && front[3] > 200,
         "the nearer domain's smoke is in front (rgba " + std::to_string(front[0]) + ", " + std::to_string(front[2]) + ", " +
             std::to_string(front[3]) + ")");
  expect(behind[2] > behind[0], "and the other way around (" + std::to_string(behind[0]) + ", " + std::to_string(behind[2]) + ")");

  // Shadows: with no ambient light, B straight above A darkens A's smoke (thin, so that A is lit)
  auto [thinA, rta] = create(.03f);
  auto [thinB, rtb] = create(.03f);
  sa.ambient = sb.ambient = 0;
  sa.smokeColor[0] = sa.smokeColor[1] = sa.smokeColor[2] = 1;
  sb.smokeColor[0] = sb.smokeColor[1] = sb.smokeColor[2] = 1;
  sa.lightResolution = sb.lightResolution = 32;
  auto litA = [&](float bx) {
    sb.domainPosition[0] = bx;
    sb.domainPosition[1] = 32;
    sb.domainPosition[2] = 0;
    const DCGridRenderLayer layers[2] = {{rta, &sa}, {rtb, &sb}};
    DCGridRenderTargets targets{};
    targets.color = target.texture;
    check(dcgridRenderMulti(layers, 2, &camera, &targets, 0));
    dcgridFlush(thinA);
    const std::vector<uint8_t> px = readTexture(gpu.ctx, target);
    // A's ball sits at the image center; B is right above it, or above and far to the side
    const size_t i = 4 * (size_t(H / 2) * W + W / 2);
    return int(px[i]);
  };
  const int open = litA(500), shaded = litA(0);
  expect(shaded < open * 3 / 4, "the domain above shadows the one below (" + std::to_string(open) + " to " + std::to_string(shaded) + ")");

  // One layer matches a plain render
  sa.ambient = .3f;
  sa.domainPosition[2] = 0;
  const DCGridRenderLayer one[1] = {{ra, &sa}};
  DCGridRenderTargets targets{};
  targets.color = target.texture;
  check(dcgridRenderMulti(one, 1, &camera, &targets, 4));
  dcgridFlush(a);
  const std::vector<uint8_t> multi = readTexture(gpu.ctx, target);
  check(dcgridRender(ra, &camera, &sa, target.texture));
  dcgridFlush(a);
  const std::vector<uint8_t> plain = readTexture(gpu.ctx, target);
  double diff = 0;
  for (size_t i = 0; i < multi.size(); i++) diff += std::abs(int(multi[i]) - int(plain[i]));
  diff /= multi.size();
  expect(diff < 2, "one layer renders as a plain render does (mean difference " + std::to_string(diff) + "/255)");
  const DCGridRenderLayer twice[2] = {{ra, &sa}, {ra, &sa}};
  expect(dcgridRenderMulti(twice, 2, &camera, &targets, 0) == DCGRID_ERROR_INVALID_ARGUMENT, "a simulation twice is rejected");
  dcgridRendererDestroy(rta);
  dcgridRendererDestroy(rtb);
  dcgridDestroy(thinA);
  dcgridDestroy(thinB);
  dcgridRendererDestroy(ra);
  dcgridRendererDestroy(rb);
  dcgridDestroy(a);
  dcgridDestroy(b);
}

/** A run restored from a checkpoint continues as the uninterrupted run; initial fields. */
void testCheckpoint(const Device& gpu, DCGridGrid grid) {
  std::printf("Checkpoints and initial fields (%s)\n", grid == DCGRID_GRID_ADAPTIVE ? "adaptive" : "uniform");
  DCGridDesc desc;
  DCGridSceneView view;
  dcgridDescDefaults(&desc);
  desc.grid = grid;
  desc.maxBlocks = 2000;
  check(dcgridSceneDescribe(1, 64, &desc, &view));  // open plume
  auto create = [&] {
    DCGridSimulation* sim = nullptr;
    check(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim));
    waitReady(gpu, sim);
    check(dcgridSceneApply(sim, 1));
    return sim;
  };
  const uint32_t n = 32;
  Texture scalar = fieldTexture(gpu.ctx, n, WGPUTextureFormat_R32Float);
  Texture vector = fieldTexture(gpu.ctx, n, WGPUTextureFormat_RGBA32Float);
  auto one = [&](DCGridSimulation* sim, int count) {
    for (int i = 0; i < count; i++) steps(gpu, sim, 1);
  };

  DCGridSimulation* a = create();
  one(a, 12);
  struct Saved {
    bool done = false;
    DCGridResult status = DCGRID_ERROR_NOT_READY;
    std::vector<uint8_t> bytes;
  } saved;
  check(dcgridSaveState(
      a,
      [](DCGridResult r, const void* data, uint64_t size, void* userdata) {
        auto& s = *static_cast<Saved*>(userdata);
        s.done = true;
        s.status = r;
        if (data) s.bytes.assign(static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + size);
      },
      &saved));
  waitUntil(gpu.ctx, [&] {
    dcgridPoll(a);
    return saved.done;
  });
  expect(saved.status == DCGRID_SUCCESS && saved.bytes.size() > 1000, "saves the state (" + std::to_string(saved.bytes.size()) + " bytes)");
  one(a, 12);
  DCGridStats statsA;
  dcgridGetStats(a, &statsA);
  const std::vector<float> densityA = sample(gpu, a, DCGRID_FIELD_DENSITY, scalar, 1);
  const std::vector<float> velocityA = sample(gpu, a, DCGRID_FIELD_VELOCITY, vector, 4);
  const std::vector<float> cellsA = sample(gpu, a, DCGRID_FIELD_CELL_SIZE, scalar, 1);

  DCGridSimulation* b = create();
  check(dcgridLoadState(b, saved.bytes.data(), saved.bytes.size()));
  waitReady(gpu, b);
  DCGridStats statsB;
  dcgridGetStats(b, &statsB);
  expect(statsB.steps == 12, "the step count is restored");
  one(b, 12);
  dcgridGetStats(b, &statsB);
  expect(sample(gpu, b, DCGRID_FIELD_DENSITY, scalar, 1) == densityA && sample(gpu, b, DCGRID_FIELD_VELOCITY, vector, 4) == velocityA,
         "a restored run continues as the uninterrupted one (density and velocity identical)");
  expect(sample(gpu, b, DCGRID_FIELD_CELL_SIZE, scalar, 1) == cellsA && statsB.blocks == statsA.blocks,
         "with the same adaptation");
  std::vector<uint8_t> corrupt = saved.bytes;
  corrupt.resize(corrupt.size() - 4);
  expect(dcgridLoadState(b, corrupt.data(), corrupt.size()) == DCGRID_ERROR_INVALID_ARGUMENT, "a truncated state is rejected");
  dcgridDestroy(b);
  DCGridDesc other = desc;
  other.size[0] = 32;
  DCGridSimulation* c = nullptr;
  check(dcgridCreateWebGPU(gpu.instance, gpu.device, &other, &c));
  waitReady(gpu, c);
  expect(dcgridLoadState(c, saved.bytes.data(), saved.bytes.size()) == DCGRID_ERROR_INVALID_ARGUMENT,
         std::string("another size is rejected: ") + dcgridGetLastError());
  dcgridDestroy(c);

  // Initial fields: a ball of smoke rising at 5 m/s, nothing else
  check(dcgridReset(a));
  waitReady(gpu, a);
  check(dcgridSetSources(a, nullptr, nullptr));
  const uint32_t m = 33;
  std::vector<float> rho = ball(m, .15f, 1, 0), vel(size_t(4) * m * m * m, 0.f);
  for (size_t i = 0; i < rho.size(); i++) vel[4 * i + 1] = 5 * rho[i];
  const DCGridHostVolume density{{m, m, m}, 1, rho.data()}, velocity{{m, m, m}, 4, vel.data()};
  check(dcgridSetFields(a, &density, &velocity));
  expect(grid == DCGRID_GRID_UNIFORM || !dcgridIsReady(a), "the adaptive grid adapts to the fields first");
  waitReady(gpu, a);
  const std::vector<float> d = sample(gpu, a, DCGRID_FIELD_DENSITY, scalar, 1), v = sample(gpu, a, DCGRID_FIELD_VELOCITY, vector, 4);
  const size_t center = (size_t(n / 2) * n + n / 2) * n + n / 2;
  expect(std::abs(d[center] - 1) < 1e-4f && d[0] == 0, "the density is set (" + std::to_string(d[center]) + " at the center)");
  expect(std::abs(v[4 * center + 1] - 5) < 1e-3f && v[1] == 0, "the velocity is set");
  if (grid == DCGRID_GRID_ADAPTIVE) {
    const std::vector<float> cells = sample(gpu, a, DCGRID_FIELD_CELL_SIZE, scalar, 1);
    expect(cells[center] == 1, "the grid refines to the finest cells in the ball (cell size " + std::to_string(cells[center]) + ")");
  }
  dcgridDestroy(a);
}

/** dcgridReadField returns what dcgridSampleFieldWebGPU writes, on both grids, and weather fields. */
void testReadField(const Device& gpu, DCGridGrid grid) {
  std::printf("Field readback (%s)\n", grid == DCGRID_GRID_ADAPTIVE ? "adaptive" : "uniform");
  DCGridDesc desc;
  dcgridDescDefaults(&desc);
  desc.grid = grid;
  desc.size[0] = desc.size[1] = desc.size[2] = 32;
  desc.cellSize = 100;
  desc.maxBlocks = 600;
  DCGridSimulation* sim = nullptr;
  check(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim));
  waitReady(gpu, sim);
  const uint32_t n = 16;
  std::vector<float> src = ball(n, .25f, .1f, 0);
  const DCGridHostVolume source{{n, n, n}, 1, src.data()};
  check(dcgridSetSources(sim, &source, nullptr));
  steps(gpu, sim, 3);
  struct Read {
    bool done = false;
    DCGridResult status = DCGRID_ERROR_NOT_READY;
    std::vector<float> data;
    uint32_t channels = 0;
  };
  auto read = [&](DCGridField field, uint32_t size) {
    Read r;
    const uint32_t s[3] = {size, size, size};
    check(dcgridReadField(
        sim, field, s,
        [](DCGridResult status, const DCGridHostVolume* v, void* userdata) {
          auto& r = *static_cast<Read*>(userdata);
          r.done = true;
          r.status = status;
          if (v) r.data.assign(v->data, v->data + size_t(v->channels) * v->size[0] * v->size[1] * v->size[2]), r.channels = v->channels;
        },
        &r));
    waitUntil(gpu.ctx, [&] {
      dcgridPoll(sim);
      return r.done;
    });
    return r;
  };
  const Read density = read(DCGRID_FIELD_DENSITY, n), velocity = read(DCGRID_FIELD_VELOCITY, n);
  Texture scalar = fieldTexture(gpu.ctx, n, WGPUTextureFormat_R32Float);
  expect(density.status == DCGRID_SUCCESS && density.channels == 1 && density.data == sample(gpu, sim, DCGRID_FIELD_DENSITY, scalar, 1),
         "the density read back equals the sampled texture");
  expect(velocity.channels == 4 && velocity.data.size() == 4 * n * n * n, "the velocity has 4 channels");
  const uint32_t s[3] = {8, 8, 8};
  auto ignore = [](DCGridResult, const DCGridHostVolume*, void*) {};
  expect(dcgridReadField(sim, DCGRID_FIELD_TEMPERATURE, s, ignore, nullptr) == DCGRID_ERROR_INVALID_ARGUMENT,
         "weather fields need the weather extension");
  bool failed = false;
  check(dcgridReadField(
      sim, DCGRID_FIELD_DENSITY, s, [](DCGridResult r, const DCGridHostVolume* v, void* f) { *static_cast<bool*>(f) = r != DCGRID_SUCCESS && !v; },
      &failed));
  dcgridDestroy(sim);
  expect(failed, "destroying the simulation fails a pending read");
}

/** The adaptive grid, the weather extension and the render module on a device with WebGPU's default limits. */
void testDefaultLimits() {
  std::printf("Default limits\n");
  Device gpu;
  gpu.create(nullptr, true);
  WGPULimits deviceLimits = WGPU_LIMITS_INIT;
  wgpuDeviceGetLimits(gpu.device, &deviceLimits);
  expect(deviceLimits.maxStorageBuffersPerShaderStage == 8, "the device allows 8 storage buffers per stage");
  DCGridDesc desc;
  DCGridSceneView view;
  dcgridDescDefaults(&desc);
  for (uint32_t scene = 0; scene < dcgridSceneCount(); scene++) {
    if (std::string(dcgridSceneName(scene)) != "Wildfire") continue;
    check(dcgridSceneDescribe(scene, 64, &desc, &view));
    desc.maxBlocks = 3000;
    DCGridSimulation* sim = nullptr;
    check(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim));
    waitReady(gpu, sim);
    check(dcgridSceneApply(sim, scene));
    DCGridRenderer* renderer = nullptr;
    check(dcgridRendererCreate(sim, &renderer));
    steps(gpu, sim, 3);
    waitUntil(gpu.ctx, [&] {
      dcgridPoll(sim);
      return dcgridRendererIsReady(renderer) != 0;
    });
    Texture target(gpu.ctx, WGPUTextureDimension_2D, WGPUTextureFormat_RGBA8Unorm, {64, 64, 1},
                   WGPUTextureUsage_StorageBinding);
    const DCGridCamera camera = cameraState(frameScene(view));
    DCGridRenderSettings settings;
    dcgridRenderSettingsDefaults(&settings);
    check(dcgridRender(renderer, &camera, &settings, target.texture));
    expect(dcgridGetStatus(sim) == DCGRID_SUCCESS, "a weather scene steps and renders with 8 storage buffers");
    dcgridRendererDestroy(renderer);
    dcgridDestroy(sim);
  }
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
  DCGridWeatherDesc weather;
  dcgridWeatherDescDefaults(&weather);
  desc.nextInChain = &weather.chain;
  expect(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim) == DCGRID_ERROR_INVALID_ARGUMENT,
         std::string("weather on the uniform grid is rejected: ") + dcgridGetLastError());
  DCGridChainedStruct unknown{nullptr, DCGridSType(99)};
  desc.grid = DCGRID_GRID_ADAPTIVE;
  desc.nextInChain = &unknown;
  expect(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim) == DCGRID_ERROR_INVALID_ARGUMENT,
         std::string("an unknown chained struct is rejected: ") + dcgridGetLastError());
  DCGridWeatherDesc twice = weather;
  weather.chain.next = &twice.chain;
  desc.nextInChain = &weather.chain;
  expect(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim) == DCGRID_ERROR_INVALID_ARGUMENT,
         std::string("a struct chained twice is rejected: ") + dcgridGetLastError());
  dcgridDescDefaults(&desc);
  desc.maxBlocks = 0;
  expect(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim) == DCGRID_ERROR_INVALID_ARGUMENT,
         std::string("too few blocks are rejected: ") + dcgridGetLastError());
  dcgridDescDefaults(&desc);
  check(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim));
  dcgridDestroy(sim);
  expect(true, "destroying a simulation that is still building");
}

/** Signed distance volumes from meshes: a 100k-triangle sphere in time, and a torus against its formula. */
void testMeshToSdf() {
  std::printf("Meshes to signed distance volumes\n");
  // A torus (R 1, r 0.4) or a sphere (radius 1) as a grid of quads: u around, v along
  auto surface = [](int nu, int nv, bool torus, std::vector<float>& pos, std::vector<uint32_t>& idx) {
    const float pi = 3.14159265f;
    for (int i = 0; i < nu; i++)
      for (int j = 0; j <= nv; j++) {
        const float u = 2 * pi * i / nu, v = torus ? 2 * pi * j / nv : pi * j / nv;
        if (torus) pos.insert(pos.end(), {(1 + .4f * std::cos(v)) * std::cos(u), .4f * std::sin(v), (1 + .4f * std::cos(v)) * std::sin(u)});
        else pos.insert(pos.end(), {std::sin(v) * std::cos(u), std::cos(v), std::sin(v) * std::sin(u)});
      }
    for (int i = 0; i < nu; i++)
      for (int j = 0; j < nv; j++) {
        const uint32_t a = i * (nv + 1) + j, b = ((i + 1) % nu) * (nv + 1) + j;
        idx.insert(idx.end(), {a, b, a + 1, b, b + 1, a + 1});
      }
  };
  {
    std::vector<float> pos;
    std::vector<uint32_t> idx;
    surface(256, 200, false, pos, idx);
    const DCGridMesh mesh{pos.data(), uint32_t(pos.size() / 3), idx.data(), uint32_t(idx.size() / 3)};
    const uint32_t size[3] = {128, 128, 128};
    std::vector<float> sdf(size_t(128) * 128 * 128);
    DCGridPlacement placement{};
    const auto t0 = std::chrono::steady_clock::now();
    check(dcgridMeshToSdf(&mesh, size, -1, 0, sdf.data(), &placement));
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    expect(ms < 1000, "a " + std::to_string(mesh.triangleCount) + "-triangle sphere at 128³ in " + std::to_string(int(ms)) + " ms");
    expect(std::abs(placement.size[0] - 2 * (1 + 2 * 2.f / 123)) < 1e-3f && std::abs(placement.center[1]) < 1e-4f,
           "the box is the bounds grown by two voxels (" + std::to_string(placement.size[0]) + ")");
  }
  {
    std::vector<float> pos;
    std::vector<uint32_t> idx;
    surface(256, 96, true, pos, idx);
    const DCGridMesh mesh{pos.data(), uint32_t(pos.size() / 3), idx.data(), uint32_t(idx.size() / 3)};
    const uint32_t n = 64, size[3] = {n, n / 2, n};
    std::vector<float> sdf(size_t(n) * n / 2 * n);
    DCGridPlacement p{};
    check(dcgridMeshToSdf(&mesh, size, .3f, 0, sdf.data(), &p));
    double band = 0, far = 0;
    int wrongSign = 0;
    for (uint32_t k = 0; k < n; k++)
      for (uint32_t j = 0; j < n / 2; j++)
        for (uint32_t i = 0; i < n; i++) {
          const float x = p.center[0] - p.size[0] / 2 + i * p.size[0] / (n - 1);
          const float y = p.center[1] - p.size[1] / 2 + j * p.size[1] / (n / 2 - 1);
          const float z = p.center[2] - p.size[2] / 2 + k * p.size[2] / (n - 1);
          const float q = std::sqrt(x * x + z * z) - 1, exact = std::sqrt(q * q + y * y) - .4f;
          const float got = sdf[(size_t(k) * n / 2 + j) * n + i], err = std::abs(got - exact);
          if (std::abs(exact) < .05f) band = std::max(band, double(err));
          else far = std::max(far, double(err));
          if (std::abs(exact) > .01f && (got < 0) != (exact < 0)) wrongSign++;
        }
    expect(wrongSign == 0, "a torus is inside only in its tube, not its hole (" + std::to_string(wrongSign) + " voxels wrong)");
    expect(band < .003, "distances near the surface are exact (" + std::to_string(band) + " m off)");
    expect(far < .02, "and within a third of a voxel further out (" + std::to_string(far) + " m off)");
  }
  {
    // An open unit square in the xz plane as a shell 0.1 m thick: its distance less 0.05 everywhere
    const float sq[12] = {0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1};
    const uint32_t tris[6] = {0, 2, 1, 0, 3, 2}, size[3] = {40, 20, 40};
    const DCGridMesh sheet{sq, 4, tris, 2};
    std::vector<float> sdf(size_t(40) * 20 * 40);
    DCGridPlacement p{};
    check(dcgridMeshToSdf(&sheet, size, .2f, .1f, sdf.data(), &p));
    expect(std::abs(p.size[0] - 1.5f) < 1e-5f && std::abs(p.size[1] - .5f) < 1e-5f,
           "the box grows by half the thickness and the padding (" + std::to_string(p.size[0]) + " × " + std::to_string(p.size[1]) + ")");
    double err = 0;
    int inside = 0;
    for (uint32_t k = 0; k < 40; k++)
      for (uint32_t j = 0; j < 20; j++)
        for (uint32_t i = 0; i < 40; i++) {
          const float x = p.center[0] - p.size[0] / 2 + i * p.size[0] / 39, y = p.center[1] - p.size[1] / 2 + j * p.size[1] / 19;
          const float z = p.center[2] - p.size[2] / 2 + k * p.size[2] / 39;
          const float dx = std::max({0.f, -x, x - 1}), dz = std::max({0.f, -z, z - 1});
          const float exact = std::sqrt(dx * dx + y * y + dz * dz) - .05f, got = sdf[(size_t(k) * 20 + j) * 40 + i];
          err = std::max(err, double(std::abs(got - exact)));
          inside += got < 0;
        }
    expect(err < .015, "an open sheet as a shell is its distance less half the thickness (" + std::to_string(err) + " m off)");
    expect(inside > 0, "and solid within the shell (" + std::to_string(inside) + " voxels)");
    expect(dcgridMeshToSdf(&sheet, size, -1, -1, sdf.data(), nullptr) == DCGRID_ERROR_INVALID_ARGUMENT,
           "a negative thickness is rejected");
  }
  {
    const float tri[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    const uint32_t bad[3] = {0, 1, 3}, size[3] = {8, 8, 8};
    std::vector<float> sdf(512);
    const DCGridMesh unindexed{tri, 3, nullptr, 1}, outOfRange{tri, 3, bad, 1};
    expect(dcgridMeshToSdf(&unindexed, size, -1, 0, sdf.data(), nullptr) == DCGRID_SUCCESS, "a mesh without indices works");
    expect(dcgridMeshToSdf(&outOfRange, size, -1, 0, sdf.data(), nullptr) == DCGRID_ERROR_INVALID_ARGUMENT,
           "an index past the vertices is rejected");
  }
}
}  // namespace

int runSelfTest() {
  Device gpu;
  gpu.create();
  std::printf("Self-test on %s\n", gpu.adapterName.c_str());
  try {
    testGrid(gpu, DCGRID_GRID_ADAPTIVE);
    testGrid(gpu, DCGRID_GRID_UNIFORM);
    testSlots(gpu, DCGRID_GRID_ADAPTIVE);
    testSlots(gpu, DCGRID_GRID_UNIFORM);
    testTextures(gpu, DCGRID_GRID_ADAPTIVE);
    testTextures(gpu, DCGRID_GRID_UNIFORM);
    testMovingSolids(gpu, DCGRID_GRID_ADAPTIVE);
    testMovingSolids(gpu, DCGRID_GRID_UNIFORM);
    testSolver(gpu, DCGRID_GRID_ADAPTIVE);
    testSolver(gpu, DCGRID_GRID_UNIFORM);
    testDissipation(gpu, DCGRID_GRID_ADAPTIVE);
    testDissipation(gpu, DCGRID_GRID_UNIFORM);
    testVorticityConfinement(gpu, DCGRID_GRID_ADAPTIVE);
    testVorticityConfinement(gpu, DCGRID_GRID_UNIFORM);
    testScalars(gpu, DCGRID_GRID_ADAPTIVE);
    testScalars(gpu, DCGRID_GRID_UNIFORM);
    testBuoyancy(gpu, DCGRID_GRID_ADAPTIVE);
    testBuoyancy(gpu, DCGRID_GRID_UNIFORM);
    testAdvection(gpu, DCGRID_GRID_ADAPTIVE);
    testAdvection(gpu, DCGRID_GRID_UNIFORM);
    testUserCode(gpu, DCGRID_GRID_ADAPTIVE);
    testUserCode(gpu, DCGRID_GRID_UNIFORM);
    testWeatherScene(gpu);
    testTerrain(gpu);
    testRefinementScores(gpu);
    testLimits(gpu);
    testReadField(gpu, DCGRID_GRID_ADAPTIVE);
    testReadField(gpu, DCGRID_GRID_UNIFORM);
    testCheckpoint(gpu, DCGRID_GRID_ADAPTIVE);
    testCheckpoint(gpu, DCGRID_GRID_UNIFORM);
    testRenderMulti(gpu);
    testLevelSeams(gpu);
    testErrors(gpu);
    testDefaultLimits();
    testMeshToSdf();
  } catch (const std::exception& e) {
    expect(false, std::string("unexpected error: ") + e.what());
  }
  std::printf(failures ? "%d failures\n" : "All checks passed\n", failures);
  return failures ? 1 : 0;
}
