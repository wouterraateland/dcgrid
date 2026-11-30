// Headless benchmark (dcgrid --benchmark): times shader compilation, simulation steps and renders
// for several ways of turning the WGSL shaders into SPIR-V. Waits for the machine to cool down
// before every run and stops a run when macOS reports elevated thermal pressure.
#include "benchmark.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <memory>
#include <thread>

#include "dcgrid.h"
#include "simulation.h"
#include "uniformgrid.h"

#ifdef __APPLE__
#include <objc/message.h>
#include <objc/runtime.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

/** NSProcessInfo.thermalState: 0 nominal, 1 fair, 2 serious, 3 critical (-1 if unknown). */
int thermalState() {
#ifdef __APPLE__
  id info = reinterpret_cast<id (*)(Class, SEL)>(objc_msgSend)(objc_getClass("NSProcessInfo"),
                                                               sel_registerName("processInfo"));
  return int(reinterpret_cast<long (*)(id, SEL)>(objc_msgSend)(info, sel_registerName("thermalState")));
#else
  return -1;
#endif
}

const char* thermalName(int s) {
  static const char* names[] = {"nominal", "fair", "serious", "critical"};
  return s >= 0 && s < 4 ? names[s] : "unknown";
}

/** Sleeps for the cooldown, then until the thermal state is nominal. */
void coolDown(double cooldownSeconds) {
  std::this_thread::sleep_for(std::chrono::duration<double>(cooldownSeconds));
  for (int waited = 0; thermalState() > 0; waited += 10) {
    if (waited >= 600) throw std::runtime_error("Machine did not cool down within 10 minutes; stopping.");
    std::cerr << "  thermal state " << thermalName(thermalState()) << ", waiting to cool down…\n";
    std::this_thread::sleep_for(std::chrono::seconds(10));
  }
}

struct Config {
  const char* name;
  int scene;
  bool dcgrid;
  int resolution;
  uint32_t blocks;
};

struct Variant {
  const char* name;
  bool boundsChecks;
  bool spirvOpt;
};

struct Stats {
  double median = 0, p10 = 0, p90 = 0;
};

Stats stats(std::vector<double> v) {
  if (v.empty()) return {};
  std::sort(v.begin(), v.end());
  auto at = [&](double q) { return v[std::min(v.size() - 1, size_t(q * (v.size() - 1) + 0.5))] * 1000; };
  return {at(0.5), at(0.1), at(0.9)};
}

CameraState camera(const Scene& scene, uint32_t w, uint32_t h) {
  auto shape = scene.shape(1);
  const float deg = float(M_PI) / 180;
  Vec3 target = {shape[0] * 5000.f, shape[1] * 5000.f, shape[2] * 5000.f};
  float distance = scene.camera.zoom * std::max(shape[0], shape[1]) * 10000.f / std::sin(50 * deg);
  float cp = std::cos(scene.camera.pitch);
  Vec3 offset = {cp * std::sin(scene.camera.yaw), std::sin(scene.camera.pitch), cp * std::cos(scene.camera.yaw)};
  Vec3 eye, forward;
  for (int i = 0; i < 3; i++) {
    eye[i] = target[i] + distance * offset[i];
    forward[i] = -offset[i];
  }
  Vec3 right = {-forward[2], 0, forward[0]};  // cross(forward, up), normalized below
  float l = std::hypot(right[0], right[2]);
  right = {right[0] / l, 0, right[2] / l};
  Vec3 up = {right[1] * forward[2] - right[2] * forward[1], right[2] * forward[0] - right[0] * forward[2],
             right[0] * forward[1] - right[1] * forward[0]};
  float p = -2.5f, y = -2.1f;
  Vec3 sun = {-std::cos(p) * std::cos(y), -std::sin(p), -std::cos(p) * std::sin(y)};
  return {eye, right, up, forward, sun, {w, h}, std::sin(50 * deg)};
}

}  // namespace

int runBenchmark(const BenchmarkOptions& options) {
  gpu.createInstance({});
  gpu.createDevice(VK_NULL_HANDLE);
  renderLayouts.create();

  const std::vector<Config> configs = {
      {"Sphere, DCGrid 256 (40k blocks)", 0, true, 256, 40000},
      {"Sphere, uniform 128", 0, false, 128, 0},
      {"Clouds, DCGrid 256 (40k blocks)", 4, true, 256, 40000},
  };
  // The first variant is repeated last to show drift (warming up, throttling) over the whole run
  const std::vector<Variant> variants = {
      {"WGSL, bounds checks (app)", true, false},
      {"WGSL, no bounds checks", false, false},
      {"WGSL + spirv-opt -O", true, true},
      {"no checks + spirv-opt -O", false, true},
      {"WGSL, bounds checks (again)", true, false},
  };
  const uint32_t W = 1280, H = 720;

  std::printf("Benchmark on %s: %d steps and %d renders (%ux%u) per run, %.0f s cooldown\n\n", gpu.props.deviceName,
              options.steps, options.renders, W, H, options.cooldownSeconds);
  std::printf("| Configuration | Variant | naga ms | build ms | step ms (p10–p90) | render ms (p10–p90) | thermal |\n");
  std::printf("|---|---|---:|---:|---:|---:|---|\n");
  std::fflush(stdout);

  Image out(VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {W, H, 1}, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
  for (const Config& config : configs) {
    for (const Variant& variant : variants) {
      coolDown(options.cooldownSeconds);
      shaderOptions.boundsChecks = variant.boundsChecks;
      shaderOptions.spirvOpt = variant.spirvOpt;
      shaderOptions.compileSeconds = 0;

      const Scene& scene = SCENES[config.scene];
      SimParams params;
      params.enableAdditionalSolids = scene.solids;
      params.velocityEmissionRate = scene.emissionVelocity;
      params.shadowSamples = 32;
      setDomain(params, scene, config.resolution);
      const CameraState cam = camera(scene, W, H);

      auto t0 = Clock::now();
      std::unique_ptr<FluidSimulation> sim;
      if (config.dcgrid)
        sim = std::make_unique<DCGridSimulation>(params, config.blocks);
      else
        sim = std::make_unique<UniformGridSimulation>(params);
      const double build = seconds(t0, Clock::now());
      sim->writeParams(params, cam);
      sim->reset();

      int worstThermal = thermalState();
      bool aborted = false;
      auto timed = [&](int count, int warmup, auto&& work) {
        std::vector<double> times;
        for (int i = 0; i < warmup + count && !aborted; i++) {
          auto start = Clock::now();
          work();
          sim->waitIdle();
          if (i >= warmup) times.push_back(seconds(start, Clock::now()));
          if (i % 10 == 9) {
            worstThermal = std::max(worstThermal, thermalState());
            // Stop as soon as macOS reports serious thermal pressure
            if (worstThermal >= 2) aborted = true;
          }
        }
        return times;
      };
      auto steps = timed(options.steps, 10, [&] {
        sim->writeParams(params, cam);
        sim->step();
      });
      auto renders = timed(options.renders, 3, [&] {
        sim->invalidateLight();
        sim->writeParams(params, cam);
        sim->render(out);
      });
      sim.reset();

      Stats s = stats(steps), r = stats(renders);
      std::printf("| %s | %s | %.0f | %.0f | %.2f (%.2f–%.2f) | %.2f (%.2f–%.2f) | %s%s |\n", config.name, variant.name,
                  shaderOptions.compileSeconds * 1000, build * 1000, s.median, s.p10, s.p90, r.median, r.p10, r.p90,
                  thermalName(worstThermal), aborted ? ", run stopped" : "");
      std::fflush(stdout);
      if (aborted) std::cerr << "Thermal pressure is serious; stopping this run early.\n";
    }
  }
  vkDeviceWaitIdle(gpu.device);
  {
    Image discard = std::move(out);
  }
  renderLayouts.destroy();
  gpu.destroy();
  return 0;
}
