// Headless benchmark (dcgrid --benchmark): times shader compilation, simulation steps and renders
// for several ways of turning the WGSL shaders into SPIR-V. Waits for the machine to cool down
// before every run and stops a run when macOS reports elevated thermal pressure.
#include "benchmark.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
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

const std::vector<Config> CONFIGS = {
    {"Sphere, DCGrid 256 (40k blocks)", 0, true, 256, 40000},
    {"Sphere, uniform 128", 0, false, 128, 0},
    {"Clouds, DCGrid 256 (40k blocks)", 4, true, 256, 40000},
};

SimParams benchmarkParams(const Scene& scene, int resolution) {
  SimParams params;
  params.enableAdditionalSolids = scene.solids;
  params.velocityEmissionRate = scene.emissionVelocity;
  params.shadowSamples = 32;
  setDomain(params, scene, resolution);
  return params;
}

std::unique_ptr<FluidSimulation> createSimulation(const Config& config, const SimParams& params) {
  if (config.dcgrid) return std::make_unique<DCGridSimulation>(params, config.blocks);
  return std::make_unique<UniformGridSimulation>(params);
}

double mean(const std::vector<double>& v) {
  double s = 0;
  for (double x : v) s += x;
  return v.empty() ? 0 : s / double(v.size());
}

/** Thermal guard shared by the profiling runs: tracks the worst state, stops at "serious". */
struct Thermal {
  int worst = thermalState();
  bool aborted = false;
  bool check() {
    worst = std::max(worst, thermalState());
    if (worst >= 2 && !aborted) {
      aborted = true;
      std::cerr << "Thermal pressure is serious; stopping this run early.\n";
    }
    return !aborted;
  }
};

/** Prints GPU time per phase and per command of the profiled samples, normalized per `count` (steps or frames). */
void printGpuProfile(const char* title, const char* unit, int count, double wallMs) {
  struct Acc {
    double ms = 0;
    int n = 0;
  };
  std::map<std::string, Acc> phases;
  std::map<std::pair<std::string, std::string>, Acc> commands;
  double total = 0;
  for (const auto& g : profiler.gpu) {
    phases[g.phase].ms += g.ms;
    phases[g.phase].n++;
    commands[{g.phase, g.label}].ms += g.ms;
    commands[{g.phase, g.label}].n++;
    total += g.ms;
  }
  const double perCount = 1.0 / std::max(1, count);
  std::printf("\n%s: GPU time per %s from timestamps after every command (%d %ss profiled; sum %.2f ms vs "
              "%.2f ms median wall time without profiling)\n\n",
              title, unit, count, unit, total * perCount, wallMs);
  std::printf("| Phase | ms | share | commands |\n|---|---:|---:|---:|\n");
  std::vector<std::pair<std::string, Acc>> sorted(phases.begin(), phases.end());
  std::sort(sorted.begin(), sorted.end(), [](auto& a, auto& b) { return a.second.ms > b.second.ms; });
  for (auto& [phase, a] : sorted)
    std::printf("| %s | %.2f | %.1f%% | %.0f |\n", phase.c_str(), a.ms * perCount, 100 * a.ms / total, a.n * perCount);
  std::printf("\n| Phase | Command | ms | share | count | µs each |\n|---|---|---:|---:|---:|---:|\n");
  std::vector<std::pair<std::pair<std::string, std::string>, Acc>> cs(commands.begin(), commands.end());
  std::sort(cs.begin(), cs.end(), [](auto& a, auto& b) { return a.second.ms > b.second.ms; });
  for (auto& [key, a] : cs)
    std::printf("| %s | %s | %.3f | %.1f%% | %.0f | %.0f |\n", key.first.c_str(), key.second.c_str(), a.ms * perCount,
                100 * a.ms / total, a.n * perCount, 1000 * a.ms / a.n);
}

/** Writes an rgba8 image (general layout, transfer source) as a binary PPM. */
void savePpm(const Image& image, const std::string& path) {
  const uint32_t w = image.extent.width, h = image.extent.height;
  Buffer staging(4ull * w * h, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
  gpu.immediate([&](VkCommandBuffer cmd) {
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {w, h, 1};
    vkCmdCopyImageToBuffer(cmd, image.image, VK_IMAGE_LAYOUT_GENERAL, staging.buffer, 1, &region);
  });
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error("Cannot write " + path);
  std::fprintf(f, "P6\n%u %u\n255\n", w, h);
  const uint8_t* px = static_cast<const uint8_t*>(staging.mapped);
  for (size_t i = 0; i < size_t(w) * h; i++) std::fwrite(px + 4 * i, 1, 3, f);
  std::fclose(f);
}

void printCpuProfile() {
  if (profiler.cpu.empty()) return;
  std::printf("\n| CPU timer | median ms | mean ms | max ms | calls |\n|---|---:|---:|---:|---:|\n");
  for (auto& [name, v] : profiler.cpu) {
    std::vector<double> sorted = v;
    std::sort(sorted.begin(), sorted.end());
    std::printf("| %s | %.3f | %.3f | %.3f | %zu |\n", name.c_str(), sorted[sorted.size() / 2], mean(v), sorted.back(),
                v.size());
  }
}

/**
 * dcgrid --benchmark --profile: for each configuration, wall-clock step times (waiting after every
 * step as the app does, and with steps submitted back to back), render times for a few render
 * settings, and GPU time per phase and per command from timestamp queries. Each configuration runs
 * in two short bursts (steps, renders) separated by a cooldown.
 */
int runProfile(const BenchmarkOptions& options) {
  const uint32_t W = 1280, H = 720;
  std::printf("Profile on %s (timestamp period %.2f ns): %d steps and %d renders (%ux%u) per measurement, "
              "%.0f s cooldown before each burst\n",
              gpu.props.deviceName, gpu.props.limits.timestampPeriod, options.steps, options.renders, W, H,
              options.cooldownSeconds);
  if (!gpu.props.limits.timestampComputeAndGraphics) std::printf("Warning: timestampComputeAndGraphics is false\n");
  std::fflush(stdout);

  Image out(VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {W, H, 1},
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
  Image half(VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {W / 2, H / 2, 1},
             VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
  for (size_t ci = 0; ci < CONFIGS.size(); ci++) {
    if (options.config >= 0 && size_t(options.config) != ci) continue;
    const Config& config = CONFIGS[ci];
    const Scene& scene = SCENES[config.scene];
    SimParams params = benchmarkParams(scene, config.resolution);
    const CameraState cam = camera(scene, W, H);
    CameraState camHalf = camera(scene, W / 2, H / 2);

    std::printf("\n## %s\n\nDomain %d×%d×%d\n", config.name, params.gx, params.gy, params.gz);
    coolDown(options.cooldownSeconds);
    auto sim = createSimulation(config, params);
    sim->writeParams(params, cam);
    sim->reset();
    Thermal thermal;

    // ---- burst 1: steps
    auto syncStep = [&] {
      sim->writeParams(params, cam);
      sim->step();
      sim->waitIdle();
    };
    for (int i = 0; i < 10 && thermal.check(); i++) syncStep();
    std::vector<double> sync;
    for (int i = 0; i < options.steps && thermal.check(); i++) {
      auto t = Clock::now();
      syncStep();
      sync.push_back(seconds(t, Clock::now()));
    }
    // Back to back: the next step is recorded while the GPU still runs the previous ones
    auto t0 = Clock::now();
    int pipelined = 0;
    for (; pipelined < options.steps && thermal.check(); pipelined++) {
      sim->writeParams(params, cam);
      sim->step();
      sim->stepping();  // runs completion callbacks (score readbacks)
    }
    sim->waitIdle();
    const double pipelinedMs = seconds(t0, Clock::now()) * 1000 / std::max(1, pipelined);
    // As the app runs: record the next step while at most one other is still running
    t0 = Clock::now();
    int overlapped = 0;
    for (; overlapped < options.steps && thermal.check(); overlapped++) {
      while (sim->stepsInFlight() >= 2) std::this_thread::yield();
      sim->writeParams(params, cam);
      sim->step();
    }
    sim->waitIdle();
    const double overlappedMs = seconds(t0, Clock::now()) * 1000 / std::max(1, overlapped);
    profiler.clear();
    profiler.enabled = true;
    int profiledSteps = 0;
    for (; profiledSteps < options.steps && thermal.check(); profiledSteps++) syncStep();
    profiler.enabled = false;
    const Stats st = stats(sync);
    std::printf("\nSteps: %.2f ms median (p10 %.2f, p90 %.2f) waiting after each step; %.2f ms per step with at "
                "most 2 in flight (as the app runs); %.2f ms per step back to back (%d steps)\n",
                st.median, st.p10, st.p90, overlappedMs, pipelinedMs, pipelined);
    printGpuProfile("Step", "step", profiledSteps, st.median);
    printCpuProfile();
    std::printf("\nGrid after the run:");
    for (auto& line : sim->stats()) std::printf(" %s;", line.c_str());
    std::printf(" thermal %s\n", thermalName(thermal.worst));
    std::fflush(stdout);
    if (thermal.aborted) continue;

    // ---- burst 2: renders
    coolDown(options.cooldownSeconds);
    struct RenderVariant {
      const char* name;
      bool light, shadows, precise, half, solids = true;
    };
    const RenderVariant variants[] = {
        {"default: light volume + raymarch, shadows, trilinear", true, true, true, false},
        {"raymarch only (light volume reused)", false, true, true, false},
        {"raymarch only, no shadows", false, false, true, false},
        {"nearest-cell sampling", true, true, false, false},
        {"640×360", true, true, true, true},
        {"raymarch only, no solids / terrain", false, true, true, false, false},
    };
    std::printf("\n| Render variant | ms median (p10–p90) |\n|---|---:|\n");
    double defaultRender = 0;
    for (const RenderVariant& v : variants) {
      SimParams p = params;
      p.renderShadows = v.shadows;
      p.renderPrecise = v.precise;
      p.renderSolids = v.solids;
      std::vector<double> times;
      for (int i = 0; i < 2 + options.renders && thermal.check(); i++) {
        auto t = Clock::now();
        if (v.light) sim->invalidateLight();
        sim->writeParams(p, v.half ? camHalf : cam);
        sim->render(v.half ? half : out);
        sim->waitIdle();
        if (i >= 2) times.push_back(seconds(t, Clock::now()));
      }
      const Stats r = stats(times);
      if (&v == &variants[0]) defaultRender = r.median;
      std::printf("| %s | %.2f (%.2f–%.2f) |\n", v.name, r.median, r.p10, r.p90);
      std::fflush(stdout);
    }
    profiler.clear();
    profiler.enabled = true;
    int profiledRenders = 0;
    for (; profiledRenders < options.renders && thermal.check(); profiledRenders++) {
      sim->invalidateLight();
      sim->writeParams(params, cam);
      sim->render(out);
      sim->waitIdle();
    }
    profiler.enabled = false;
    if (!options.dump.empty()) savePpm(out, options.dump + "/config" + std::to_string(ci) + ".ppm");
    printGpuProfile("Render", "frame", profiledRenders, defaultRender);
    std::printf("\nThermal state during the run: %s%s\n", thermalName(thermal.worst),
                thermal.aborted ? " (run stopped)" : "");
    std::fflush(stdout);
    profiler.clear();
  }
  return 0;
}

}  // namespace

int runBenchmark(const BenchmarkOptions& options) {
  gpu.createInstance({});
  gpu.createDevice(VK_NULL_HANDLE);
  renderLayouts.create();
  if (options.profile) {
    int result = runProfile(options);
    vkDeviceWaitIdle(gpu.device);
    renderLayouts.destroy();
    gpu.destroy();
    return result;
  }
  const auto& configs = CONFIGS;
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
