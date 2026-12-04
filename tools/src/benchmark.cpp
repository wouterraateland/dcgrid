// Headless benchmark (dcgrid --benchmark): times building a simulation, simulation steps and
// renders. Waits for the machine to cool down before every run and stops a run when macOS reports
// elevated thermal pressure. Also offline rendering (dcgrid --render) and PNG output.
#include "benchmark.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <memory>
#include <thread>

#include <cctype>
#include <filesystem>

#include <stb_image_write.h>

#include "camera.h"
#include "device.h"
#include "session.h"
#include "vdb.h"

#ifdef __APPLE__
#include <objc/message.h>
#include <objc/runtime.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

/** Field names of dcgrid --render --fields, in DCGridField order. */
const char* FIELD_NAMES[] = {"density", "velocity", "fluidity", "cell_size", "scalar0", "scalar1", "scalar2",
                             "scalar3", "temperature", "vapor", "cloud", "ice", "ash", "rain"};

DCGridField fieldByName(const std::string& name) {
  for (uint32_t i = 0; i < std::size(FIELD_NAMES); i++)
    if (name == FIELD_NAMES[i]) return DCGridField(i);
  throw std::invalid_argument("Unknown field " + name);
}

/** Writes a volume as a NumPy array of float32, shape (z, y, x) or (z, y, x, channels). */
void saveNpy(const DCGridHostVolume& v, const std::string& path) {
  std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(v.size[2]) + ", " +
                       std::to_string(v.size[1]) + ", " + std::to_string(v.size[0]) +
                       (v.channels > 1 ? ", " + std::to_string(v.channels) : "") + "), }";
  // Magic, version and length (10 bytes) and the header end at a multiple of 64 bytes
  header.append(63 - (10 + header.size()) % 64, ' ');
  header += '\n';
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error("Cannot write " + path);
  const uint16_t length = uint16_t(header.size());
  std::fwrite("\x93NUMPY\x01\x00", 1, 8, f);
  std::fwrite(&length, 2, 1, f);  // little-endian on every platform the tool runs on
  std::fwrite(header.data(), 1, header.size(), f);
  std::fwrite(v.data, 4, size_t(v.channels) * v.size[0] * v.size[1] * v.size[2], f);
  std::fclose(f);
}

/** A field read back to the CPU. */
struct HostField {
  uint32_t size[3] = {0, 0, 0};
  uint32_t channels = 0;
  std::vector<float> data;
  DCGridHostVolume volume() const { return {{size[0], size[1], size[2]}, channels, data.data()}; }
};

/** Reads a field back (dcgridReadField), polling until it arrives. */
HostField readField(const Device& gpu, Session& session, DCGridField field, const uint32_t size[3]) {
  struct Result {
    bool done = false;
    DCGridResult status = DCGRID_SUCCESS;
    HostField field;
  } result;
  check(dcgridReadField(
      session.sim(), field, size,
      [](DCGridResult status, const DCGridHostVolume* volume, void* userdata) {
        auto& r = *static_cast<Result*>(userdata);
        r.done = true;
        r.status = status;
        if (!volume) return;
        std::copy(volume->size, volume->size + 3, r.field.size);
        r.field.channels = volume->channels;
        r.field.data.assign(volume->data, volume->data + size_t(volume->channels) * volume->size[0] * volume->size[1] * volume->size[2]);
      },
      &result));
  waitUntil(gpu.ctx, [&] {
    session.poll();
    return result.done;
  });
  if (result.status != DCGRID_SUCCESS) throw std::runtime_error("Reading a field back failed");
  return std::move(result.field);
}

/** Writes fields as one OpenVDB file, a grid per field named after it (vdb::fieldGrid). */
void saveVdb(const std::vector<std::pair<std::string, HostField>>& fields, const DCGridStats& grid, float cellSize,
             const std::string& path) {
  std::vector<vdb::Grid> grids;
  for (const auto& [name, f] : fields)
    grids.push_back(vdb::fieldGrid(name, {f.size[0], f.size[1], f.size[2]}, int(f.channels), f.data.data(),
                                   {grid.size[0], grid.size[1], grid.size[2]}, cellSize));
  const std::vector<char> bytes = vdb::serialize(grids, vdb::ACTIVE_MASK);
  FILE* file = std::fopen(path.c_str(), "wb");
  if (!file || std::fwrite(bytes.data(), 1, bytes.size(), file) != bytes.size()) throw std::runtime_error("Cannot write " + path);
  std::fclose(file);
}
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

struct Stats {
  double median = 0, p10 = 0, p90 = 0;
};

Stats stats(std::vector<double> v) {
  if (v.empty()) return {};
  std::sort(v.begin(), v.end());
  auto at = [&](double q) { return v[std::min(v.size() - 1, size_t(q * (v.size() - 1) + 0.5))] * 1000; };
  return {at(0.5), at(0.1), at(0.9)};
}

const std::vector<Config> CONFIGS = {
    {"Sphere, DCGrid 256 (40k blocks)", 0, true, 256, 40000},
    {"Sphere, uniform 128", 0, false, 128, 0},
    {"Clouds, DCGrid 256 (40k blocks)", 4, true, 256, 40000},
};

/** A configuration's session, built and reset (blocking), with 32 shadow samples. */
std::unique_ptr<Session> createSession(const Device& gpu, uint32_t scene, bool dcgrid, uint32_t resolution,
                                       uint32_t blocks) {
  SessionOptions o;
  o.scene = scene;
  o.grid = dcgrid ? DCGRID_GRID_ADAPTIVE : DCGRID_GRID_UNIFORM;
  o.resolution = resolution;
  o.blocks = blocks;
  auto session = std::make_unique<Session>(gpu, o);
  session->settings.shadowSamples = 32;
  return session;
}

std::string statsLine(DCGridSimulation* sim) {
  DCGridStats s;
  dcgridGetStats(sim, &s);
  char line[256];
  std::string out;
  if (s.grid == DCGRID_GRID_UNIFORM) {
    std::snprintf(line, sizeof line, " Cells: %u×%u×%u = %.2fM; Multigrid levels: %u;", s.size[0], s.size[1], s.size[2],
                  s.cells / 1e6, s.levels);
    return line;
  }
  std::snprintf(line, sizeof line, " Domain: %u×%u×%u; Blocks: %u (%.2fM cells); Last moved / refined: %u / %u;",
                s.size[0], s.size[1], s.size[2], s.blocks, s.cells / 1e6, s.moved, s.refined);
  out = line;
  for (uint32_t l = 0; l < s.levels; l++) {
    std::snprintf(line, sizeof line, " L%u (%u×): %u / %u blocks;", l, 1u << l, s.levelBlocks[l], s.levelMaxBlocks[l]);
    out += line;
  }
  return out;
}

Texture renderTarget(const GpuContext& ctx, uint32_t w, uint32_t h) {
  return Texture(ctx, WGPUTextureDimension_2D, WGPUTextureFormat_RGBA8Unorm, {w, h, 1},
                 WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopySrc);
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
  std::printf("\n%s: GPU time per %s from timestamps around every dispatch (%d %ss profiled; sum %.2f ms vs "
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
int runProfile(const Device& gpu, const BenchmarkOptions& options) {
  const GpuContext& ctx = gpu.ctx;
  const uint32_t W = 1280, H = 720;
  std::printf("Profile on %s: %d steps and %d renders (%ux%u) per measurement, %.0f s cooldown before each burst\n",
              gpu.adapterName.c_str(), options.steps, options.renders, W, H, options.cooldownSeconds);
  if (!ctx.timestamps) std::printf("Warning: the device has no timestamp queries; GPU times are missing\n");
  std::fflush(stdout);

  Texture out = renderTarget(ctx, W, H);
  Texture half = renderTarget(ctx, W / 2, H / 2);
  for (size_t ci = 0; ci < CONFIGS.size(); ci++) {
    if (options.config >= 0 && size_t(options.config) != ci) continue;
    const Config& config = CONFIGS[ci];
    coolDown(options.cooldownSeconds);
    auto session = createSession(gpu, uint32_t(config.scene), config.dcgrid, uint32_t(config.resolution), config.blocks);
    session->waitReady();
    const DCGridCamera cam = cameraState(frameScene(session->view()));
    DCGridStats grid;
    dcgridGetStats(session->sim(), &grid);
    std::printf("\n## %s\n\nDomain %u×%u×%u\n", config.name, grid.size[0], grid.size[1], grid.size[2]);
    Thermal thermal;

    // ---- burst 1: steps
    auto syncStep = [&] {
      session->step();
      session->waitIdle();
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
      session->step();
      session->poll();  // runs completion callbacks (score readbacks)
    }
    session->waitIdle();
    const double pipelinedMs = seconds(t0, Clock::now()) * 1000 / std::max(1, pipelined);
    // As the app runs: record the next step while at most one other is still running
    t0 = Clock::now();
    int overlapped = 0;
    for (; overlapped < options.steps && thermal.check(); overlapped++) {
      while (dcgridStepsInFlight(session->sim()) >= 2) std::this_thread::yield();
      session->step();
    }
    session->waitIdle();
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
    std::printf("\nGrid after the run:%s thermal %s\n", statsLine(session->sim()).c_str(), thermalName(thermal.worst));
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
    const DCGridRenderSettings base = session->settings;
    for (const RenderVariant& v : variants) {
      session->settings = base;
      session->settings.shadows = v.shadows;
      session->settings.precise = v.precise;
      session->settings.solids = v.solids;
      std::vector<double> times;
      for (int i = 0; i < 2 + options.renders && thermal.check(); i++) {
        auto t = Clock::now();
        if (v.light) dcgridRendererInvalidate(session->renderer());
        session->render(cam, v.half ? half.texture : out.texture);
        session->waitIdle();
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
    session->settings = base;
    for (; profiledRenders < options.renders && thermal.check(); profiledRenders++) {
      dcgridRendererInvalidate(session->renderer());
      session->render(cam, out.texture);
      session->waitIdle();
    }
    profiler.enabled = false;
    if (!options.dump.empty()) {
      std::filesystem::create_directories(options.dump);
      savePng(ctx, out, options.dump + "/config" + std::to_string(ci) + ".png");
    }
    printGpuProfile("Render", "frame", profiledRenders, defaultRender);
    std::printf("\nThermal state during the run: %s%s\n", thermalName(thermal.worst),
                thermal.aborted ? " (run stopped)" : "");
    std::fflush(stdout);
    profiler.clear();
  }
  return 0;
}

}  // namespace

void savePng(const GpuContext& ctx, const Texture& texture, const std::string& path) {
  const auto pixels = readTexture(ctx, texture);
  const int w = int(texture.extent.width), h = int(texture.extent.height);
  if (!stbi_write_png(path.c_str(), w, h, 4, pixels.data(), 4 * w)) throw std::runtime_error("Cannot write " + path);
}

int runBenchmark(const BenchmarkOptions& options) {
  Device gpu;
  gpu.create();
  const GpuContext& ctx = gpu.ctx;
  if (options.profile) return runProfile(gpu, options);
  const uint32_t W = 1280, H = 720;

  std::printf("Benchmark on %s: %d steps and %d renders (%ux%u) per run, %.0f s cooldown\n\n", gpu.adapterName.c_str(),
              options.steps, options.renders, W, H, options.cooldownSeconds);
  std::printf("| Configuration | build ms | step ms (p10–p90) | render ms (p10–p90) | thermal |\n");
  std::printf("|---|---:|---:|---:|---|\n");
  std::fflush(stdout);

  Texture out = renderTarget(ctx, W, H);
  for (size_t ci = 0; ci < CONFIGS.size(); ci++) {
    if (options.config >= 0 && size_t(options.config) != ci) continue;
    const Config& config = CONFIGS[ci];
    coolDown(options.cooldownSeconds);
    // Build: from creation until the pipelines are compiled and the grid initialized
    auto t0 = Clock::now();
    auto session = createSession(gpu, uint32_t(config.scene), config.dcgrid, uint32_t(config.resolution), config.blocks);
    session->waitReady();
    const double build = seconds(t0, Clock::now());
    const DCGridCamera cam = cameraState(frameScene(session->view()));

    int worstThermal = thermalState();
    bool aborted = false;
    auto timed = [&](int count, int warmup, auto&& work) {
      std::vector<double> times;
      for (int i = 0; i < warmup + count && !aborted; i++) {
        auto start = Clock::now();
        work();
        session->waitIdle();
        if (i >= warmup) times.push_back(seconds(start, Clock::now()));
        if (i % 10 == 9) {
          worstThermal = std::max(worstThermal, thermalState());
          // Stop as soon as macOS reports serious thermal pressure
          if (worstThermal >= 2) aborted = true;
        }
      }
      return times;
    };
    auto steps = timed(options.steps, 10, [&] { session->step(); });
    auto renders = timed(options.renders, 3, [&] {
      dcgridRendererInvalidate(session->renderer());
      session->render(cam, out.texture);
    });
    session.reset();

    Stats st = stats(steps), r = stats(renders);
    std::printf("| %s | %.0f | %.2f (%.2f–%.2f) | %.2f (%.2f–%.2f) | %s%s |\n", config.name, build * 1000, st.median,
                st.p10, st.p90, r.median, r.p10, r.p90, thermalName(worstThermal), aborted ? ", run stopped" : "");
    std::fflush(stdout);
    if (aborted) std::cerr << "Thermal pressure is serious; stopping this run early.\n";
  }
  return 0;
}

int runRealtime(const RenderOptions& options) {
  const uint32_t scene = findScene(options.scene);
  Device gpu;
  gpu.create();
  Texture out = renderTarget(gpu.ctx, options.width, options.height);
  auto session = createSession(gpu, scene, options.dcgrid, uint32_t(options.resolution), options.blocks);
  session->settings.shadowSamples = options.shadowSamples;
  session->settings.lightResolution = options.lightResolution;
  session->settings.raymarchStep = options.raymarchStep;
  session->settings.sampleLightVolume = options.sampleLightVolume;
  session->waitReady();
  const DCGridCamera cam = cameraState(frameScene(session->view()));
  DCGridStats grid;
  dcgridGetStats(session->sim(), &grid);

  // A frame: wait until at most one step and no render is in flight, then submit a step and a render
  auto frame = [&] {
    waitUntil(gpu.ctx, [&] {
      session->poll();
      return dcgridStepsInFlight(session->sim()) <= 1 && !dcgridRendererBusy(session->renderer());
    });
    session->step();
    session->render(cam, out.texture);
  };
  for (int i = 0; i < 100; i++) frame();  // let the smoke and the grid develop
  session->waitIdle();
  std::vector<double> intervals;
  auto last = Clock::now();
  const auto t0 = last;
  for (int i = 0; i < options.frames; i++) {
    frame();
    const auto t = Clock::now();
    intervals.push_back(seconds(last, t));
    last = t;
  }
  session->waitIdle();
  const double total = seconds(t0, Clock::now());
  // GPU time of a step and a render alone, each waited for
  std::vector<double> steps, renders;
  for (int i = 0; i < 20; i++) {
    auto s = Clock::now();
    session->step();
    session->waitIdle();
    steps.push_back(seconds(s, Clock::now()));
    s = Clock::now();
    session->render(cam, out.texture);
    session->waitIdle();
    renders.push_back(seconds(s, Clock::now()));
  }
  const Stats f = stats(intervals), st = stats(steps), r = stats(renders);
  if (!options.png.empty()) savePng(gpu.ctx, out, options.png);
  std::printf("%s, %s %d (%u blocks) at %ux%u, light %u%s, %u shadow samples, step %.1f on %s: %.2f ms per frame "
              "(%.1f fps; median %.2f, p90 %.2f); alone: step %.2f ms, render %.2f ms;%s\n",
              dcgridSceneName(scene), options.dcgrid ? "DCGrid" : "uniform", options.resolution, options.blocks, options.width,
              options.height, options.lightResolution, options.sampleLightVolume ? " (sampled)" : "", options.shadowSamples,
              options.raymarchStep, gpu.adapterName.c_str(),
              total * 1000 / options.frames, options.frames / total, f.median, f.p90, st.median, r.median,
              statsLine(session->sim()).c_str());
  if (std::getenv("DCGRID_REALTIME_PROFILE")) {
    profiler.clear();
    profiler.enabled = true;
    for (int i = 0; i < 10; i++) {
      session->step();
      session->waitIdle();
    }
    printGpuProfile("Step", "step", 10, st.median);
    profiler.clear();
    for (int i = 0; i < 10; i++) {
      session->render(cam, out.texture);
      session->waitIdle();
    }
    profiler.enabled = false;
    printGpuProfile("Render", "frame", 10, r.median);
  }
  return 0;
}

int runRender(const RenderOptions& options) {
  const uint32_t scene = findScene(options.scene);
  Device gpu;
  gpu.create();
  const GpuContext& ctx = gpu.ctx;
  Texture out = renderTarget(ctx, options.width, options.height);

  auto t0 = Clock::now();
  auto session = createSession(gpu, scene, options.dcgrid, uint32_t(options.resolution), options.blocks);
  session->waitReady();
  const DCGridCamera cam = cameraState(frameScene(session->view()));
  DCGridStats grid;
  dcgridGetStats(session->sim(), &grid);
  std::printf("%s on %s, %s: %u×%u×%u, built in %.0f ms\n", dcgridSceneName(scene), gpu.adapterName.c_str(),
              options.dcgrid ? "DCGrid (adaptive)" : "Uniform grid", grid.size[0], grid.size[1], grid.size[2],
              seconds(t0, Clock::now()) * 1000);
  std::filesystem::create_directories(options.out);
  uint32_t fieldSize[3];
  const uint32_t longest = std::max({grid.size[0], grid.size[1], grid.size[2]});
  for (int a = 0; a < 3; a++)
    fieldSize[a] = options.fieldSize[a] ? options.fieldSize[a] : std::max(1u, grid.size[a] * std::min(longest, 256u) / longest);
  for (const std::string& f : options.fields) fieldByName(f);
  if (options.format != "npy" && options.format != "vdb") throw std::invalid_argument("--format is npy or vdb");

  double stepSeconds = 0, renderSeconds = 0;
  int frames = 0;
  for (int i = 1; i <= options.steps; i++) {
    auto s0 = Clock::now();
    session->step();
    session->waitIdle();
    stepSeconds += seconds(s0, Clock::now());
    if ((options.every > 0 && i % options.every == 0) || i == options.steps) {
      auto r0 = Clock::now();
      session->render(cam, out.texture);
      session->waitIdle();
      renderSeconds += seconds(r0, Clock::now());
      char name[32];
      std::snprintf(name, sizeof name, "%05d.png", i);
      savePng(ctx, out, (std::filesystem::path(options.out) / name).string());
      std::vector<std::pair<std::string, HostField>> fields;
      for (const std::string& f : options.fields) fields.emplace_back(f, readField(gpu, *session, fieldByName(f), fieldSize));
      if (options.format == "vdb" && !fields.empty()) {
        std::snprintf(name, sizeof name, "%05d.vdb", i);
        saveVdb(fields, grid, session->cellSize(), (std::filesystem::path(options.out) / name).string());
      } else {
        for (const auto& [f, field] : fields) {
          std::snprintf(name, sizeof name, "%05d_", i);
          saveNpy(field.volume(), (std::filesystem::path(options.out) / (name + f + ".npy")).string());
        }
      }
      frames++;
    }
  }
  std::printf("%d steps: %.2f ms per step; %d frames (%ux%u): %.2f ms per render; written to %s\n", options.steps,
              options.steps ? stepSeconds * 1000 / options.steps : 0, frames, options.width, options.height,
              frames ? renderSeconds * 1000 / frames : 0, options.out.c_str());
  return 0;
}
