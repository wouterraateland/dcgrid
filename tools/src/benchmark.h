#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct BenchmarkOptions {
  int steps = 60;
  int renders = 20;
  double cooldownSeconds = 20;
  /** Per-kernel GPU timestamps, CPU timers and render variants. */
  bool profile = false;
  /** Only run this configuration (index), or all when negative. */
  int config = -1;
  /** Directory to save each configuration's default render to as a PNG (profile mode), or empty. */
  std::string dump;
};

/**
 * Headless benchmark (dcgrid --benchmark [--profile] [--steps n] [--renders n] [--cooldown s]
 * [--config i]); prints Markdown.
 */
int runBenchmark(const BenchmarkOptions& options);

struct RenderOptions {
  /** Scene name (as in scenes.json, case-insensitive prefix) or index. */
  std::string scene = "0";
  bool dcgrid = true;
  int resolution = 256;
  uint32_t blocks = 40000;
  int steps = 300;
  /** Write a frame every this many steps (and after the last step); 0: only after the last step. */
  int every = 10;
  std::string out = "frames";
  uint32_t width = 1280, height = 720;
  /** Fields written with each frame (density, velocity, temperature, ...). */
  std::vector<std::string> fields;
  /** "npy": a NumPy array per field; "vdb": one OpenVDB file per frame with a grid per field. */
  std::string format = "npy";
  /** Texels per axis of the written fields (0: the grid's cells, at most 256 along the longest axis). */
  uint32_t fieldSize[3] = {0, 0, 0};
  /** --realtime: light volume voxels along the longest axis (0: the default), shadow samples, frames. */
  uint32_t lightResolution = 0;
  uint32_t shadowSamples = 32;
  float raymarchStep = 0;
  bool sampleLightVolume = false;
  /** --realtime: write the last frame to this PNG file (empty: none). */
  std::string png;
  int frames = 300;
};

/** Offline rendering (dcgrid --render): runs a scene and writes frames to PNG files. */
int runRender(const RenderOptions& options);

/**
 * dcgrid --realtime: a step and a render per frame, at most two frames in flight, as an interactive
 * host runs them; prints frame times (wall clock) and the GPU time per frame.
 */
int runRealtime(const RenderOptions& options);

/** dcgrid --golden <dir> [--update]: compares preset renders with reference PNGs; returns the exit code. */
int runGolden(const std::string& dir, bool update);

/** dcgrid --selftest: checks the public API numerically; returns the exit code. */
int runSelfTest();

/** Writes an rgba8 texture as a PNG file. */
struct Texture;
struct GpuContext;
void savePng(const GpuContext& ctx, const Texture& texture, const std::string& path);
