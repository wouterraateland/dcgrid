#pragma once

#include <cstdint>
#include <string>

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
};

/** Offline rendering (dcgrid --render): runs a scene and writes frames to PNG files. */
int runRender(const RenderOptions& options);

/** dcgrid --golden <dir> [--update]: compares preset renders with reference PNGs; returns the exit code. */
int runGolden(const std::string& dir, bool update);

/** dcgrid --selftest: checks the public API numerically; returns the exit code. */
int runSelfTest();

/** Writes an rgba8 texture as a PNG file. */
struct Texture;
struct GpuContext;
void savePng(const GpuContext& ctx, const Texture& texture, const std::string& path);
