#pragma once

#include <string>

struct BenchmarkOptions {
  int steps = 60;
  int renders = 20;
  double cooldownSeconds = 20;
  /** Per-kernel GPU timestamps, CPU timers and render variants instead of the shader variants. */
  bool profile = false;
  /** Only run this configuration (index), or all when negative. */
  int config = -1;
  /** Directory to save each configuration's default render to as a PPM (profile mode), or empty. */
  std::string dump;
};

/**
 * Headless benchmark (dcgrid --benchmark [--profile] [--steps n] [--renders n] [--cooldown s]
 * [--config i]); prints Markdown.
 */
int runBenchmark(const BenchmarkOptions& options);
