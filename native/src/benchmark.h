#pragma once

struct BenchmarkOptions {
  int steps = 60;
  int renders = 20;
  double cooldownSeconds = 20;
};

/** Headless benchmark of shader variants; prints a Markdown table. */
int runBenchmark(const BenchmarkOptions& options);
