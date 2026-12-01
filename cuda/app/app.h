#pragma once

#include <string>

#include "session.h"

struct HeadlessOptions {
  int steps = 300;
  /** Write a frame every this many steps (and after the last step); 0: only after the last step. */
  int every = 10;
  std::string out = "frames";
  int width = 1280, height = 720;
  RenderChannel channel = RenderChannel::Fluid;
  int aaSamples = 1;
  float dt = 3;
  OrbitCamera camera;
};

/** Runs a scene without a window, writing frames to PNG files and printing timings. */
int runHeadless(const SessionSettings& settings, const HeadlessOptions& options);

/** Interactive viewer (only when built with DCGRID_CUDA_VIEWER). */
int runViewer(const SessionSettings& settings);
