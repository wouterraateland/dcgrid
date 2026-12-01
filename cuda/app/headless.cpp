#include <cuda_runtime.h>
#include <helper_cuda.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <vector>

#include "app.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }
}  // namespace

int runHeadless(const SessionSettings& settings, const HeadlessOptions& options) {
  std::filesystem::create_directories(options.out);
  SimParams params = sceneParams(settings);
  params.dt = options.dt;
  params.render_channel = options.channel;
  params.aa_samples = float(options.aaSamples);

  auto t0 = Clock::now();
  Session session(settings, params);
  checkCudaErrors(cudaDeviceSynchronize());
  std::printf("%s, %d×%d×%d cells at the finest level, built in %.0f ms\n", session.gridName(), params.gx, params.gy,
              params.gz, ms(t0, Clock::now()));

  RenderTarget target;
  target.resize(options.width, options.height);
  double stepMs = 0, renderMs = 0;
  int frames = 0;
  auto writeFrame = [&](int step) {
    auto r0 = Clock::now();
    session.render(target, options.camera);
    checkCudaErrors(cudaDeviceSynchronize());
    renderMs += ms(r0, Clock::now());
    const auto& pixels = target.download(session.params.background_color);
    char name[64];
    std::snprintf(name, sizeof name, "%05d.png", step);
    const auto path = std::filesystem::path(options.out) / name;
    if (!stbi_write_png(path.string().c_str(), options.width, options.height, 4, pixels.data(), 4 * options.width))
      std::fprintf(stderr, "Could not write %s\n", path.string().c_str());
    frames++;
  };

  for (int i = 1; i <= options.steps; i++) {
    auto s0 = Clock::now();
    session.step();
    checkCudaErrors(cudaDeviceSynchronize());
    stepMs += ms(s0, Clock::now());
    if ((options.every > 0 && i % options.every == 0) || i == options.steps) writeFrame(i);
  }
  getLastCudaError("headless run");
  std::printf("%d steps: %.2f ms per step; %d frames (%d×%d): %.2f ms per render; written to %s\n", options.steps,
              options.steps ? stepMs / options.steps : 0, frames, options.width, options.height,
              frames ? renderMs / frames : 0, options.out.c_str());
  return 0;
}
