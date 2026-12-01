// dcgrid --golden <dir> [--update]: renders every preset scene (and the uniform grid on the two
// smoke scenes) after 30 steps at 640×360 and compares the renders with the PNGs in <dir>. With
// --update, writes the renders as the new references. Exits non-zero if any render differs.
#include <stb_image.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "benchmark.h"
#include "camera.h"
#include "device.h"
#include "gpu.h"
#include "session.h"

namespace {
struct Case {
  uint32_t scene;
  DCGridGrid grid;
  uint32_t resolution;
};

std::string caseName(const Case& c) {
  std::string name = dcgridSceneName(c.scene);
  for (char& ch : name) ch = ch == ' ' ? '-' : char(std::tolower((unsigned char)ch));
  return name + (c.grid == DCGRID_GRID_ADAPTIVE ? "-adaptive" : "-uniform") + ".png";
}
}  // namespace

int runGolden(const std::string& dir, bool update) {
  // Thresholds: renders may differ slightly between GPUs and drivers (filtering precision,
  // floating-point contraction); a broken shader or API change moves far more than this
  constexpr double MAX_MEAN = 0.5;          // mean absolute difference per channel, out of 255
  constexpr double MAX_FAR_PIXELS = 0.002;  // fraction of pixels off by more than 16 in a channel
  const uint32_t W = 640, H = 360;
  std::vector<Case> cases;
  for (uint32_t s = 0; s < dcgridSceneCount(); s++) cases.push_back({s, DCGRID_GRID_ADAPTIVE, 128});
  cases.push_back({0, DCGRID_GRID_UNIFORM, 64});
  cases.push_back({1, DCGRID_GRID_UNIFORM, 64});

  Device gpu;
  gpu.create();
  std::printf("Golden images on %s (%ux%u, 30 steps)\n", gpu.adapterName.c_str(), W, H);
  std::filesystem::create_directories(dir);
  Texture out(gpu.ctx, WGPUTextureDimension_2D, WGPUTextureFormat_RGBA8Unorm, {W, H, 1},
              WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopySrc);
  int failures = 0;
  for (const Case& c : cases) {
    SessionOptions o;
    o.scene = c.scene;
    o.grid = c.grid;
    o.resolution = c.resolution;
    o.blocks = 8000;
    Session session(gpu, o);
    session.settings.shadowSamples = 32;
    session.waitReady();
    for (int i = 0; i < 30; i++) {
      session.step();
      session.waitIdle();
    }
    session.render(cameraState(frameScene(session.view())), out.texture);
    session.waitIdle();
    const std::string path = (std::filesystem::path(dir) / caseName(c)).string();
    if (update) {
      savePng(gpu.ctx, out, path);
      std::printf("  wrote   %s\n", path.c_str());
      continue;
    }
    const std::vector<uint8_t> pixels = readTexture(gpu.ctx, out);
    int w, h, n;
    uint8_t* ref = stbi_load(path.c_str(), &w, &h, &n, 4);
    if (!ref || uint32_t(w) != W || uint32_t(h) != H) {
      std::printf("  FAIL    %s: no %ux%u reference (run with --update)\n", caseName(c).c_str(), W, H);
      if (ref) stbi_image_free(ref);
      failures++;
      continue;
    }
    double sum = 0;
    size_t far = 0;
    for (size_t p = 0; p < size_t(W) * H; p++) {
      int worst = 0;
      for (int ch = 0; ch < 3; ch++) {
        const int d = std::abs(int(pixels[4 * p + ch]) - int(ref[4 * p + ch]));
        sum += d;
        worst = std::max(worst, d);
      }
      if (worst > 16) far++;
    }
    stbi_image_free(ref);
    const double mean = sum / (3.0 * W * H), farShare = double(far) / (double(W) * H);
    const bool ok = mean <= MAX_MEAN && farShare <= MAX_FAR_PIXELS;
    std::printf("  %s %s: mean %.3f/255, %zu pixels off by more than 16\n", ok ? "ok  " : "FAIL", caseName(c).c_str(),
                mean, far);
    if (!ok) {
      failures++;
      const std::string actual = (std::filesystem::path(dir) / ("actual-" + caseName(c))).string();
      savePng(gpu.ctx, out, actual);
      std::printf("        render written to %s\n", actual.c_str());
    }
  }
  if (!update) std::printf(failures ? "%d of %zu renders differ\n" : "All %zu renders match\n", failures ? failures : int(cases.size()), cases.size());
  return failures ? 1 : 0;
}
