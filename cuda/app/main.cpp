// DCGrid CUDA app: an interactive viewer, or a headless run that renders frames to PNG files.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "app.h"

namespace {
void usage() {
  std::printf(
      "Usage: dcgrid_cuda [options]              interactive viewer\n"
      "       dcgrid_cuda --headless [options]   render frames to PNG files\n"
      "\n"
      "Simulation:\n"
      "  --scene sphere|plume     plume around a sphere (d × 2d × d) or open plume (d³); default sphere\n"
      "  --grid dcgrid|uniform    default dcgrid\n"
      "  --res d                  cells per 10 km at the finest level; default 256\n"
      "  --blocks n               DCGrid block budget; default 100000\n"
      "  --device i               CUDA device; default the last one\n"
      "\n"
      "Headless:\n"
      "  --steps n                default 300\n"
      "  --every n                write a frame every n steps (0: only the last); default 10\n"
      "  --out dir                default frames\n"
      "  --size WxH               default 1280x720\n"
      "  --channel fluid|density|velocity|fluidity|resolution\n"
      "  --aa n                   n×n samples per pixel; default 1\n"
      "  --dt s                   time step in seconds; default 3\n"
      "  --pitch deg, --zoom z    camera; default 0, 1\n");
}

bool parseChannel(const std::string& s, RenderChannel& c) {
  if (s == "fluid") c = RenderChannel::Fluid;
  else if (s == "density") c = RenderChannel::Density;
  else if (s == "velocity") c = RenderChannel::Velocity;
  else if (s == "fluidity") c = RenderChannel::Fluidity;
  else if (s == "resolution") c = RenderChannel::Resolution;
  else return false;
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  SessionSettings settings;
  HeadlessOptions headless;
  bool runHeadlessMode = false;
  int device = -1;
  for (int i = 1; i < argc; i++) {
    const std::string key = argv[i];
    if (key == "--help" || key == "-h") {
      usage();
      return 0;
    }
    if (key == "--headless") {
      runHeadlessMode = true;
      continue;
    }
    if (i + 1 >= argc) {
      std::fprintf(stderr, "Missing value for %s\n", key.c_str());
      return 1;
    }
    const std::string value = argv[++i];
    bool ok = true;
    if (key == "--scene") {
      ok = value == "sphere" || value == "plume";
      settings.scene = value == "plume" ? SceneType::Plume : SceneType::Sphere;
    } else if (key == "--grid") {
      ok = value == "dcgrid" || value == "uniform";
      settings.grid = value == "uniform" ? GridType::Uniform : GridType::DCGrid;
    } else if (key == "--res") settings.resolution = std::atoi(value.c_str());
    else if (key == "--blocks") settings.maxNumBlocks = std::strtoull(value.c_str(), nullptr, 10);
    else if (key == "--device") device = std::atoi(value.c_str());
    else if (key == "--steps") headless.steps = std::atoi(value.c_str());
    else if (key == "--every") headless.every = std::atoi(value.c_str());
    else if (key == "--out") headless.out = value;
    else if (key == "--size") ok = std::sscanf(value.c_str(), "%dx%d", &headless.width, &headless.height) == 2;
    else if (key == "--channel") ok = parseChannel(value, headless.channel);
    else if (key == "--aa") headless.aaSamples = std::atoi(value.c_str());
    else if (key == "--dt") headless.dt = float(std::atof(value.c_str()));
    else if (key == "--pitch") headless.camera.pitch = float(std::atof(value.c_str()) * 3.14159265358979 / 180);
    else if (key == "--zoom") headless.camera.zoom = float(std::atof(value.c_str()));
    else ok = false;
    if (!ok) {
      std::fprintf(stderr, "Invalid option %s %s\n\n", key.c_str(), value.c_str());
      usage();
      return 1;
    }
  }
  if (settings.resolution < 16 || headless.width < 1 || headless.height < 1 || headless.aaSamples < 1) {
    std::fprintf(stderr, "Invalid resolution or image size\n");
    return 1;
  }

  int deviceCount = 0;
  if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0) {
    std::fprintf(stderr, "No CUDA device found\n");
    return 1;
  }
  cudaSetDevice(device >= 0 ? device : deviceCount - 1);

  if (runHeadlessMode) return runHeadless(settings, headless);
#ifdef DCGRID_CUDA_VIEWER
  return runViewer(settings);
#else
  std::fprintf(stderr, "This build has no viewer (DCGRID_CUDA_VIEWER is off); use --headless\n");
  return 1;
#endif
}
