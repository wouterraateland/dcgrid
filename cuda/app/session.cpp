#include "session.h"

#include <cmath>

#include "dcgrid/fluid_simulation_dcgrid.h"
#include "helper_math.h"
#include "uniformgrid/fluid_simulation_uniform.h"
#include "utils/sim_utils.h"

namespace {
constexpr float PI = 3.14159265f;
}

SimParams sceneParams(const SessionSettings& settings) {
  SimParams p = SimParams::defaultParams();
  const int d = settings.resolution;
  p.gx = d;
  p.gy = settings.scene == SceneType::Sphere ? 2 * d : d;
  p.gz = d;
  p.dx = 10000.f / d;
  p.rdx = 1.f / p.dx;
  p.enable_additional_solids = settings.scene == SceneType::Sphere;
  p.render_channel = RenderChannel::Fluid;
  return p;
}

Session::Session(const SessionSettings& settings, const SimParams& p) : params(p), settings(settings) {
  // The constructors reset the grid, which reads the parameters on the device
  copySimParamsToDevice(params);
  const int3 size = make_int3(params.gx, params.gy, params.gz);
  if (settings.grid == GridType::DCGrid)
    sim_ = std::make_unique<FluidSimulationDCGrid>(size, settings.maxNumBlocks);
  else
    sim_ = std::make_unique<FluidSimulationUniform>(size);
}

void Session::step() {
  copySimParamsToDevice(params);
  sim_->advectVelocity();
  sim_->adaptTopology();
  sim_->project();
  sim_->advectDensity();
}

void Session::reset() {
  copySimParamsToDevice(params);
  sim_->reset();
}

void Session::render(RenderTarget& target, const OrbitCamera& camera) {
  copySimParamsToDevice(params);
  // Frame the domain like loadScene in the original main.cpp
  const float3 domain = make_float3(params.gx, params.gy, params.gz) * params.dx;
  const float fov = std::sin(50 * PI / 180);
  const float distance = camera.zoom * std::fmax(domain.x, domain.y) / fov;
  const float3 target3 = .5f * domain + make_float3(camera.panX, camera.panY, 0);
  const float3 eyeDir = make_float3(0, -std::sin(camera.pitch), -std::cos(camera.pitch));
  const float3 eyePos = target3 - distance * eyeDir;
  // Directional light with pitch -2.5 and yaw -2.1, pointing towards the sun
  const float lp = -2.5f, ly = -2.1f;
  const float3 sunDir = -make_float3(std::cos(lp) * std::cos(ly), std::sin(lp), std::cos(lp) * std::sin(ly));
  sim_->render(target.surface(), target.size(), eyePos, eyeDir, fov, sunDir);
}
