#include "session.h"

#include <cmath>
#include <stdexcept>

#include "api_cuda.h"
#include "helper_math.h"

namespace {
constexpr float PI = 3.14159265f;

void check(DCGridResult r) {
  if (r != DCGRID_SUCCESS) throw std::runtime_error(dcgridGetLastError());
}

DCGridDesc describe(const SessionSettings& settings) {
  DCGridDesc desc;
  dcgridDescDefaults(&desc);
  desc.grid = settings.grid == GridType::DCGrid ? DCGRID_GRID_ADAPTIVE : DCGRID_GRID_UNIFORM;
  desc.maxBlocks = uint32_t(settings.maxNumBlocks);
  check(dcgridSceneDescribe(settings.scene == SceneType::Sphere ? 0 : 1, uint32_t(settings.resolution), &desc, nullptr));
  return desc;
}

DCGridSimulation* create(const SessionSettings& settings) {
  const DCGridDesc desc = describe(settings);
  DCGridSimulation* sim = nullptr;
  check(dcgridCreateCUDA(0, &desc, &sim));
  return sim;
}
}  // namespace

SimParams sceneParams(const SessionSettings& settings) {
  const DCGridDesc desc = describe(settings);
  SimParams p = SimParams::defaultParams();
  p.gx = int(desc.size[0]);
  p.gy = int(desc.size[1]);
  p.gz = int(desc.size[2]);
  p.dx = desc.cellSize;
  p.rdx = 1.f / p.dx;
  p.dt = desc.dt;
  p.render_channel = RenderChannel::Fluid;
  return p;
}

Session::Session(const SessionSettings& settings, const SimParams& render)
    : sim_(create(settings)), params(*cudaParams(sim_)), settings(settings) {
  // Render settings and dt from the caller; the scene comes from the preset
  params.dt = render.dt;
  params.render_solids = render.render_solids;
  params.render_shadows = render.render_shadows;
  params.render_precise = render.render_precise;
  params.render_channel = render.render_channel;
  params.aa_samples = render.aa_samples;
  params.ambient = render.ambient;
  params.background_color = render.background_color;
  params.floor_color = render.floor_color;
  params.smoke_color = render.smoke_color;
  params.scene_color = render.scene_color;
  DCGridStepParams p{};
  dcgridGetStepParams(sim_, &p);
  for (const DCGridFace& f : p.faces)
    if (f.type == DCGRID_FACE_INFLOW)
      emission_ = std::sqrt(f.velocity[0] * f.velocity[0] + f.velocity[1] * f.velocity[1] + f.velocity[2] * f.velocity[2]);
  applyScene();
}

Session::~Session() { dcgridDestroy(sim_); }

void Session::applyScene() {
  check(dcgridSceneApply(sim_, settings.scene == SceneType::Sphere ? 0 : 1));
  if (!solids_) check(dcgridSetSolids(sim_, nullptr));
}

void Session::setSolids(bool solids) {
  solids_ = solids;
  applyScene();
}

void Session::setEmission(float speed) {
  DCGridStepParams p{};
  dcgridGetStepParams(sim_, &p);
  const float dt = params.dt;
  for (DCGridFace& f : p.faces) {
    if (f.type != DCGRID_FACE_INFLOW) continue;
    const float v = std::sqrt(f.velocity[0] * f.velocity[0] + f.velocity[1] * f.velocity[1] + f.velocity[2] * f.velocity[2]);
    if (v > 0)
      for (float& c : f.velocity) c *= speed / v;
  }
  p.dt = dt > 0 ? dt : p.dt;
  check(dcgridSetStepParams(sim_, &p));
  emission_ = speed;
  // The inflow maps carry the velocity per cell
  applyScene();
}

void Session::step() {
  check(dcgridStep(sim_));
}

void Session::reset() {
  check(dcgridReset(sim_));
}

void Session::render(RenderTarget& target, const OrbitCamera& camera) {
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
  cudaSyncParams(sim_);
  cudaSimulation(sim_)->render(target.surface(), target.size(), eyePos, eyeDir, fov, sunDir);
}
