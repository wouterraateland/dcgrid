#include "session.h"

#include <cctype>
#include <stdexcept>

void check(DCGridResult result) {
  if (result != DCGRID_SUCCESS) throw std::runtime_error(dcgridGetLastError());
}

uint32_t findScene(const std::string& nameOrIndex) {
  auto lower = [](std::string s) {
    for (char& c : s) c = char(std::tolower((unsigned char)c));
    return s;
  };
  for (uint32_t i = 0; i < dcgridSceneCount(); i++)
    if (std::to_string(i) == nameOrIndex || lower(dcgridSceneName(i)).rfind(lower(nameOrIndex), 0) == 0) return i;
  throw std::runtime_error("Unknown scene " + nameOrIndex);
}

Session::Session(const Device& gpu, const SessionOptions& options) : gpu_(gpu), options_(options) {
  DCGridDesc desc;
  dcgridDescDefaults(&desc);
  desc.grid = options.grid;
  desc.maxBlocks = options.blocks;
  desc.criterion = options.criterion;
  check(dcgridSceneDescribe(options.scene, options.resolution, &desc, &view_));
  cellSize_ = desc.cellSize;
  check(dcgridCreateWebGPU(gpu.instance, gpu.device, &desc, &sim_));
  check(dcgridSceneApply(sim_, options.scene));
  if (!options.solids) check(dcgridSetSolids(sim_, nullptr));
  check(dcgridRendererCreate(sim_, &renderer_));
  dcgridRenderSettingsDefaults(&settings);
  dcgridSceneRenderSettings(options.scene, &settings);
  dcgridGetStepParams(sim_, &stepParams);
}

Session::~Session() {
  dcgridRendererDestroy(renderer_);
  dcgridDestroy(sim_);
}

void Session::poll() {
  dcgridPoll(sim_);
  const DCGridResult status = dcgridGetStatus(sim_);
  if (status != DCGRID_SUCCESS && status != DCGRID_ERROR_NOT_READY) throw std::runtime_error(dcgridGetLastError());
}

bool Session::ready() const { return dcgridIsReady(sim_) && dcgridRendererIsReady(renderer_); }

void Session::waitReady() {
  waitUntil(gpu_.ctx, [&] {
    poll();
    return ready();
  });
}

void Session::waitIdle() {
  waitUntil(gpu_.ctx, [&] {
    poll();
    return dcgridStepsInFlight(sim_) == 0 && !dcgridRendererBusy(renderer_);
  });
}

void Session::reset() { check(dcgridReset(sim_)); }

void Session::step() {
  check(dcgridSetStepParams(sim_, &stepParams));
  check(dcgridStep(sim_));
}

void Session::render(const DCGridCamera& camera, WGPUTexture target) {
  check(dcgridRender(renderer_, &camera, &settings, target));
}
