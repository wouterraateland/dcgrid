// The WebGPU backend behind the C API (include/dcgrid/webgpu.h, include/dcgrid/render.h).
#include <dcgrid/render.h>
#include <dcgrid/webgpu.h>
#ifdef DCGRID_WGPU_NATIVE
#include <webgpu/wgpu.h>  // wgpuDevicePoll
#endif

#include <algorithm>
#include <memory>

#include "api.h"
#include "dcgrid.h"
#include "uniformgrid.h"

namespace {
class WebGPUSimulation : public DCGridSimulation {
 public:
  WebGPUSimulation(WGPUInstance instance, WGPUDevice device, const DCGridDesc& desc) {
    // Owned references, released last (also when construction throws)
    wgpuInstanceAddRef(instance);
    instanceRef_ = InstanceRef(instance);
    wgpuDeviceAddRef(device);
    deviceRef_ = DeviceRef(device);
    queueRef_ = QueueRef(wgpuDeviceGetQueue(device));
    ctx_.instance = instance;
    ctx_.device = device;
    ctx_.queue = queueRef_;
    ctx_.timestamps = wgpuDeviceHasFeature(device, WGPUFeatureName_TimestampQuery);
    if (wgpuDeviceGetLimits(device, &ctx_.limits) != WGPUStatus_Success) ctx_.limits = WGPU_LIMITS_INIT;
    const uint32_t buffers = desc.grid == DCGRID_GRID_ADAPTIVE ? 8 : 6;  // as in dcgridQueryLimitsWebGPU
    const uint32_t available = ctx_.limits.maxStorageBuffersPerShaderStage;
    if (available != WGPU_LIMIT_U32_UNDEFINED && available > 0 && available < buffers)
      throw std::invalid_argument("The " + std::string(desc.grid == DCGRID_GRID_ADAPTIVE ? "adaptive" : "uniform") +
                                  " grid needs " + std::to_string(buffers) +
                                  " storage buffers per shader stage; the device allows " + std::to_string(available) +
                                  " (request the adapter's maxStorageBuffersPerShaderStage)");
#ifdef DCGRID_WGPU_NATIVE
    ctx_.poll = [device](bool wait) { wgpuDevicePoll(device, wait, nullptr); };
#else
    ctx_.poll = [instance](bool) { wgpuInstanceProcessEvents(instance); };
#endif
    if (desc.grid == DCGRID_GRID_ADAPTIVE)
      sim_ = std::make_unique<AdaptiveGrid>(ctx_, desc);
    else
      sim_ = std::make_unique<UniformGrid>(ctx_, desc);
    sim_->start();
  }

  ~WebGPUSimulation() override { sim_.reset(); }

  void poll() override { sim_->poll(); }
  bool ready() const override { return sim_->ready(); }
  std::string error() const override { return sim_->error(); }
  void reset() override { sim_->reset(); }
  bool step() override { return sim_->step(); }
  uint32_t stepsInFlight() override { return uint32_t(sim_->stepsInFlight()); }
  const DCGridDesc& desc() const override { return sim_->desc(); }
  void setStepParams(const DCGridStepParams& p) override { sim_->setStepParams(p); }
  void setSolids(const DCGridHostVolume* sdf) override { sim_->setSolids(sdf); }
  void setSources(const DCGridHostVolume* d, const DCGridHostVolume* v) override { sim_->setSources(d, v); }
  void setSolid(uint32_t i, const DCGridHostVolume* sdf, const DCGridSolid* s) override { sim_->setSolid(i, sdf, s); }
  void placeSolid(uint32_t i, const DCGridSolid& s) override { sim_->placeSolid(i, s); }
  void setSource(uint32_t i, const DCGridHostVolume* v, const DCGridPlacement* p) override { sim_->setSource(i, v, p); }
  void placeSource(uint32_t i, const DCGridPlacement& p) override { sim_->placeSource(i, p); }
  void setSourceField(uint32_t i, uint32_t field) override { sim_->setSourceField(i, field); }
  void updateSolid(uint32_t i, const uint32_t* o, const DCGridHostVolume& r) override { sim_->updateSolid(i, o, r); }
  void updateSource(uint32_t i, const uint32_t* o, const DCGridHostVolume& r) override { sim_->updateSource(i, o, r); }
  void setInflowMap(uint32_t face, const float* values) override { sim_->setInflowMap(face, values); }
  void setTerrain(const DCGridTerrainMap* t) override { sim_->setTerrain(t); }
  void setFields(const DCGridHostVolume* density, const DCGridHostVolume* velocity) override {
    sim_->setFields(density, velocity);
  }
  void saveState(DCGridStateCallback callback, void* userdata) override {
    sim_->saveState([callback, userdata](DCGridResult r, const std::vector<uint8_t>* state) {
      callback(r, state ? state->data() : nullptr, state ? state->size() : 0, userdata);
    });
  }
  void loadState(const void* data, uint64_t size) override {
    sim_->loadState(static_cast<const uint8_t*>(data), size_t(size));
  }
  void readField(DCGridField field, const uint32_t* size, DCGridFieldCallback callback, void* userdata) override {
    sim_->readField(field, {size[0], size[1], size[2]},
                    [callback, userdata](DCGridResult r, const DCGridHostVolume* v) { callback(r, v, userdata); });
  }
  void stats(DCGridStats& s) const override {
    sim_->stats(s);
    s.steps = sim_->steps();
  }

  FluidSimulation& sim() { return *sim_; }

 private:
  using InstanceRef = GpuHandle<WGPUInstance, wgpuInstanceRelease>;
  using DeviceRef = GpuHandle<WGPUDevice, wgpuDeviceRelease>;
  using QueueRef = GpuHandle<WGPUQueue, wgpuQueueRelease>;
  InstanceRef instanceRef_;
  DeviceRef deviceRef_;
  QueueRef queueRef_;
  GpuContext ctx_;
  std::unique_ptr<FluidSimulation> sim_;
};

WebGPUSimulation& webgpu(DCGridSimulation* sim) {
  auto* s = dynamic_cast<WebGPUSimulation*>(sim);
  if (!s) throw std::invalid_argument("Not a WebGPU simulation");
  return *s;
}
}  // namespace

struct DCGridRenderer {
  DCGridSimulation* owner;
  std::unique_ptr<Renderer> renderer;
};

extern "C" {

DCGridResult dcgridCreateWebGPU(WGPUInstance instance, WGPUDevice device, const DCGridDesc* desc,
                                DCGridSimulation** sim) {
  return guard([&] {
    if (!instance || !device || !desc || !sim) throw std::invalid_argument("dcgridCreateWebGPU needs an instance, a device and a description");
    *sim = nullptr;
    validateDesc(*desc);
    *sim = new WebGPUSimulation(instance, device, *desc);
  });
}

DCGridResult dcgridQueryLimitsWebGPU(WGPUDevice device, const DCGridDesc* desc, DCGridLimits* limits) {
  return guard([&] {
    if (!device || !desc || !limits) throw std::invalid_argument("dcgridQueryLimitsWebGPU needs a device, a description and an output");
    for (uint32_t s : desc->size)
      if (s < 8 || s > 4096) throw std::invalid_argument("Each grid dimension needs 8 to 4096 cells");
    if (desc->scalarCount > DCGRID_MAX_SCALARS) throw std::invalid_argument("Too many extra scalar fields");
    WGPULimits device_limits = WGPU_LIMITS_INIT;
    if (wgpuDeviceGetLimits(device, &device_limits) != WGPUStatus_Success) throw std::runtime_error("Cannot read the device's limits");
    uint64_t maxBuffer = UINT64_MAX;
    for (uint64_t l : {device_limits.maxStorageBufferBindingSize, device_limits.maxBufferSize})
      if (l != WGPU_LIMIT_U64_UNDEFINED && l > 0) maxBuffer = std::min(maxBuffer, l);
    *limits = AdaptiveGrid::limits(*desc, maxBuffer);
    // The uniform grid's largest buffers: velocity and temporaries (3 floats per cell), scalars
    limits->maxCells = maxBuffer / (4 * std::max<uint64_t>(3, desc->scalarCount));
    limits->storageBuffers = desc->grid == DCGRID_GRID_ADAPTIVE ? 8 : 6;
    limits->deviceStorageBuffers = device_limits.maxStorageBuffersPerShaderStage;
  });
}

DCGridResult dcgridSampleFieldWebGPU(DCGridSimulation* sim, DCGridField field, WGPUTexture target) {
  return guard([&] {
    if (!sim || !target) throw std::invalid_argument("dcgridSampleFieldWebGPU needs a field and a texture");
    validateField(sim->desc(), field);
    if (!webgpu(sim).sim().sampleField(field, target)) throw NotReady("The field pipelines are compiling");
  });
}

DCGridResult dcgridSetSolidTextureWebGPU(DCGridSimulation* sim, uint32_t index, WGPUTexture sdf, const DCGridSolid* solid) {
  return guard([&] {
    if (index >= DCGRID_MAX_SOLIDS) throw std::invalid_argument("Solids are numbered 0 to " + std::to_string(DCGRID_MAX_SOLIDS - 1));
    if (solid) validateSolid(*solid);
    webgpu(sim).sim().setSolidTexture(index, sdf, solid);
  });
}

DCGridResult dcgridSetSourceTextureWebGPU(DCGridSimulation* sim, uint32_t index, WGPUTexture volume,
                                          const DCGridPlacement* placement) {
  return guard([&] {
    if (index >= DCGRID_MAX_SOURCES) throw std::invalid_argument("Sources are numbered 0 to " + std::to_string(DCGRID_MAX_SOURCES - 1));
    if (placement) validatePlacement(*placement);
    webgpu(sim).sim().setSourceTexture(index, volume, placement);
  });
}

void dcgridFlush(DCGridSimulation* sim) {
  guard([&] { webgpu(sim).sim().flush(); });
}

void dcgridRenderSettingsDefaults(DCGridRenderSettings* s) {
  if (!s) return;
  *s = DCGridRenderSettings{};
  s->channel = DCGRID_RENDER_FLUID;
  s->solids = s->shadows = s->precise = 1;
  s->antialiasing = 1;
  s->shadowSamples = 100;
  s->ambient = .3f;
  auto set = [](float* c, float r, float g, float b) { c[0] = r, c[1] = g, c[2] = b; };
  set(s->backgroundColor, 0, 0, 0);
  set(s->floorColor, 178 / 255.f, 158 / 255.f, 135 / 255.f);
  set(s->smokeColor, .9f, .9f, .9f);
  set(s->solidColor, 107 / 255.f, 163 / 255.f, 204 / 255.f);
  set(s->solidColorTop, 107 / 255.f, 163 / 255.f, 204 / 255.f);
  s->solidColorHeight = 0;
  set(s->sunColor, 1, 1, 1);
  set(s->ambientColor, .3f, .3f, .3f);
  // domainPosition and domainRotation stay zero: the domain at the world's origin, unrotated
  s->phaseAnisotropy[0] = .83f;
  s->phaseAnisotropy[1] = -.3f;
  s->phaseBlend = .5f;
  s->phaseStrength = .15f;
  s->phaseBase = .8f;
  s->floor = s->floorPattern = 1;
  set(s->fireColor, 4, 2.24f, .6f);
  set(s->ashColor, .2f, .2f, .2f);
  set(s->rainColor, .2f, .3f, .45f);
  set(s->cloudColor, 1, 1, 1);
  s->sliceAxis = 2;
  s->slicePosition = .5f;
}

void dcgridSceneRenderSettings(uint32_t scene, DCGridRenderSettings* settings) {
  if (!settings || scene >= scenes().size()) return;
  DCGridRenderSettings defaults;
  dcgridRenderSettingsDefaults(&defaults);
  auto color = [&](const nlohmann::json& r, const char* key, float* out, const float* fallback) {
    for (int i = 0; i < 3; i++) out[i] = r.contains(key) ? float(r[key][i]) : fallback[i];
  };
  const nlohmann::json& r = scenes()[scene].value("render", nlohmann::json::object());
  color(r, "solidColor", settings->solidColor, defaults.solidColor);
  color(r, "solidColorTop", settings->solidColorTop, defaults.solidColorTop);
  settings->solidColorHeight = r.value("solidColorHeight", 0.f);
  color(r, "sunColor", settings->sunColor, defaults.sunColor);
  color(r, "ambientColor", settings->ambientColor, defaults.ambientColor);
}

DCGridResult dcgridRendererCreate(DCGridSimulation* sim, DCGridRenderer** renderer) {
  return guard([&] {
    if (!renderer) throw std::invalid_argument("dcgridRendererCreate needs an output");
    *renderer = nullptr;
    *renderer = new DCGridRenderer{sim, std::make_unique<Renderer>(webgpu(sim).sim())};
  });
}

void dcgridRendererDestroy(DCGridRenderer* renderer) { delete renderer; }

int dcgridRendererIsReady(const DCGridRenderer* renderer) { return renderer && renderer->renderer->ready() ? 1 : 0; }

DCGridResult dcgridRender(DCGridRenderer* renderer, const DCGridCamera* camera, const DCGridRenderSettings* settings,
                          WGPUTexture target) {
  return guard([&] {
    if (!renderer || !camera || !settings || !target) throw std::invalid_argument("dcgridRender needs a renderer, camera, settings and target");
    findChained(settings->nextInChain, DCGRID_STYPE_WEATHER_DESC, {}, "DCGridRenderSettings");
    Renderer& r = *renderer->renderer;
    if (!r.error().empty()) throw std::runtime_error("Render shader: " + r.error());
    FluidSimulation& sim = webgpu(renderer->owner).sim();
    if (!sim.error().empty()) throw std::runtime_error(sim.error());
    if (!r.ready() || !sim.ready()) throw NotReady("The simulation or the render pipelines are not ready");
    DCGridRenderTargets targets{};
    targets.color = target;
    r.render(*camera, *settings, targets);
  });
}

DCGridResult dcgridRenderTargets(DCGridRenderer* renderer, const DCGridCamera* camera, const DCGridRenderSettings* settings,
                                 const DCGridRenderTargets* targets) {
  return guard([&] {
    if (!renderer || !camera || !settings || !targets || !targets->color)
      throw std::invalid_argument("dcgridRenderTargets needs a renderer, camera, settings and a color target");
    findChained(settings->nextInChain, DCGRID_STYPE_WEATHER_DESC, {}, "DCGridRenderSettings");
    Renderer& r = *renderer->renderer;
    if (!r.error().empty()) throw std::runtime_error("Render shader: " + r.error());
    FluidSimulation& sim = webgpu(renderer->owner).sim();
    if (!sim.error().empty()) throw std::runtime_error(sim.error());
    if (!r.ready() || !sim.ready()) throw NotReady("The simulation or the render pipelines are not ready");
    r.render(*camera, *settings, *targets);
  });
}

DCGridResult dcgridRenderMulti(const DCGridRenderLayer* layers, uint32_t layerCount, const DCGridCamera* camera,
                               const DCGridRenderTargets* targets, uint32_t slabs) {
  return guard([&] {
    if (!layers || !camera || !targets || !targets->color)
      throw std::invalid_argument("dcgridRenderMulti needs layers, a camera and a color target");
    std::vector<Renderer::Layer> list;
    for (uint32_t i = 0; i < layerCount; i++) {
      const DCGridRenderLayer& l = layers[i];
      if (!l.renderer || !l.settings) throw std::invalid_argument("Each layer needs a renderer and settings");
      findChained(l.settings->nextInChain, DCGRID_STYPE_WEATHER_DESC, {}, "DCGridRenderSettings");
      Renderer& r = *l.renderer->renderer;
      if (!r.error().empty()) throw std::runtime_error("Render shader: " + r.error());
      FluidSimulation& sim = webgpu(l.renderer->owner).sim();
      if (!sim.error().empty()) throw std::runtime_error(sim.error());
      if (!r.ready() || !sim.ready()) throw NotReady("A simulation or its render pipelines are not ready");
      list.push_back({&r, l.settings});
    }
    Renderer::renderMulti(list, *camera, *targets, slabs);
  });
}

void dcgridRendererInvalidate(DCGridRenderer* renderer) {
  if (renderer) renderer->renderer->invalidate();
}

int dcgridRendererBusy(DCGridRenderer* renderer) { return renderer && renderer->renderer->busy() ? 1 : 0; }

uint32_t dcgridRendererInFlight(DCGridRenderer* renderer) { return renderer ? renderer->renderer->inFlight() : 0; }

}  // extern "C"
