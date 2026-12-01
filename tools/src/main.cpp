// dcgrid: the native tool on the library. Without options it opens a window (port of web/src/main.ts:
// camera, input, the settings panel and the frame loop); --benchmark, --render and --check run headless.
#include <GLFW/glfw3.h>
#if defined(__APPLE__)
#define GLFW_EXPOSE_NATIVE_COCOA
#elif defined(_WIN32)
#define GLFW_EXPOSE_NATIVE_WIN32
#else
#define GLFW_EXPOSE_NATIVE_X11
#endif
#include <GLFW/glfw3native.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_wgpu.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>

#include "benchmark.h"
#include "camera.h"
#include "dcgrid.h"
#include "device.h"
#include "simulation.h"
#include "uniformgrid.h"

namespace {

enum class GridType { DCGrid, Uniform };

struct Settings {
  int scene = 0;
  GridType gridType = GridType::DCGrid;
  int uniformRes = 128;
  int dcgridRes = 256;
  int dcgridBlocks = 40000;
  float renderScale = 0.5f;
} settings;

SimParams params;
OrbitCamera camera;

double now() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

WGPUSurface createSurface(WGPUInstance instance, GLFWwindow* window) {
  ImGui_ImplWGPU_CreateSurfaceInfo info = {};
  info.Instance = instance;
#if defined(__APPLE__)
  info.System = "cocoa";
  info.RawWindow = (void*)glfwGetCocoaWindow(window);
#elif defined(_WIN32)
  info.System = "win32";
  info.RawWindow = (void*)glfwGetWin32Window(window);
  info.RawInstance = (void*)::GetModuleHandle(nullptr);
#else
  info.System = "x11";
  info.RawWindow = (void*)glfwGetX11Window(window);
  info.RawDisplay = (void*)glfwGetX11Display();
#endif
  return ImGui_ImplWGPU_CreateWGPUSurfaceHelper(&info);
}

template <typename T>
bool comboValues(const char* label, T& value, const std::vector<std::pair<T, const char*>>& options) {
  const char* preview = "";
  for (auto& [v, name] : options)
    if (v == value) preview = name;
  bool changed = false;
  if (ImGui::BeginCombo(label, preview)) {
    for (auto& [v, name] : options)
      if (ImGui::Selectable(name, v == value)) {
        changed = v != value;
        value = v;
      }
    ImGui::EndCombo();
  }
  return changed;
}

class App {
 public:
  App();
  ~App();
  /** Runs until the window closes, or for `maxFrames` frames if positive (smoke tests). */
  void run(int maxFrames = 0);
  int iterations() const { return iteration_; }

 private:
  void configureSurface(int width, int height);
  void createBlitPipeline();
  void ensureOutImage();
  void drawFrame();

  void buildSimulation();
  void writeParams();
  void resetSimulation();
  void selectScene(int id);
  void syncGridType();
  void setChannel(RenderChannel c, bool shadows);

  void drawPanel();
  void handleInput(float dtSec);
  static void onKey(GLFWwindow* w, int key, int scancode, int action, int mods);

  GLFWwindow* window_ = nullptr;
  Device gpu_;
  WGPUSurface surface_ = nullptr;
  WGPUTextureFormat format_ = WGPUTextureFormat_BGRA8Unorm;
  int width_ = 0, height_ = 0;
  std::unique_ptr<RenderLayouts> layouts_;

  // Blit of the raymarched image over the background color (blit.wgsl)
  WGPURenderPipeline blitPipeline_ = nullptr;
  std::unique_ptr<Buffer> backgroundBuffer_;
  Sampler blitSampler_;
  BindGroup blitGroup_;
  std::unique_ptr<Texture> out_;

  // Simulation state
  std::unique_ptr<FluidSimulation> sim_;
  bool paused_ = false;
  /** Steps submitted and not yet seen finished; the next step is recorded while one still runs. */
  int stepsInFlight_ = 0;
  bool buildRequested_ = true;
  bool buildStatusShown_ = false;
  bool resetRequested_ = false;
  int iteration_ = 0;
  double stepsPerSecond_ = 0, renderFps_ = 0;
  double lastStepEnd_ = 0, lastRender_ = 0;
  bool dirty_ = true;
  SimParams lightParams_;
  std::array<float, 7> lastView_{};
  const std::string status_ = "Building simulation…";
  std::string error_;

  bool dragging_ = false;
  double dragX_ = 0, dragY_ = 0;
};

App::App() {
  applySceneDefaults(params, SCENES[settings.scene]);
  params.shadowSamples = 32;
  camera = frameScene(SCENES[settings.scene]);

  if (!glfwInit()) throw std::runtime_error("glfwInit failed");
  glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
  window_ = glfwCreateWindow(1440, 900, "DCGrid", nullptr, nullptr);
  if (!window_) throw std::runtime_error("Could not create a window");
  glfwSetWindowUserPointer(window_, this);

  surface_ = createSurface(gpu_.instance, window_);
  if (!surface_) throw std::runtime_error("Could not create a WebGPU surface");
  gpu_.create(surface_);
  layouts_ = std::make_unique<RenderLayouts>(gpu_.ctx);

  WGPUSurfaceCapabilities caps = WGPU_SURFACE_CAPABILITIES_INIT;
  wgpuSurfaceGetCapabilities(surface_, gpu_.adapter, &caps);
  format_ = caps.formatCount > 0 ? caps.formats[0] : WGPUTextureFormat_BGRA8Unorm;
  for (size_t i = 0; i < caps.formatCount; i++)
    if (caps.formats[i] == WGPUTextureFormat_BGRA8Unorm || caps.formats[i] == WGPUTextureFormat_RGBA8Unorm) {
      format_ = caps.formats[i];
      break;
    }
  wgpuSurfaceCapabilitiesFreeMembers(caps);
  int w, h;
  glfwGetFramebufferSize(window_, &w, &h);
  configureSurface(w, h);
  createBlitPipeline();

  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImGui::StyleColorsDark();
  ImGui_ImplGlfw_InitForOther(window_, true);
  ImGui_ImplWGPU_InitInfo init;
  init.Device = gpu_.device;
  init.NumFramesInFlight = 3;
  init.RenderTargetFormat = format_;
  ImGui_ImplWGPU_Init(&init);
  glfwSetKeyCallback(window_, onKey);
  glfwSetScrollCallback(window_, [](GLFWwindow* w, double dx, double dy) {
    ImGui_ImplGlfw_ScrollCallback(w, dx, dy);
    if (ImGui::GetIO().WantCaptureMouse) return;
    camera.distance = std::clamp(camera.distance * std::exp(float(-dy) * 0.1f), 1000.f, 200000.f);
  });
}

App::~App() {
  sim_.reset();
  gpu_.ctx.poll(true);
  ImGui_ImplWGPU_Shutdown();
  ImGui_ImplGlfw_Shutdown();
  ImGui::DestroyContext();
  out_.reset();
  blitGroup_.reset();
  backgroundBuffer_.reset();
  if (blitPipeline_) wgpuRenderPipelineRelease(blitPipeline_);
  layouts_.reset();
  if (surface_) {
    wgpuSurfaceUnconfigure(surface_);
    wgpuSurfaceRelease(surface_);
  }
  glfwDestroyWindow(window_);
  glfwTerminate();
}

void App::configureSurface(int width, int height) {
  width_ = width;
  height_ = height;
  WGPUSurfaceConfiguration config = WGPU_SURFACE_CONFIGURATION_INIT;
  config.device = gpu_.device;
  config.format = format_;
  config.usage = WGPUTextureUsage_RenderAttachment;
  config.width = uint32_t(width);
  config.height = uint32_t(height);
  config.presentMode = WGPUPresentMode_Fifo;
  config.alphaMode = WGPUCompositeAlphaMode_Auto;
  wgpuSurfaceConfigure(surface_, &config);
}

void App::createBlitPipeline() {
  WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
  wgsl.code = sv(embeddedFile("blit.wgsl"));
  WGPUShaderModuleDescriptor moduleDesc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  moduleDesc.nextInChain = &wgsl.chain;
  ShaderModule module(wgpuDeviceCreateShaderModule(gpu_.device, &moduleDesc));
  WGPUColorTargetState target = WGPU_COLOR_TARGET_STATE_INIT;
  target.format = format_;
  WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
  fragment.module = module;
  fragment.entryPoint = sv("fs");
  fragment.targetCount = 1;
  fragment.targets = &target;
  WGPURenderPipelineDescriptor desc = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
  desc.vertex.module = module;
  desc.vertex.entryPoint = sv("vs");
  desc.fragment = &fragment;
  desc.primitive.topology = WGPUPrimitiveTopology_TriangleList;
  blitPipeline_ = wgpuDeviceCreateRenderPipeline(gpu_.device, &desc);
  backgroundBuffer_ = std::make_unique<Buffer>(gpu_.ctx, 16, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
  WGPUSamplerDescriptor s = WGPU_SAMPLER_DESCRIPTOR_INIT;
  s.magFilter = WGPUFilterMode_Linear;
  s.minFilter = WGPUFilterMode_Linear;
  blitSampler_ = Sampler(wgpuDeviceCreateSampler(gpu_.device, &s));
}

void App::ensureOutImage() {
  const uint32_t w = std::max(1u, uint32_t(width_ * settings.renderScale));
  const uint32_t h = std::max(1u, uint32_t(height_ * settings.renderScale));
  if (out_ && out_->extent.width == w && out_->extent.height == h) return;
  if (sim_) sim_->waitIdle();
  out_ = std::make_unique<Texture>(gpu_.ctx, WGPUTextureDimension_2D, WGPUTextureFormat_RGBA8Unorm, WGPUExtent3D{w, h, 1},
                                   WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding);
  WGPUBindGroupEntry entries[3] = {WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT};
  entries[0].binding = 0;
  entries[0].textureView = out_->view;
  entries[1].binding = 1;
  entries[1].sampler = blitSampler_;
  entries[2].binding = 2;
  entries[2].buffer = backgroundBuffer_->buffer;
  BindGroupLayout layout(wgpuRenderPipelineGetBindGroupLayout(blitPipeline_, 0));
  WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  desc.layout = layout;
  desc.entryCount = 3;
  desc.entries = entries;
  blitGroup_ = BindGroup(wgpuDeviceCreateBindGroup(gpu_.device, &desc));
  dirty_ = true;
}

void App::writeParams() { sim_->writeParams(params, cameraState(camera, out_->extent.width, out_->extent.height)); }

void App::buildSimulation() {
  error_.clear();
  sim_.reset();
  stepsInFlight_ = 0;
  try {
    std::unique_ptr<FluidSimulation> s;
    if (settings.gridType == GridType::Uniform) {
      setDomain(params, SCENES[settings.scene], settings.uniformRes);
      s = std::make_unique<UniformGridSimulation>(gpu_.ctx, *layouts_, params);
    } else {
      setDomain(params, SCENES[settings.scene], settings.dcgridRes);
      s = std::make_unique<DCGridSimulation>(gpu_.ctx, *layouts_, params, uint32_t(settings.dcgridBlocks));
    }
    sim_ = std::move(s);
    writeParams();
    sim_->reset();
    iteration_ = 0;
    lastStepEnd_ = 0;
    dirty_ = true;
  } catch (const std::exception& e) {
    sim_.reset();
    error_ = e.what();
    std::cerr << error_ << "\n";
  }
}

void App::resetSimulation() {
  if (!sim_) return;
  sim_->waitIdle();
  stepsInFlight_ = 0;
  writeParams();
  sim_->reset();
  iteration_ = 0;
  lastStepEnd_ = 0;
  dirty_ = true;
}

void App::syncGridType() {
  // Weather scenes need DCGrid's terrain surface buffer
  if (SCENES[settings.scene].weather) settings.gridType = GridType::DCGrid;
}

void App::selectScene(int id) {
  settings.scene = id;
  applySceneDefaults(params, SCENES[id]);
  syncGridType();
  camera = frameScene(SCENES[id]);
  buildRequested_ = true;
}

void App::setChannel(RenderChannel c, bool shadows) {
  params.renderChannel = c;
  params.renderShadows = shadows;
}

void App::drawPanel() {
  ImGui::SetNextWindowPos({12, 12}, ImGuiCond_FirstUseEver);
  ImGui::SetNextWindowSize({330, 0}, ImGuiCond_FirstUseEver);
  ImGui::Begin("DCGrid", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
  ImGui::PushItemWidth(170);

  if (ImGui::Button(paused_ ? "Run" : "Pause", {70, 0})) paused_ = !paused_;
  ImGui::SameLine();
  if (ImGui::Button("Step", {70, 0}) && sim_ && stepsInFlight_ == 0) {
    paused_ = true;
    writeParams();
    sim_->step();
    stepsInFlight_++;
  }
  ImGui::SameLine();
  if (ImGui::Button("Reset", {70, 0})) resetRequested_ = true;

  int scene = settings.scene;
  std::vector<std::pair<int, const char*>> scenes;
  for (auto& s : SCENES) scenes.push_back({int(s.id), s.name.c_str()});
  if (comboValues("Scene", scene, scenes)) selectScene(scene);

  const bool weather = SCENES[settings.scene].weather.has_value();
  std::vector<std::pair<GridType, const char*>> grids = {{GridType::DCGrid, "DCGrid (adaptive)"}};
  if (!weather) grids.push_back({GridType::Uniform, "Uniform"});
  if (comboValues("Grid", settings.gridType, grids)) buildRequested_ = true;
  comboValues<Criterion>("Adaptivity", params.criterion,
                         {{Criterion::Vorticity, "Vorticity"},
                          {Criterion::Smoke, "Smoke density"},
                          {Criterion::Static, "Static (distance to focus)"}});
  ImGui::Checkbox("Additional solids", &params.enableAdditionalSolids);
  ImGui::SliderFloat("Timestep", &params.dt, 0, 60, "%.0f s");
  ImGui::SliderFloat("Wind", &params.windX, 0, 20, "%.0f m/s");
  ImGui::SliderFloat("Emission velocity", &params.velocityEmissionRate, 0, 500, "%.0f m/s");

  if (comboValues("Uniform resolution", settings.uniformRes, {{64, "64 cells / 10 km"}, {128, "128 cells / 10 km"}, {192, "192 cells / 10 km"}}) &&
      settings.gridType == GridType::Uniform)
    buildRequested_ = true;
  if (comboValues("DCGrid resolution", settings.dcgridRes, {{128, "128 cells / 10 km"}, {256, "256 cells / 10 km"}, {512, "512 cells / 10 km"}}) &&
      settings.gridType == GridType::DCGrid)
    buildRequested_ = true;
  if (comboValues("DCGrid blocks", settings.dcgridBlocks,
                  {{20000, "20,000 (1.3M cells)"}, {40000, "40,000 (2.6M cells)"}, {80000, "80,000 (5.1M cells)"}}) &&
      settings.gridType == GridType::DCGrid)
    buildRequested_ = true;

  ImGui::SeparatorText("Rendering");
  int channel = int(params.renderChannel);
  const std::pair<int, const char*> channels[] = {
      {0, "Default"}, {1, "Density"}, {2, "Velocity"}, {4, "Resolution"}, {3, "Fluidity"}};
  for (size_t i = 0; i < 5; i++) {
    if (i % 3) ImGui::SameLine();
    ImGui::RadioButton(channels[i].second, &channel, channels[i].first);
  }
  params.renderChannel = RenderChannel(channel);
  ImGui::Checkbox("Render solids", &params.renderSolids);
  ImGui::Checkbox("Render shadows", &params.renderShadows);
  ImGui::Checkbox("Render precise", &params.renderPrecise);
  ImGui::SliderInt("AA", &params.aaSamples, 1, 8, "%d×");
  ImGui::SliderInt("Shadow samples", &params.shadowSamples, 4, 100);
  ImGui::SliderFloat("Render scale", &settings.renderScale, 0.25f, 1, "%.2f");
  ImGui::ColorEdit3("Background", params.backgroundColor.data(), ImGuiColorEditFlags_NoInputs);
  ImGui::SameLine();
  ImGui::ColorEdit3("Smoke", params.smokeColor.data(), ImGuiColorEditFlags_NoInputs);
  ImGui::ColorEdit3("Scene", params.sceneColor.data(), ImGuiColorEditFlags_NoInputs);
  ImGui::SameLine();
  ImGui::ColorEdit3("Floor", params.floorColor.data(), ImGuiColorEditFlags_NoInputs);

  ImGui::Separator();
  if (!error_.empty()) {
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1, 0.4f, 0.4f, 1));
    ImGui::TextWrapped("%s", error_.c_str());
    ImGui::PopStyleColor();
  } else if (buildRequested_ || !sim_) {
    ImGui::TextUnformatted(status_.c_str());
  } else {
    ImGui::TextUnformatted(sim_->name());
    ImGui::Text("Iteration %d%s", iteration_, paused_ ? " (paused)" : "");
    ImGui::Text("%.0f renders/s · %.1f steps/s", renderFps_, paused_ ? 0.0 : stepsPerSecond_);
    for (auto& line : sim_->stats()) ImGui::TextUnformatted(line.c_str());
    ImGui::TextDisabled("%s", gpu_.adapterName.c_str());
  }
  ImGui::PopItemWidth();
  ImGui::End();
}

void App::onKey(GLFWwindow* w, int key, int scancode, int action, int mods) {
  ImGui_ImplGlfw_KeyCallback(w, key, scancode, action, mods);
  auto* app = static_cast<App*>(glfwGetWindowUserPointer(w));
  if (action != GLFW_PRESS || ImGui::GetIO().WantCaptureKeyboard) return;
  switch (key) {
    case GLFW_KEY_SPACE: app->paused_ = !app->paused_; break;
    case GLFW_KEY_H: app->resetRequested_ = true; break;
    case GLFW_KEY_N:
      if (!SCENES[settings.scene].weather) {
        settings.gridType = settings.gridType == GridType::DCGrid ? GridType::Uniform : GridType::DCGrid;
        app->buildRequested_ = true;
      }
      break;
    case GLFW_KEY_T: params.renderSolids = !params.renderSolids; break;
    case GLFW_KEY_1: app->setChannel(RenderChannel::Fluid, true); break;
    case GLFW_KEY_2: app->setChannel(RenderChannel::Density, false); break;
    case GLFW_KEY_3: app->setChannel(RenderChannel::Velocity, false); break;
    case GLFW_KEY_4: app->setChannel(RenderChannel::Fluidity, false); break;
    case GLFW_KEY_5: app->setChannel(RenderChannel::Resolution, false); break;
    default: break;
  }
}

void App::handleInput(float dtSec) {
  ImGuiIO& io = ImGui::GetIO();
  // Mouse orbit
  double x, y;
  glfwGetCursorPos(window_, &x, &y);
  bool down = glfwGetMouseButton(window_, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
  if (down && !dragging_ && !io.WantCaptureMouse) {
    dragging_ = true;
    dragX_ = x;
    dragY_ = y;
  }
  if (!down) dragging_ = false;
  if (dragging_) {
    camera.yaw -= float(x - dragX_) * 0.005f;
    camera.pitch = std::clamp(camera.pitch + float(y - dragY_) * 0.005f, -1.5f, 1.5f);
    dragX_ = x;
    dragY_ = y;
  }

  // WASD moves the target
  if (io.WantCaptureKeyboard) return;
  CameraState cam = cameraState(camera, 1, 1);
  float speed = camera.distance * 0.6f * dtSec;
  float fl = std::hypot(cam.forward[0], cam.forward[2]);
  Vec3 flat = fl > 0 ? Vec3{cam.forward[0] / fl, 0, cam.forward[2] / fl} : Vec3{0, 0, 0};
  auto move = [&](const Vec3& dir, float s) {
    for (int i = 0; i < 3; i++) camera.target[i] += dir[i] * s;
  };
  if (glfwGetKey(window_, GLFW_KEY_W) == GLFW_PRESS) move(flat, speed);
  if (glfwGetKey(window_, GLFW_KEY_S) == GLFW_PRESS) move(flat, -speed);
  if (glfwGetKey(window_, GLFW_KEY_D) == GLFW_PRESS) move(cam.right, speed);
  if (glfwGetKey(window_, GLFW_KEY_A) == GLFW_PRESS) move(cam.right, -speed);
}

void App::drawFrame() {
  WGPUSurfaceTexture surfaceTexture = WGPU_SURFACE_TEXTURE_INIT;
  wgpuSurfaceGetCurrentTexture(surface_, &surfaceTexture);
  if (ImGui_ImplWGPU_IsSurfaceStatusError(surfaceTexture.status)) {
    if (surfaceTexture.texture) wgpuTextureRelease(surfaceTexture.texture);
    configureSurface(width_, height_);
    return;
  }
  TextureView view(wgpuTextureCreateView(surfaceTexture.texture, nullptr));

  const float background[4] = {params.backgroundColor[0], params.backgroundColor[1], params.backgroundColor[2], 1};
  wgpuQueueWriteBuffer(gpu_.queue, backgroundBuffer_->buffer, 0, background, sizeof background);

  WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(gpu_.device, nullptr);
  WGPURenderPassColorAttachment color = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
  color.view = view;
  color.loadOp = WGPULoadOp_Clear;
  color.storeOp = WGPUStoreOp_Store;
  color.clearValue = {0, 0, 0, 1};
  WGPURenderPassDescriptor passDesc = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
  passDesc.colorAttachmentCount = 1;
  passDesc.colorAttachments = &color;
  WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(encoder, &passDesc);
  if (sim_ && !buildRequested_) {
    wgpuRenderPassEncoderSetPipeline(pass, blitPipeline_);
    wgpuRenderPassEncoderSetBindGroup(pass, 0, blitGroup_, 0, nullptr);
    wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
  }
  ImGui_ImplWGPU_RenderDrawData(ImGui::GetDrawData(), pass);
  wgpuRenderPassEncoderEnd(pass);
  wgpuRenderPassEncoderRelease(pass);
  WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
  wgpuQueueSubmit(gpu_.queue, 1, &commands);
  wgpuCommandBufferRelease(commands);
  wgpuCommandEncoderRelease(encoder);
  wgpuSurfacePresent(surface_);
  wgpuTextureRelease(surfaceTexture.texture);
}

void App::run(int maxFrames) {
  double lastFrame = now();
  for (int frame = 0; !glfwWindowShouldClose(window_) && (maxFrames <= 0 || frame < maxFrames); frame++) {
    glfwPollEvents();
    int w, h;
    glfwGetFramebufferSize(window_, &w, &h);
    if (w == 0 || h == 0) {
      glfwWaitEvents();
      continue;
    }
    if (w != width_ || h != height_) configureSurface(w, h);

    double t = now();
    float dtSec = float(std::min(0.1, t - lastFrame));
    lastFrame = t;
    handleInput(dtSec);
    ensureOutImage();

    // A build blocks for a moment, so show the status first and build on the next frame
    if (buildRequested_ && buildStatusShown_) {
      buildSimulation();
      buildRequested_ = buildStatusShown_ = false;
    } else if (buildRequested_) {
      buildStatusShown_ = true;
    }
    if (resetRequested_) {
      resetRequested_ = false;
      resetSimulation();
    }

    if (sim_ && !buildRequested_) {
      const int inFlight = sim_->stepsInFlight();
      for (; stepsInFlight_ > inFlight; stepsInFlight_--) {
        iteration_++;
        dirty_ = true;
        double end = now();
        if (lastStepEnd_ > 0) stepsPerSecond_ = stepsPerSecond_ * 0.9 + (1 / std::max(1e-3, end - lastStepEnd_)) * 0.1;
        lastStepEnd_ = end;
      }
      // Settings that affect lighting invalidate the light volume
      if (!(params == lightParams_)) {
        lightParams_ = params;
        sim_->invalidateLight();
        dirty_ = true;
      }
      std::array<float, 7> view = {camera.target[0], camera.target[1], camera.target[2], camera.distance,
                                   camera.yaw,       camera.pitch,     float(out_->extent.width)};
      if (view != lastView_) {
        lastView_ = view;
        dirty_ = true;
      }
      // Keep a second step queued so the GPU does not idle while the next one is recorded
      if (!paused_ && stepsInFlight_ < 2) {
        writeParams();
        sim_->step();
        stepsInFlight_++;
      }
      // Only raymarch when something changed, and keep at most one raymarch in flight
      if (dirty_ && !sim_->rendering()) {
        dirty_ = false;
        writeParams();
        sim_->render(*out_);
        double r = now();
        if (lastRender_ > 0) renderFps_ = renderFps_ * 0.9 + (1 / std::max(1e-3, r - lastRender_)) * 0.1;
        lastRender_ = r;
      }
    }

    ImGui_ImplWGPU_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    drawPanel();
    ImGui::Render();
    drawFrame();
  }
}

void usage() {
  std::printf(
      "Usage: dcgrid                                 interactive window\n"
      "       dcgrid --check                         check the device and the params layout\n"
      "       dcgrid --benchmark [--profile] [--steps n] [--renders n] [--cooldown s] [--config i] [--dump dir]\n"
      "       dcgrid --render [--scene name|i] [--grid dcgrid|uniform] [--res d] [--blocks n] [--steps n]\n"
      "                       [--every n] [--out dir] [--size WxH]\n");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "--help" || mode == "-h") {
      usage();
      return 0;
    }
    if (mode == "--check") {
      Device gpu;
      gpu.create();
      std::printf("%s: params layout matches the shader compiler (%zu bytes)\n", gpu.adapterName.c_str(), paramsSize());
      return 0;
    }
    if (mode == "--benchmark" || mode == "--render") {
      BenchmarkOptions options;
      RenderOptions render;
      for (int i = 2; i < argc; i++) {
        std::string key = argv[i];
        if (key == "--profile") {
          options.profile = true;
          continue;
        }
        if (i + 1 >= argc) {
          std::fprintf(stderr, "Missing value for %s\n", key.c_str());
          return 1;
        }
        const std::string value = argv[++i];
        if (key == "--steps") options.steps = render.steps = std::atoi(value.c_str());
        else if (key == "--renders") options.renders = std::atoi(value.c_str());
        else if (key == "--cooldown") options.cooldownSeconds = std::atof(value.c_str());
        else if (key == "--config") options.config = std::atoi(value.c_str());
        else if (key == "--dump") options.dump = value;
        else if (key == "--scene") render.scene = value;
        else if (key == "--grid") render.dcgrid = value != "uniform";
        else if (key == "--res") render.resolution = std::atoi(value.c_str());
        else if (key == "--blocks") render.blocks = uint32_t(std::atoi(value.c_str()));
        else if (key == "--every") render.every = std::atoi(value.c_str());
        else if (key == "--out") render.out = value;
        else if (key == "--size") std::sscanf(value.c_str(), "%ux%u", &render.width, &render.height);
        else {
          std::fprintf(stderr, "Unknown option %s\n", key.c_str());
          usage();
          return 1;
        }
      }
      return mode == "--benchmark" ? runBenchmark(options) : runRender(render);
    }
    int maxFrames = 0;
    if (mode == "--frames" && argc > 2) maxFrames = std::atoi(argv[2]);
    else if (!mode.empty()) {
      usage();
      return 1;
    }
    App app;
    app.run(maxFrames);
    std::printf("%d iterations\n", app.iterations());
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
