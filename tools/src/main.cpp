// dcgrid: the native tool on the library's C API. Without options it opens a window (camera, input,
// the settings panel and the frame loop); --benchmark, --render and --check run headless.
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
#include <cstring>
#include <iostream>
#include <memory>

#include "benchmark.h"
#include "camera.h"
#include "device.h"
#include "layout.h"
#include "params.h"
#include "session.h"

namespace {

struct Settings {
  uint32_t scene = 0;
  DCGridGrid grid = DCGRID_GRID_ADAPTIVE;
  int uniformRes = 128;
  int dcgridRes = 256;
  int dcgridBlocks = 40000;
  float renderScale = 0.5f;
  DCGridCriterion criterion = DCGRID_CRITERION_VORTICITY;
  bool solids = true;
  // Step settings the panel changes (reset from the scene when it changes)
  float dt = 3, wind = 0, emission = 0;
} settings;

DCGridRenderSettings render;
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

/** The scene's inflow faces: the emission slider scales their velocity. */
float sceneEmission(const DCGridDesc& d) {
  for (const DCGridFace& f : d.faces)
    if (f.type == DCGRID_FACE_INFLOW) return std::sqrt(f.velocity[0] * f.velocity[0] + f.velocity[1] * f.velocity[1] + f.velocity[2] * f.velocity[2]);
  return 0;
}

bool isWeather(uint32_t scene) {
  DCGridDesc d;
  dcgridDescDefaults(&d);
  dcgridSceneDescribe(scene, 64, &d, nullptr);
  return d.nextInChain != nullptr;  // a DCGridWeatherDesc
}

class App {
 public:
  App();
  ~App();
  /** Runs until the window closes, or for `maxFrames` frames if positive (smoke tests). */
  void run(int maxFrames = 0);
  uint64_t iterations() const { return iteration_; }

 private:
  void configureSurface(int width, int height);
  void createBlitPipeline();
  void ensureOutImage();
  void drawFrame();

  void buildSimulation();
  void applyStepSettings();
  void applyScene();
  void selectScene(uint32_t id);
  void setChannel(DCGridRenderChannel c, bool shadows);

  void drawPanel();
  void handleInput(float dtSec);
  static void onKey(GLFWwindow* w, int key, int scancode, int action, int mods);

  GLFWwindow* window_ = nullptr;
  Device gpu_;
  WGPUSurface surface_ = nullptr;
  WGPUTextureFormat format_ = WGPUTextureFormat_BGRA8Unorm;
  int width_ = 0, height_ = 0;

  // Blit of the raymarched image over the background color (blit.wgsl)
  WGPURenderPipeline blitPipeline_ = nullptr;
  std::unique_ptr<Buffer> backgroundBuffer_;
  Sampler blitSampler_;
  BindGroup blitGroup_;
  std::unique_ptr<Texture> out_;

  std::unique_ptr<Session> session_;
  bool paused_ = false;
  /** Steps submitted and not yet seen finished; the next step is recorded while one still runs. */
  uint32_t stepsInFlight_ = 0;
  bool buildRequested_ = true;
  bool rendered_ = false;
  uint64_t iteration_ = 0;
  double stepsPerSecond_ = 0, renderFps_ = 0;
  double lastStepEnd_ = 0, lastRender_ = 0;
  bool dirty_ = true;
  DCGridRenderSettings lastRender{};
  std::array<float, 7> lastView_{};
  std::string error_;

  bool dragging_ = false;
  double dragX_ = 0, dragY_ = 0;
};

App::App() {
  dcgridRenderSettingsDefaults(&render);
  render.shadowSamples = 32;
  selectScene(0);

  if (!glfwInit()) throw std::runtime_error("glfwInit failed");
  glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
  window_ = glfwCreateWindow(1440, 900, "DCGrid", nullptr, nullptr);
  if (!window_) throw std::runtime_error("Could not create a window");
  glfwSetWindowUserPointer(window_, this);

  surface_ = createSurface(gpu_.instance, window_);
  if (!surface_) throw std::runtime_error("Could not create a WebGPU surface");
  gpu_.create(surface_);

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
  session_.reset();
  ImGui_ImplWGPU_Shutdown();
  ImGui_ImplGlfw_Shutdown();
  ImGui::DestroyContext();
  out_.reset();
  blitGroup_.reset();
  backgroundBuffer_.reset();
  if (blitPipeline_) wgpuRenderPipelineRelease(blitPipeline_);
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
  rendered_ = false;
  dirty_ = true;
}

void App::buildSimulation() {
  error_.clear();
  session_.reset();
  stepsInFlight_ = 0;
  iteration_ = 0;
  lastStepEnd_ = 0;
  rendered_ = false;
  dirty_ = true;
  try {
    SessionOptions o;
    o.scene = settings.scene;
    o.grid = settings.grid;
    o.resolution = uint32_t(settings.grid == DCGRID_GRID_UNIFORM ? settings.uniformRes : settings.dcgridRes);
    o.blocks = uint32_t(settings.dcgridBlocks);
    o.criterion = settings.criterion;
    o.solids = settings.solids;
    session_ = std::make_unique<Session>(gpu_, o);
    applyStepSettings();
  } catch (const std::exception& e) {
    session_.reset();
    error_ = e.what();
    std::cerr << error_ << "\n";
  }
}

/** Copies the panel's step settings into the session (the scene's inflow maps follow the emission). */
void App::applyStepSettings() {
  if (!session_) return;
  DCGridStepParams& p = session_->stepParams;
  p.dt = settings.dt;
  p.criterion = settings.criterion;
  // The wind is a weather setting (ignored by other scenes)
  DCGridWeatherStepParams weather{};
  weather.chain.sType = DCGRID_STYPE_WEATHER_STEP_PARAMS;
  DCGridStepParams current{};
  current.nextInChain = &weather.chain;
  dcgridGetStepParams(session_->sim(), &current);
  weather.wind[0] = settings.wind;
  // Inflow directions come from the scene, so an emission of 0 can be raised again
  DCGridDesc scene;
  dcgridDescDefaults(&scene);
  check(dcgridSceneDescribe(settings.scene, 64, &scene, nullptr));
  for (int i = 0; i < 6; i++) {
    const float* dir = scene.faces[i].velocity;
    const float v = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    if (p.faces[i].type != DCGRID_FACE_INFLOW || v == 0) continue;
    for (int c = 0; c < 3; c++) p.faces[i].velocity[c] = dir[c] * settings.emission / v;
  }
  p.nextInChain = &weather.chain;
  const DCGridResult result = dcgridSetStepParams(session_->sim(), &p);
  p.nextInChain = nullptr;
  check(result);
}

/** Uploads the scene's solids and inflow maps (from the current step parameters). */
void App::applyScene() {
  check(dcgridSceneApply(session_->sim(), settings.scene));
  if (!settings.solids) check(dcgridSetSolids(session_->sim(), nullptr));
  dirty_ = true;
}

void App::selectScene(uint32_t id) {
  settings.scene = id;
  DCGridDesc d;
  dcgridDescDefaults(&d);
  check(dcgridSceneDescribe(id, 64, &d, nullptr));
  settings.dt = d.dt;
  settings.wind = d.nextInChain ? reinterpret_cast<const DCGridWeatherDesc*>(d.nextInChain)->wind[0] : 0;
  settings.emission = sceneEmission(d);
  // Weather scenes need DCGrid's terrain surface buffer
  if (d.nextInChain) settings.grid = DCGRID_GRID_ADAPTIVE;
  dcgridSceneRenderSettings(id, &render);
  DCGridSceneView view;
  check(dcgridSceneDescribe(id, 64, &d, &view));
  camera = frameScene(view);
  buildRequested_ = true;
}

void App::setChannel(DCGridRenderChannel c, bool shadows) {
  render.channel = c;
  render.shadows = shadows;
}

bool checkbox(const char* label, uint32_t& value) {
  bool b = value != 0;
  const bool changed = ImGui::Checkbox(label, &b);
  value = b ? 1 : 0;
  return changed;
}

void App::drawPanel() {
  ImGui::SetNextWindowPos({12, 12}, ImGuiCond_FirstUseEver);
  ImGui::SetNextWindowSize({330, 0}, ImGuiCond_FirstUseEver);
  ImGui::Begin("DCGrid", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
  ImGui::PushItemWidth(170);
  const bool ready = session_ && session_->ready();

  if (ImGui::Button(paused_ ? "Run" : "Pause", {70, 0})) paused_ = !paused_;
  ImGui::SameLine();
  if (ImGui::Button("Step", {70, 0}) && ready && stepsInFlight_ == 0) {
    paused_ = true;
    session_->step();
    stepsInFlight_++;
  }
  ImGui::SameLine();
  if (ImGui::Button("Reset", {70, 0}) && session_) {
    session_->reset();
    stepsInFlight_ = 0;
    iteration_ = 0;
  }

  uint32_t scene = settings.scene;
  std::vector<std::pair<uint32_t, const char*>> scenes;
  for (uint32_t i = 0; i < dcgridSceneCount(); i++) scenes.push_back({i, dcgridSceneName(i)});
  if (comboValues("Scene", scene, scenes)) selectScene(scene);

  std::vector<std::pair<DCGridGrid, const char*>> grids = {{DCGRID_GRID_ADAPTIVE, "DCGrid (adaptive)"}};
  if (!isWeather(settings.scene)) grids.push_back({DCGRID_GRID_UNIFORM, "Uniform"});
  if (comboValues("Grid", settings.grid, grids)) buildRequested_ = true;
  bool stepChanged = comboValues<DCGridCriterion>("Adaptivity", settings.criterion,
                                                  {{DCGRID_CRITERION_VORTICITY, "Vorticity"},
                                                   {DCGRID_CRITERION_DENSITY, "Smoke density"},
                                                   {DCGRID_CRITERION_STATIC, "Static (distance to focus)"}});
  if (ImGui::Checkbox("Solids", &settings.solids) && session_) applyScene();
  stepChanged |= ImGui::SliderFloat("Timestep", &settings.dt, 0.1f, 60, "%.1f s");
  stepChanged |= ImGui::SliderFloat("Wind", &settings.wind, 0, 20, "%.0f m/s");
  stepChanged |= ImGui::SliderFloat("Emission velocity", &settings.emission, 0, 500, "%.0f m/s");
  if (stepChanged && session_) applyStepSettings();

  if (comboValues("Uniform resolution", settings.uniformRes, {{64, "64 cells / 10 km"}, {128, "128 cells / 10 km"}, {192, "192 cells / 10 km"}}) &&
      settings.grid == DCGRID_GRID_UNIFORM)
    buildRequested_ = true;
  if (comboValues("DCGrid resolution", settings.dcgridRes, {{128, "128 cells / 10 km"}, {256, "256 cells / 10 km"}, {512, "512 cells / 10 km"}}) &&
      settings.grid == DCGRID_GRID_ADAPTIVE)
    buildRequested_ = true;
  if (comboValues("DCGrid blocks", settings.dcgridBlocks,
                  {{20000, "20,000 (1.3M cells)"}, {40000, "40,000 (2.6M cells)"}, {80000, "80,000 (5.1M cells)"}}) &&
      settings.grid == DCGRID_GRID_ADAPTIVE)
    buildRequested_ = true;

  ImGui::SeparatorText("Rendering");
  int channel = int(render.channel);
  const std::pair<int, const char*> channels[] = {
      {0, "Default"}, {1, "Density"}, {2, "Velocity"}, {4, "Resolution"}, {3, "Fluidity"}};
  for (size_t i = 0; i < 5; i++) {
    if (i % 3) ImGui::SameLine();
    ImGui::RadioButton(channels[i].second, &channel, channels[i].first);
  }
  render.channel = DCGridRenderChannel(channel);
  checkbox("Render solids", render.solids);
  checkbox("Render shadows", render.shadows);
  checkbox("Render precise", render.precise);
  int aa = int(render.antialiasing), shadowSamples = int(render.shadowSamples);
  ImGui::SliderInt("AA", &aa, 1, 8, "%d×");
  ImGui::SliderInt("Shadow samples", &shadowSamples, 4, 100);
  render.antialiasing = uint32_t(aa);
  render.shadowSamples = uint32_t(shadowSamples);
  ImGui::SliderFloat("Render scale", &settings.renderScale, 0.25f, 1, "%.2f");
  ImGui::ColorEdit3("Background", render.backgroundColor, ImGuiColorEditFlags_NoInputs);
  ImGui::SameLine();
  ImGui::ColorEdit3("Smoke", render.smokeColor, ImGuiColorEditFlags_NoInputs);
  ImGui::ColorEdit3("Solids", render.solidColor, ImGuiColorEditFlags_NoInputs);
  ImGui::SameLine();
  ImGui::ColorEdit3("Floor", render.floorColor, ImGuiColorEditFlags_NoInputs);

  ImGui::Separator();
  if (!error_.empty()) {
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1, 0.4f, 0.4f, 1));
    ImGui::TextWrapped("%s", error_.c_str());
    ImGui::PopStyleColor();
  } else if (!ready) {
    ImGui::TextUnformatted("Building simulation…");
  } else {
    DCGridStats s;
    dcgridGetStats(session_->sim(), &s);
    ImGui::TextUnformatted(s.grid == DCGRID_GRID_ADAPTIVE ? "DCGrid (adaptive)" : "Uniform grid");
    ImGui::Text("Iteration %llu%s", (unsigned long long)iteration_, paused_ ? " (paused)" : "");
    ImGui::Text("%.0f renders/s · %.1f steps/s", renderFps_, paused_ ? 0.0 : stepsPerSecond_);
    if (s.grid == DCGRID_GRID_UNIFORM) {
      ImGui::Text("Cells: %u×%u×%u = %.2fM", s.size[0], s.size[1], s.size[2], s.cells / 1e6);
      ImGui::Text("Multigrid levels: %u", s.levels);
    } else {
      ImGui::Text("Domain: %u×%u×%u (finest level)", s.size[0], s.size[1], s.size[2]);
      ImGui::Text("Blocks: %u (%.2fM cells)", s.blocks, s.cells / 1e6);
      ImGui::Text("Last moved / refined: %u / %u blocks", s.moved, s.refined);
      for (uint32_t l = 0; l < s.levels; l++)
        ImGui::Text("L%u (%u×): %u / %u blocks", l, 1u << l, s.levelBlocks[l], s.levelMaxBlocks[l]);
    }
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
    case GLFW_KEY_H:
      if (app->session_) {
        app->session_->reset();
        app->stepsInFlight_ = 0;
        app->iteration_ = 0;
      }
      break;
    case GLFW_KEY_N:
      if (!isWeather(settings.scene)) {
        settings.grid = settings.grid == DCGRID_GRID_ADAPTIVE ? DCGRID_GRID_UNIFORM : DCGRID_GRID_ADAPTIVE;
        app->buildRequested_ = true;
      }
      break;
    case GLFW_KEY_T: render.solids = !render.solids; break;
    case GLFW_KEY_1: app->setChannel(DCGRID_RENDER_FLUID, true); break;
    case GLFW_KEY_2: app->setChannel(DCGRID_RENDER_DENSITY, false); break;
    case GLFW_KEY_3: app->setChannel(DCGRID_RENDER_VELOCITY, false); break;
    case GLFW_KEY_4: app->setChannel(DCGRID_RENDER_FLUIDITY, false); break;
    case GLFW_KEY_5: app->setChannel(DCGRID_RENDER_CELL_SIZE, false); break;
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
  const DCGridCamera cam = cameraState(camera);
  float speed = camera.distance * 0.6f * dtSec;
  float fl = std::hypot(cam.forward[0], cam.forward[2]);
  Vec3 flat = fl > 0 ? Vec3{cam.forward[0] / fl, 0, cam.forward[2] / fl} : Vec3{0, 0, 0};
  const Vec3 right = {cam.right[0], cam.right[1], cam.right[2]};
  auto move = [&](const Vec3& dir, float s) {
    for (int i = 0; i < 3; i++) camera.target[i] += dir[i] * s;
  };
  if (glfwGetKey(window_, GLFW_KEY_W) == GLFW_PRESS) move(flat, speed);
  if (glfwGetKey(window_, GLFW_KEY_S) == GLFW_PRESS) move(flat, -speed);
  if (glfwGetKey(window_, GLFW_KEY_D) == GLFW_PRESS) move(right, speed);
  if (glfwGetKey(window_, GLFW_KEY_A) == GLFW_PRESS) move(right, -speed);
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

  const float background[4] = {render.backgroundColor[0], render.backgroundColor[1], render.backgroundColor[2], 1};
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
  if (rendered_) {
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

    if (buildRequested_) {
      buildRequested_ = false;
      buildSimulation();
    }

    if (session_) {
      try {
        session_->poll();
      } catch (const std::exception& e) {
        error_ = e.what();
        session_.reset();
      }
    }
    if (session_ && session_->ready()) {
      const uint32_t inFlight = dcgridStepsInFlight(session_->sim());
      for (; stepsInFlight_ > inFlight; stepsInFlight_--) {
        iteration_++;
        dirty_ = true;
        double end = now();
        if (lastStepEnd_ > 0) stepsPerSecond_ = stepsPerSecond_ * 0.9 + (1 / std::max(1e-3, end - lastStepEnd_)) * 0.1;
        lastStepEnd_ = end;
      }
      if (std::memcmp(&render, &lastRender, sizeof render) != 0) {
        lastRender = render;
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
        session_->step();
        stepsInFlight_++;
      }
      // Only raymarch when something changed, and keep at most two raymarches in flight (one finishing
      // just after a display refresh then does not skip the next frame)
      if (dirty_ && dcgridRendererInFlight(session_->renderer()) < 2) {
        dirty_ = false;
        session_->settings = render;
        session_->render(cameraState(camera), out_->texture);
        rendered_ = true;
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
      "       dcgrid --selftest                      check the library's API on both grids\n"
      "       dcgrid --golden dir [--update]         compare preset renders with reference images\n"
      "       dcgrid --benchmark [--profile] [--steps n] [--renders n] [--cooldown s] [--config i] [--dump dir]\n"
      "       dcgrid --render [--scene name|i] [--grid dcgrid|uniform] [--res d] [--blocks n] [--steps n]\n"
      "                       [--every n] [--out dir] [--size WxH] [--fields density,velocity,...]\n"
      "                       [--field-size WxHxD]   also write fields as NumPy arrays (.npy) with each frame\n"
      "                       [--format npy|vdb]     or as one OpenVDB file (.vdb) per frame\n"
      "       dcgrid --realtime [--scene name|i] [--grid dcgrid|uniform] [--res d] [--blocks n] [--size WxH]\n"
      "                       [--step cells] [--from-light 1] [--light n] [--shadow-samples n] [--frames n] [--png file]\n"
      "                                              a step and a render per frame, as an interactive host runs them\n");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "--help" || mode == "-h") {
      usage();
      return 0;
    }
    if (mode == "--selftest") return runSelfTest();
    if (mode == "--golden") {
      if (argc < 3) {
        usage();
        return 1;
      }
      return runGolden(argv[2], argc > 3 && std::string(argv[3]) == "--update");
    }
    if (mode == "--check") {
      Device gpu;
      gpu.create();
      std::printf("%s: params layout matches the shader compiler (%zu bytes)\n", gpu.adapterName.c_str(), paramsSize());
      return 0;
    }
    if (mode == "--benchmark" || mode == "--render" || mode == "--realtime") {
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
        else if (key == "--light") render.lightResolution = uint32_t(std::atoi(value.c_str()));
        else if (key == "--shadow-samples") render.shadowSamples = uint32_t(std::atoi(value.c_str()));
        else if (key == "--frames") render.frames = std::atoi(value.c_str());
        else if (key == "--step") render.raymarchStep = float(std::atof(value.c_str()));
        else if (key == "--from-light") render.sampleLightVolume = value != "0";
        else if (key == "--png") render.png = value;
        else if (key == "--out") render.out = value;
        else if (key == "--size") std::sscanf(value.c_str(), "%ux%u", &render.width, &render.height);
        else if (key == "--fields") {
          for (size_t start = 0; start <= value.size();) {
            const size_t end = std::min(value.find(',', start), value.size());
            if (end > start) render.fields.push_back(value.substr(start, end - start));
            start = end + 1;
          }
        } else if (key == "--format")
          render.format = value;
        else if (key == "--field-size")
          std::sscanf(value.c_str(), "%ux%ux%u", &render.fieldSize[0], &render.fieldSize[1], &render.fieldSize[2]);
        else {
          std::fprintf(stderr, "Unknown option %s\n", key.c_str());
          usage();
          return 1;
        }
      }
      if (mode == "--realtime") return runRealtime(render);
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
    std::printf("%llu iterations\n", (unsigned long long)app.iterations());
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
