// Interactive viewer (replaces the proprietary framework of the original code): GLFW window, Dear
// ImGui panel, and the CUDA render copied into an OpenGL texture each frame.
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <memory>
#include <string>

#include "app.h"
#include "helper_cuda.h"

#ifndef GL_CLAMP_TO_EDGE
#define GL_CLAMP_TO_EDGE 0x812F
#endif

namespace {
using Clock = std::chrono::steady_clock;

struct Viewer {
  SessionSettings settings;
  std::unique_ptr<Session> session;
  SimParams params;  // settings carried over when the simulation is rebuilt
  OrbitCamera camera;
  RenderTarget target;
  GLuint texture = 0;
  int textureW = 0, textureH = 0;
  float renderScale = .5f;
  bool paused = true;
  bool dirty = true;
  bool solids = true;
  float emission = 0;
  int iteration = 0;
  double stepMs = 0;
  std::string error;

  void build() {
    error.clear();
    session.reset();
    cudaDeviceSynchronize();
    try {
      SimParams p = sceneParams(settings);
      // Keep the user's settings that do not depend on the domain
      p.dt = params.dt;
      p.render_solids = params.render_solids;
      p.render_shadows = params.render_shadows;
      p.render_precise = params.render_precise;
      p.render_channel = params.render_channel;
      p.aa_samples = params.aa_samples;
      p.background_color = params.background_color;
      p.smoke_color = params.smoke_color;
      p.scene_color = params.scene_color;
      p.floor_color = params.floor_color;
      session = std::make_unique<Session>(settings, p);
      if (!solids) session->setSolids(false);
      if (emission > 0) session->setEmission(emission);
    } catch (const std::exception& e) {
      error = e.what();
    }
    iteration = 0;
    dirty = true;
  }

  void setChannel(RenderChannel c, bool shadows) {
    session->params.render_channel = c;
    session->params.render_shadows = shadows;
  }

  void onKey(int key) {
    if (!session) return;
    switch (key) {
      case GLFW_KEY_SPACE: paused = !paused; break;
      case GLFW_KEY_H:
        session->reset();
        iteration = 0;
        break;
      case GLFW_KEY_N:
        params = session->params;
        settings.grid = settings.grid == GridType::DCGrid ? GridType::Uniform : GridType::DCGrid;
        build();
        break;
      case GLFW_KEY_T: session->params.render_solids = !session->params.render_solids; break;
      case GLFW_KEY_1: setChannel(RenderChannel::Fluid, true); break;
      case GLFW_KEY_2: setChannel(RenderChannel::Density, false); break;
      case GLFW_KEY_3: setChannel(RenderChannel::Velocity, false); break;
      case GLFW_KEY_4: setChannel(RenderChannel::Fluidity, false); break;
      case GLFW_KEY_5: setChannel(RenderChannel::Resolution, false); break;
      default: return;
    }
    dirty = true;
  }

  void panel() {
    ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(330, 0), ImGuiCond_FirstUseEver);
    ImGui::Begin("DCGrid (CUDA)");
    if (!error.empty()) ImGui::TextColored(ImVec4(1, .4f, .4f, 1), "%s", error.c_str());
    if (ImGui::Button(paused ? "Run" : "Pause")) paused = !paused;
    ImGui::SameLine();
    const bool stepOnce = ImGui::Button("Step");
    ImGui::SameLine();
    if (ImGui::Button("Reset") && session) {
      session->reset();
      iteration = 0;
      dirty = true;
    }
    if (stepOnce) {
      paused = true;
      step();
    }

    bool rebuild = false;
    int scene = int(settings.scene);
    rebuild |= ImGui::Combo("Scene", &scene, "Sphere obstacle\0Open plume\0");
    settings.scene = SceneType(scene);
    int grid = int(settings.grid);
    rebuild |= ImGui::Combo("Grid", &grid, "DCGrid (adaptive)\0Uniform grid\0");
    settings.grid = GridType(grid);
    if (ImGui::CollapsingHeader("Grid size")) {
      static const int resolutions[] = {64, 128, 256, 512, 1024};
      int r = int(std::find(std::begin(resolutions), std::end(resolutions), settings.resolution) - resolutions);
      if (ImGui::Combo("Cells per 10 km", &r, "64\0" "128\0" "256\0" "512\0" "1024\0") && r < 5) {
        settings.resolution = resolutions[r];
        rebuild = true;
      }
      int blocks = int(settings.maxNumBlocks);
      if (ImGui::InputInt("DCGrid blocks", &blocks, 10000, 100000, ImGuiInputTextFlags_EnterReturnsTrue)) {
        settings.maxNumBlocks = size_t(std::max(1000, blocks));
        rebuild = settings.grid == GridType::DCGrid;
      }
    }
    if (rebuild) {
      if (session) params = session->params;
      build();
    }
    if (!session) {
      ImGui::End();
      return;
    }

    SimParams& p = session->params;
    ImGui::Text("%s, %d×%d×%d", session->gridName(), p.gx, p.gy, p.gz);
    ImGui::Text("Iteration %d, %.1f ms per step", iteration, stepMs);
    if (ImGui::CollapsingHeader("General", ImGuiTreeNodeFlags_DefaultOpen)) {
      if (ImGui::Checkbox("Solids", &solids)) {
        session->setSolids(solids);
        dirty = true;
      }
      ImGui::SliderFloat("Timestep", &p.dt, 1.f, 60.f, "%.0f s");
      emission = session->emission();
      if (ImGui::SliderFloat("Emission velocity", &emission, 0.f, 500.f, "%.0f m/s")) session->setEmission(emission);
    }
    if (ImGui::CollapsingHeader("Rendering", ImGuiTreeNodeFlags_DefaultOpen)) {
      static const char* channels[] = {"Default", "Density", "Velocity", "Fluidity", "Resolution"};
      for (int c = 0; c < 5; c++) {
        if (ImGui::RadioButton(channels[c], int(p.render_channel) == c)) {
          p.render_channel = RenderChannel(c);
          dirty = true;
        }
        if (c < 4) ImGui::SameLine();
      }
      dirty |= ImGui::Checkbox("Render solids", &p.render_solids);
      ImGui::SameLine();
      dirty |= ImGui::Checkbox("Shadows", &p.render_shadows);
      ImGui::SameLine();
      dirty |= ImGui::Checkbox("Precise", &p.render_precise);
      dirty |= ImGui::SliderFloat("AA", &p.aa_samples, 1.f, 8.f, "%.0f×");
      dirty |= ImGui::SliderFloat("Render scale", &renderScale, .25f, 1.f, "%.2f");
      dirty |= ImGui::ColorEdit3("Background", &p.background_color.x, ImGuiColorEditFlags_NoInputs);
      ImGui::SameLine();
      dirty |= ImGui::ColorEdit3("Smoke", &p.smoke_color.x, ImGuiColorEditFlags_NoInputs);
      ImGui::SameLine();
      dirty |= ImGui::ColorEdit3("Scene", &p.scene_color.x, ImGuiColorEditFlags_NoInputs);
    }
    ImGui::TextDisabled("Drag: tilt and pan. Wheel: zoom. Space, H, N, T, 1-5: as in the readme.");
    ImGui::End();
  }

  void step() {
    if (!session) return;
    auto t0 = Clock::now();
    session->step();
    getLastCudaError("step");
    cudaDeviceSynchronize();
    stepMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    iteration++;
    dirty = true;
  }

  void input() {
    ImGuiIO& io = ImGui::GetIO();
    if (io.WantCaptureMouse) return;
    if (ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
      camera.pitch = std::clamp(camera.pitch + io.MouseDelta.y * .005f, -1.5f, 1.5f);
      if (session) camera.panX -= io.MouseDelta.x * camera.zoom * session->params.gx * session->params.dx * .002f;
      dirty = true;
    }
    if (io.MouseWheel != 0) {
      camera.zoom = std::clamp(camera.zoom * std::exp(-io.MouseWheel * .1f), .05f, 5.f);
      dirty = true;
    }
  }

  void draw(int fbW, int fbH) {
    if (!session || fbW <= 0 || fbH <= 0) return;
    const int w = std::max(1, int(fbW * renderScale)), h = std::max(1, int(fbH * renderScale));
    if (w != target.size().x || h != target.size().y) dirty = true;
    if (dirty) {
      target.resize(w, h);
      session->render(target, camera);
      getLastCudaError("render");
      const auto& pixels = target.download(session->params.background_color);
      if (!texture) glGenTextures(1, &texture);
      glBindTexture(GL_TEXTURE_2D, texture);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
      glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
      glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
      textureW = w;
      textureH = h;
      dirty = false;
    }
    ImGui::GetBackgroundDrawList()->AddImage(ImTextureID(intptr_t(texture)), ImVec2(0, 0),
                                             ImGui::GetIO().DisplaySize);
  }
};
}  // namespace

int runViewer(const SessionSettings& initial) {
  glfwSetErrorCallback([](int code, const char* msg) { std::fprintf(stderr, "GLFW error %d: %s\n", code, msg); });
  if (!glfwInit()) return 1;
  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
  GLFWwindow* window = glfwCreateWindow(1440, 900, "DCGrid (CUDA)", nullptr, nullptr);
  if (!window) {
    glfwTerminate();
    return 1;
  }
  glfwMakeContextCurrent(window);
  glfwSwapInterval(1);
  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImGui::StyleColorsDark();
  ImGui_ImplGlfw_InitForOpenGL(window, true);
  ImGui_ImplOpenGL3_Init("#version 330");

  Viewer viewer;
  viewer.settings = initial;
  viewer.params = sceneParams(initial);
  viewer.build();
  glfwSetWindowUserPointer(window, &viewer);
  glfwSetKeyCallback(window, [](GLFWwindow* w, int key, int scancode, int action, int mods) {
    ImGui_ImplGlfw_KeyCallback(w, key, scancode, action, mods);
    if (action == GLFW_PRESS && !ImGui::GetIO().WantCaptureKeyboard)
      static_cast<Viewer*>(glfwGetWindowUserPointer(w))->onKey(key);
  });

  while (!glfwWindowShouldClose(window)) {
    glfwPollEvents();
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    if (!viewer.paused) viewer.step();
    viewer.input();
    viewer.panel();
    int fbW, fbH;
    glfwGetFramebufferSize(window, &fbW, &fbH);
    viewer.draw(fbW, fbH);
    ImGui::Render();
    glViewport(0, 0, fbW, fbH);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    glfwSwapBuffers(window);
  }

  viewer.session.reset();
  if (viewer.texture) glDeleteTextures(1, &viewer.texture);
  ImGui_ImplOpenGL3_Shutdown();
  ImGui_ImplGlfw_Shutdown();
  ImGui::DestroyContext();
  glfwDestroyWindow(window);
  glfwTerminate();
  return 0;
}
