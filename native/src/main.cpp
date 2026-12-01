// Port of web/src/main.ts (main.cpp, simulation.cpp and simulation_ui.cpp): window, camera, input,
// the settings panel and the frame loop. Vulkan runs on Metal through MoltenVK on macOS.
#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>

#include "benchmark.h"
#include "dcgrid.h"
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

// ------------------------------------------------------------------ camera

struct {
  Vec3 target{};
  float distance = 1, yaw = 0, pitch = 0;
} camera;

constexpr float DEG = float(M_PI) / 180;

Vec3 sub(Vec3 a, Vec3 b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec3 cross(Vec3 a, Vec3 b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
Vec3 normalize(Vec3 a) {
  float l = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
  if (l == 0) l = 1;
  return {a[0] / l, a[1] / l, a[2] / l};
}

/** Frames the scene's domain like loadScene in main.cpp. */
void resetCamera() {
  const Scene& scene = SCENES[settings.scene];
  auto shape = scene.shape(1);
  Vec3 domain = {shape[0] * 10000.f, shape[1] * 10000.f, shape[2] * 10000.f};  // meters
  camera.target = {domain[0] / 2, domain[1] / 2, domain[2] / 2};
  camera.distance = scene.camera.zoom * std::max(domain[0], domain[1]) / std::sin(50 * DEG);
  camera.yaw = scene.camera.yaw;
  camera.pitch = scene.camera.pitch;
}

// Directional light: pitch -2.5, yaw -2.1 (main.cpp), pointing towards the sun
const Vec3 SUN_DIR = [] {
  float p = -2.5f, y = -2.1f;
  return Vec3{-std::cos(p) * std::cos(y), -std::sin(p), -std::cos(p) * std::sin(y)};
}();

CameraState cameraState(uint32_t width, uint32_t height) {
  float cp = std::cos(camera.pitch);
  Vec3 offset = {cp * std::sin(camera.yaw), std::sin(camera.pitch), cp * std::cos(camera.yaw)};
  Vec3 eye;
  for (int i = 0; i < 3; i++) eye[i] = camera.target[i] + camera.distance * offset[i];
  Vec3 forward = normalize(sub(camera.target, eye));
  Vec3 right = normalize(cross(forward, {0, 1, 0}));
  Vec3 up = cross(right, forward);
  return {eye, right, up, forward, SUN_DIR, {width, height}, std::sin(50 * DEG)};
}

// ------------------------------------------------------------------ window and swapchain

constexpr int FRAMES_IN_FLIGHT = 2;

struct Frame {
  VkCommandBuffer cmd;
  VkFence fence;
  VkSemaphore imageAvailable;
};

class App {
 public:
  App();
  ~App();
  void run();

 private:
  // Vulkan presentation
  void createSwapchain();
  void destroySwapchain();
  void createBlitPipeline();
  void ensureOutImage();
  void drawFrame();

  // Simulation lifecycle
  void buildSimulation();
  void writeParams();
  void resetSimulation();
  void selectScene(int id);
  void syncGridType();
  void setChannel(RenderChannel c, bool shadows);

  // UI and input
  void drawPanel();
  void handleInput(float dtSec);
  static void onKey(GLFWwindow* w, int key, int scancode, int action, int mods);
  static void onScroll(GLFWwindow* w, double dx, double dy);

  GLFWwindow* window_ = nullptr;
  VkSurfaceKHR surface_ = VK_NULL_HANDLE;
  VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
  VkFormat format_ = VK_FORMAT_B8G8R8A8_UNORM;
  VkExtent2D extent_{};
  std::vector<VkImage> images_;
  std::vector<VkImageView> views_;
  std::vector<VkFramebuffer> framebuffers_;
  std::vector<VkSemaphore> renderFinished_;
  VkRenderPass renderPass_ = VK_NULL_HANDLE;
  Frame frames_[FRAMES_IN_FLIGHT]{};
  uint32_t frameIndex_ = 0;
  bool swapchainDirty_ = false;

  VkDescriptorPool imguiPool_ = VK_NULL_HANDLE;

  // Blit of the raymarched image over the background color (blit.wgsl)
  VkDescriptorSetLayout blitSetLayout_ = VK_NULL_HANDLE;
  VkPipelineLayout blitLayout_ = VK_NULL_HANDLE;
  VkPipeline blitPipeline_ = VK_NULL_HANDLE;
  VkDescriptorPool blitPool_ = VK_NULL_HANDLE;
  VkDescriptorSet blitSet_ = VK_NULL_HANDLE;
  std::unique_ptr<Buffer> backgroundBuffer_;
  std::unique_ptr<Image> out_;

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

double now() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

App::App() {
  params.enableAdditionalSolids = true;
  params.shadowSamples = 32;
  resetCamera();

  glfwInitVulkanLoader(vkGetInstanceProcAddr);
  if (!glfwInit()) throw std::runtime_error("glfwInit failed");
  glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
  window_ = glfwCreateWindow(1440, 900, "DCGrid", nullptr, nullptr);
  if (!window_) throw std::runtime_error("Could not create a window");
  glfwSetWindowUserPointer(window_, this);

  uint32_t count = 0;
  const char** required = glfwGetRequiredInstanceExtensions(&count);
  if (!required) throw std::runtime_error("GLFW found no Vulkan support (is MoltenVK installed?)");
  gpu.createInstance(std::vector<const char*>(required, required + count));
  VK_CHECK(glfwCreateWindowSurface(gpu.instance, window_, nullptr, &surface_));
  gpu.createDevice(surface_);
  renderLayouts.create();

  for (Frame& f : frames_) {
    VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    alloc.commandPool = gpu.pool;
    alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(gpu.device, &alloc, &f.cmd));
    VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fence.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VK_CHECK(vkCreateFence(gpu.device, &fence, nullptr, &f.fence));
    VkSemaphoreCreateInfo sem{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VK_CHECK(vkCreateSemaphore(gpu.device, &sem, nullptr, &f.imageAvailable));
  }
  createSwapchain();
  createBlitPipeline();

  // Dear ImGui
  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImGuiIO& io = ImGui::GetIO();
  io.IniFilename = nullptr;
  ImGui::StyleColorsDark();
  float xscale = 1, yscale = 1;
  glfwGetWindowContentScale(window_, &xscale, &yscale);
  ImFontConfig font;
  font.SizePixels = 13 * xscale;
  io.Fonts->AddFontDefault(&font);
  io.FontGlobalScale = 1 / xscale;
  ImGui_ImplGlfw_InitForVulkan(window_, true);
  VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16};
  VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
  poolInfo.maxSets = 16;
  poolInfo.poolSizeCount = 1;
  poolInfo.pPoolSizes = &poolSize;
  VK_CHECK(vkCreateDescriptorPool(gpu.device, &poolInfo, nullptr, &imguiPool_));
  ImGui_ImplVulkan_InitInfo init{};
  init.Instance = gpu.instance;
  init.PhysicalDevice = gpu.physical;
  init.Device = gpu.device;
  init.QueueFamily = gpu.queueFamily;
  init.Queue = gpu.queue;
  init.DescriptorPool = imguiPool_;
  init.RenderPass = renderPass_;
  init.MinImageCount = 2;
  init.ImageCount = uint32_t(images_.size());
  init.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
  ImGui_ImplVulkan_Init(&init);

  // Our callbacks chain to ImGui's, which were installed above
  glfwSetKeyCallback(window_, onKey);
  glfwSetScrollCallback(window_, onScroll);
}

App::~App() {
  vkDeviceWaitIdle(gpu.device);
  sim_.reset();
  ImGui_ImplVulkan_Shutdown();
  ImGui_ImplGlfw_Shutdown();
  ImGui::DestroyContext();
  vkDestroyDescriptorPool(gpu.device, imguiPool_, nullptr);
  out_.reset();
  backgroundBuffer_.reset();
  vkDestroyPipeline(gpu.device, blitPipeline_, nullptr);
  vkDestroyPipelineLayout(gpu.device, blitLayout_, nullptr);
  vkDestroyDescriptorPool(gpu.device, blitPool_, nullptr);
  vkDestroyDescriptorSetLayout(gpu.device, blitSetLayout_, nullptr);
  destroySwapchain();
  vkDestroyRenderPass(gpu.device, renderPass_, nullptr);
  for (Frame& f : frames_) {
    vkDestroyFence(gpu.device, f.fence, nullptr);
    vkDestroySemaphore(gpu.device, f.imageAvailable, nullptr);
  }
  renderLayouts.destroy();
  vkDestroySurfaceKHR(gpu.instance, surface_, nullptr);
  gpu.destroy();
  glfwDestroyWindow(window_);
  glfwTerminate();
}

void App::createSwapchain() {
  VkSurfaceCapabilitiesKHR caps;
  VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu.physical, surface_, &caps));
  uint32_t count = 0;
  vkGetPhysicalDeviceSurfaceFormatsKHR(gpu.physical, surface_, &count, nullptr);
  std::vector<VkSurfaceFormatKHR> formats(count);
  vkGetPhysicalDeviceSurfaceFormatsKHR(gpu.physical, surface_, &count, formats.data());
  // Non-sRGB like the WebGPU canvas, so colors match the browser
  VkSurfaceFormatKHR chosen = formats[0];
  for (auto& f : formats)
    if (f.format == VK_FORMAT_B8G8R8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) chosen = f;
  format_ = chosen.format;

  int w, h;
  glfwGetFramebufferSize(window_, &w, &h);
  extent_ = caps.currentExtent.width != UINT32_MAX ? caps.currentExtent : VkExtent2D{uint32_t(w), uint32_t(h)};
  extent_.width = std::clamp(extent_.width, caps.minImageExtent.width, caps.maxImageExtent.width);
  extent_.height = std::clamp(extent_.height, caps.minImageExtent.height, caps.maxImageExtent.height);
  uint32_t imageCount = caps.minImageCount + 1;
  if (caps.maxImageCount) imageCount = std::min(imageCount, caps.maxImageCount);

  VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
  info.surface = surface_;
  info.minImageCount = imageCount;
  info.imageFormat = chosen.format;
  info.imageColorSpace = chosen.colorSpace;
  info.imageExtent = extent_;
  info.imageArrayLayers = 1;
  info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
  info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
  info.preTransform = caps.currentTransform;
  info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
  info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
  info.clipped = VK_TRUE;
  VK_CHECK(vkCreateSwapchainKHR(gpu.device, &info, nullptr, &swapchain_));

  vkGetSwapchainImagesKHR(gpu.device, swapchain_, &count, nullptr);
  images_.resize(count);
  vkGetSwapchainImagesKHR(gpu.device, swapchain_, &count, images_.data());

  if (!renderPass_) {
    VkAttachmentDescription color{};
    color.format = format_;
    color.samples = VK_SAMPLE_COUNT_1_BIT;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    color.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    color.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &ref;
    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rp.attachmentCount = 1;
    rp.pAttachments = &color;
    rp.subpassCount = 1;
    rp.pSubpasses = &subpass;
    rp.dependencyCount = 1;
    rp.pDependencies = &dep;
    VK_CHECK(vkCreateRenderPass(gpu.device, &rp, nullptr, &renderPass_));
  }

  for (VkImage image : images_) {
    VkImageViewCreateInfo v{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    v.image = image;
    v.viewType = VK_IMAGE_VIEW_TYPE_2D;
    v.format = format_;
    v.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageView view;
    VK_CHECK(vkCreateImageView(gpu.device, &v, nullptr, &view));
    views_.push_back(view);
    VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fb.renderPass = renderPass_;
    fb.attachmentCount = 1;
    fb.pAttachments = &view;
    fb.width = extent_.width;
    fb.height = extent_.height;
    fb.layers = 1;
    VkFramebuffer framebuffer;
    VK_CHECK(vkCreateFramebuffer(gpu.device, &fb, nullptr, &framebuffer));
    framebuffers_.push_back(framebuffer);
    VkSemaphoreCreateInfo sem{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkSemaphore s;
    VK_CHECK(vkCreateSemaphore(gpu.device, &sem, nullptr, &s));
    renderFinished_.push_back(s);
  }
}

void App::destroySwapchain() {
  for (auto fb : framebuffers_) vkDestroyFramebuffer(gpu.device, fb, nullptr);
  for (auto v : views_) vkDestroyImageView(gpu.device, v, nullptr);
  for (auto s : renderFinished_) vkDestroySemaphore(gpu.device, s, nullptr);
  framebuffers_.clear();
  views_.clear();
  renderFinished_.clear();
  images_.clear();
  vkDestroySwapchainKHR(gpu.device, swapchain_, nullptr);
  swapchain_ = VK_NULL_HANDLE;
}

void App::createBlitPipeline() {
  VkDescriptorSetLayoutBinding bindings[3] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
      {1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
      {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  setInfo.bindingCount = 3;
  setInfo.pBindings = bindings;
  VK_CHECK(vkCreateDescriptorSetLayout(gpu.device, &setInfo, nullptr, &blitSetLayout_));
  VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  layoutInfo.setLayoutCount = 1;
  layoutInfo.pSetLayouts = &blitSetLayout_;
  VK_CHECK(vkCreatePipelineLayout(gpu.device, &layoutInfo, nullptr, &blitLayout_));

  VkDescriptorPoolSize sizes[3] = {
      {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1}, {VK_DESCRIPTOR_TYPE_SAMPLER, 1}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}};
  VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  poolInfo.maxSets = 1;
  poolInfo.poolSizeCount = 3;
  poolInfo.pPoolSizes = sizes;
  VK_CHECK(vkCreateDescriptorPool(gpu.device, &poolInfo, nullptr, &blitPool_));
  VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  alloc.descriptorPool = blitPool_;
  alloc.descriptorSetCount = 1;
  alloc.pSetLayouts = &blitSetLayout_;
  VK_CHECK(vkAllocateDescriptorSets(gpu.device, &alloc, &blitSet_));
  backgroundBuffer_ = std::make_unique<Buffer>(16, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);

  VkShaderModule module = compileWgsl(shaderSource("blit.wgsl"), "blit");
  VkPipelineShaderStageCreateInfo stages[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                               {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
  stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
  stages[0].module = module;
  stages[0].pName = "vs";
  stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
  stages[1].module = module;
  stages[1].pName = "fs";
  VkPipelineVertexInputStateCreateInfo vertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
  VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
  viewport.viewportCount = 1;
  viewport.scissorCount = 1;
  VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  raster.polygonMode = VK_POLYGON_MODE_FILL;
  raster.cullMode = VK_CULL_MODE_NONE;
  raster.lineWidth = 1;
  VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
  VkPipelineColorBlendAttachmentState blend{};
  blend.colorWriteMask = 0xf;
  VkPipelineColorBlendStateCreateInfo colorBlend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  colorBlend.attachmentCount = 1;
  colorBlend.pAttachments = &blend;
  VkDynamicState dynamicStates[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
  VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  dynamic.dynamicStateCount = 2;
  dynamic.pDynamicStates = dynamicStates;
  VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  info.stageCount = 2;
  info.pStages = stages;
  info.pVertexInputState = &vertexInput;
  info.pInputAssemblyState = &assembly;
  info.pViewportState = &viewport;
  info.pRasterizationState = &raster;
  info.pMultisampleState = &multisample;
  info.pColorBlendState = &colorBlend;
  info.pDynamicState = &dynamic;
  info.layout = blitLayout_;
  info.renderPass = renderPass_;
  VK_CHECK(vkCreateGraphicsPipelines(gpu.device, VK_NULL_HANDLE, 1, &info, nullptr, &blitPipeline_));
  vkDestroyShaderModule(gpu.device, module, nullptr);
}

/** (Re)creates the raymarch output at the render scale of the window. */
void App::ensureOutImage() {
  uint32_t w = std::max(1u, uint32_t(extent_.width * settings.renderScale));
  uint32_t h = std::max(1u, uint32_t(extent_.height * settings.renderScale));
  if (out_ && out_->extent.width == w && out_->extent.height == h) return;
  vkDeviceWaitIdle(gpu.device);
  if (sim_) sim_->waitIdle();
  out_ = std::make_unique<Image>(VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, VkExtent3D{w, h, 1},
                                 VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
  VkDescriptorImageInfo image{VK_NULL_HANDLE, out_->view, VK_IMAGE_LAYOUT_GENERAL};
  VkDescriptorImageInfo sampler{renderLayouts.sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
  VkDescriptorBufferInfo background{backgroundBuffer_->buffer, 0, 16};
  VkWriteDescriptorSet writes[3] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET},
                                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET},
                                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
  for (uint32_t i = 0; i < 3; i++) {
    writes[i].dstSet = blitSet_;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1;
  }
  writes[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
  writes[0].pImageInfo = &image;
  writes[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
  writes[1].pImageInfo = &sampler;
  writes[2].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
  writes[2].pBufferInfo = &background;
  vkUpdateDescriptorSets(gpu.device, 3, writes, 0, nullptr);
  dirty_ = true;
}

// ------------------------------------------------------------------ simulation lifecycle

void App::writeParams() { sim_->writeParams(params, cameraState(out_->extent.width, out_->extent.height)); }

void App::buildSimulation() {
  error_.clear();
  vkDeviceWaitIdle(gpu.device);
  sim_.reset();
  stepsInFlight_ = 0;
  try {
    std::unique_ptr<FluidSimulation> s;
    if (settings.gridType == GridType::Uniform) {
      setDomain(params, SCENES[settings.scene], settings.uniformRes);
      s = std::make_unique<UniformGridSimulation>(params);
    } else {
      setDomain(params, SCENES[settings.scene], settings.dcgridRes);
      s = std::make_unique<DCGridSimulation>(params, uint32_t(settings.dcgridBlocks));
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
  const Scene& scene = SCENES[id];
  params.enableAdditionalSolids = scene.solids;
  params.velocityEmissionRate = scene.emissionVelocity;
  params.dt = scene.weather ? scene.weather->dt : 3;
  if (scene.weather) params.windX = scene.weather->wind[0];
  syncGridType();
  resetCamera();
  buildRequested_ = true;
}

void App::setChannel(RenderChannel c, bool shadows) {
  params.renderChannel = c;
  params.renderShadows = shadows;
}

// ------------------------------------------------------------------ UI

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
  for (auto& s : SCENES) scenes.push_back({int(s.id), s.name});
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

  if (comboValues("Uniform resolution", settings.uniformRes,
                  {{64, "64 × 128 × 64"}, {128, "128 × 256 × 128"}, {192, "192 × 384 × 192"}}) &&
      settings.gridType == GridType::Uniform)
    buildRequested_ = true;
  if (comboValues("DCGrid resolution", settings.dcgridRes,
                  {{128, "128 × 256 × 128"}, {256, "256 × 512 × 256"}, {512, "512 × 1024 × 512"}}) &&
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
  }
  ImGui::PopItemWidth();
  ImGui::End();
}

void App::onKey(GLFWwindow* w, int key, int, int action, int) {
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

void App::onScroll(GLFWwindow*, double, double dy) {
  if (ImGui::GetIO().WantCaptureMouse) return;
  camera.distance = std::clamp(camera.distance * std::exp(float(-dy) * 0.1f), 1000.f, 200000.f);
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
  CameraState cam = cameraState(1, 1);
  float speed = camera.distance * 0.6f * dtSec;
  Vec3 flat = normalize({cam.forward[0], 0, cam.forward[2]});
  auto move = [&](const Vec3& dir, float s) {
    for (int i = 0; i < 3; i++) camera.target[i] += dir[i] * s;
  };
  if (glfwGetKey(window_, GLFW_KEY_W) == GLFW_PRESS) move(flat, speed);
  if (glfwGetKey(window_, GLFW_KEY_S) == GLFW_PRESS) move(flat, -speed);
  if (glfwGetKey(window_, GLFW_KEY_D) == GLFW_PRESS) move(cam.right, speed);
  if (glfwGetKey(window_, GLFW_KEY_A) == GLFW_PRESS) move(cam.right, -speed);
}

// ------------------------------------------------------------------ loop

void App::drawFrame() {
  Frame& f = frames_[frameIndex_];
  VK_CHECK(vkWaitForFences(gpu.device, 1, &f.fence, VK_TRUE, UINT64_MAX));
  uint32_t imageIndex;
  VkResult acquire = vkAcquireNextImageKHR(gpu.device, swapchain_, UINT64_MAX, f.imageAvailable, VK_NULL_HANDLE, &imageIndex);
  if (acquire == VK_ERROR_OUT_OF_DATE_KHR) {
    swapchainDirty_ = true;
    return;
  }
  if (acquire != VK_SUBOPTIMAL_KHR) VK_CHECK(acquire);
  VK_CHECK(vkResetFences(gpu.device, 1, &f.fence));

  VkCommandBuffer cmd = f.cmd;
  vkResetCommandBuffer(cmd, 0);
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cmd, &begin);

  // Wait for the raymarch and earlier reads of the background, then update the background
  VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &b, 0, nullptr, 0,
                       nullptr);
  float background[4] = {params.backgroundColor[0], params.backgroundColor[1], params.backgroundColor[2], 1};
  vkCmdUpdateBuffer(cmd, backgroundBuffer_->buffer, 0, sizeof background, background);
  b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &b, 0, nullptr,
                       0, nullptr);

  VkClearValue clear{};
  clear.color = {{0, 0, 0, 1}};
  VkRenderPassBeginInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
  rp.renderPass = renderPass_;
  rp.framebuffer = framebuffers_[imageIndex];
  rp.renderArea = {{0, 0}, extent_};
  rp.clearValueCount = 1;
  rp.pClearValues = &clear;
  vkCmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
  if (sim_ && !buildRequested_) {
    VkViewport viewport{0, 0, float(extent_.width), float(extent_.height), 0, 1};
    VkRect2D scissor{{0, 0}, extent_};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, blitPipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, blitLayout_, 0, 1, &blitSet_, 0, nullptr);
    vkCmdDraw(cmd, 3, 1, 0, 0);
  }
  ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
  vkCmdEndRenderPass(cmd);
  VK_CHECK(vkEndCommandBuffer(cmd));

  VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.waitSemaphoreCount = 1;
  submit.pWaitSemaphores = &f.imageAvailable;
  submit.pWaitDstStageMask = &waitStage;
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;
  submit.signalSemaphoreCount = 1;
  submit.pSignalSemaphores = &renderFinished_[imageIndex];
  VK_CHECK(vkQueueSubmit(gpu.queue, 1, &submit, f.fence));

  VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
  present.waitSemaphoreCount = 1;
  present.pWaitSemaphores = &renderFinished_[imageIndex];
  present.swapchainCount = 1;
  present.pSwapchains = &swapchain_;
  present.pImageIndices = &imageIndex;
  VkResult result = vkQueuePresentKHR(gpu.queue, &present);
  if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR)
    swapchainDirty_ = true;
  else
    VK_CHECK(result);
  frameIndex_ = (frameIndex_ + 1) % FRAMES_IN_FLIGHT;
}

void App::run() {
  double lastFrame = now();
  while (!glfwWindowShouldClose(window_)) {
    glfwPollEvents();
    int w, h;
    glfwGetFramebufferSize(window_, &w, &h);
    if (w == 0 || h == 0) {
      glfwWaitEvents();
      continue;
    }
    if (swapchainDirty_ || uint32_t(w) != extent_.width || uint32_t(h) != extent_.height) {
      vkDeviceWaitIdle(gpu.device);
      destroySwapchain();
      createSwapchain();
      ImGui_ImplVulkan_SetMinImageCount(2);
      swapchainDirty_ = false;
    }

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

    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    drawPanel();
    ImGui::Render();
    drawFrame();
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc > 1 && std::string(argv[1]) == "--benchmark") {
      BenchmarkOptions options;
      for (int i = 2; i < argc; i++) {
        std::string key = argv[i];
        if (key == "--profile") {
          options.profile = true;
          continue;
        }
        if (i + 1 >= argc) break;
        if (key == "--steps") options.steps = std::atoi(argv[i + 1]);
        else if (key == "--renders") options.renders = std::atoi(argv[i + 1]);
        else if (key == "--cooldown") options.cooldownSeconds = std::atof(argv[i + 1]);
        else if (key == "--config") options.config = std::atoi(argv[i + 1]);
        else if (key == "--dump") options.dump = argv[i + 1];
        i++;
      }
      return runBenchmark(options);
    }
    App app;
    app.run();
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
