// The WebGPU simulation both grids implement: a non-blocking lifecycle (pipelines compile
// asynchronously, resets finish over several polls), scene inputs as textures (@group(2)), field
// output and the render module (@group(3)).
#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "gpu.h"
#include "params.h"

class FluidSimulation;

/** The optional render module: light volume and raymarch pipelines for one simulation. */
class Renderer {
 public:
  explicit Renderer(FluidSimulation& sim);
  bool ready() const;
  std::string error() const;
  /** Records and submits a render into the targets (dcgridRenderTargets). */
  void render(const DCGridCamera& camera, const DCGridRenderSettings& settings, const DCGridRenderTargets& targets);
  bool busy();
  /** Renders submitted that the GPU has not finished. */
  uint32_t inFlight();
  void invalidate() {
    lightVersion_ = ~0ull;
    multiKey_.clear();
  }

  /** A simulation of a multi render: its renderer and settings. */
  struct Layer {
    Renderer* renderer;
    const DCGridRenderSettings* settings;
  };
  /** Several simulations into one image (dcgridRenderMulti; the API layer checks readiness). */
  static void renderMulti(const std::vector<Layer>& layers, const DCGridCamera& camera,
                          const DCGridRenderTargets& targets, uint32_t slabs);

 private:
  /** (Re)creates the light volume with at most `voxels` voxels along the longest axis. */
  void resizeLight(uint32_t voxels);
  /** Checks render settings and sizes the light volume for them. */
  void prepare(const DCGridRenderSettings& settings);
  /** Records light_density, and light_foreign and light_volume (multi renders, in two phases). */
  void recordLightDensity();
  void recordLightVolume(bool foreign);

  FluidSimulation& sim_;
  std::shared_ptr<PipelineBuild> build_;
  BindGroupLayout renderLayout_, lightLayout_, densityLayout_;
  Sampler sampler_;
  BindGroup lightGroup_, densityGroup_;
  // Low-resolution sun transmittance volume. Shadowing every smoke sample by marching towards the
  // sun is slow; sampling this volume costs one texture fetch. It is built in two passes:
  // light_density samples the grid once per voxel into densityTexture_, then light_volume marches
  // towards the sun through that texture.
  Texture lightTexture_, densityTexture_;
  /** Bound where a render has no such target: an 8-bit and an HDR image, a depth input and output. */
  Texture noImage_, noHdr_, noDepth_, noDepthOut_;
  // Multi renders: the slabs this simulation renders into (and a placeholder), the sun's
  // transmittance through the other domains, the composite pass
  Texture noSlabs_, slabs_, foreignTexture_;
  TextureView noSlabsView_, slabsView_;
  BindGroupLayout foreignLayout_, emptyLayout_, compositeLayout_;
  BindGroup emptyGroup_;
  PipelineLayout foreignPipelineLayout_, compositePipelineLayout_;
  std::shared_ptr<PipelineBuild> compositeBuild_;
  Buffer compositeParams_;
  /** What the light volume of the last multi render was computed for. */
  std::vector<uint8_t> multiKey_;
  std::array<uint32_t, 3> lightSize_{};
  uint32_t lightFactor_ = 1, lightVoxels_ = 0;
  /** Simulation version and sun direction the light volume was computed for. */
  uint64_t lightVersion_ = ~0ull;
  Vec3 lightSun_{};
  DCGridRenderSettings lightSettings_{};
  /** Submissions of renders the GPU may not have finished, oldest first. */
  std::vector<uint64_t> renders_;
  void submitted(uint64_t id) { renders_.push_back(id); }
};

class FluidSimulation {
 public:
  /** `storageBuffers`: number of storage buffers at @group(0) after the params uniform. */
  FluidSimulation(const GpuContext& ctx, const DCGridDesc& desc, int storageBuffers);
  virtual ~FluidSimulation();
  /** Starts building the pipelines; call once after construction. */
  void start() { build(); }

  virtual const char* name() const = 0;
  virtual void stats(DCGridStats& s) const = 0;

  /** Processes finished GPU work and advances building and resetting. */
  void poll();
  bool ready() const { return state_ == State::Ready; }
  /** The error that stopped the simulation, or empty. */
  const std::string& error() const { return error_; }
  /** Starts a reset; the simulation is ready again once poll() has finished it. */
  void reset();
  /** Records and submits one step; false if not ready. */
  bool step();
  int stepsInFlight();
  uint64_t steps() const { return steps_; }

  const DCGridDesc& desc() const { return desc_; }
  void setStepParams(const DCGridStepParams& p);

  void setSolids(const DCGridHostVolume* sdf);
  void setSources(const DCGridHostVolume* density, const DCGridHostVolume* velocity);
  /** Slots with placements (the API layer checks indices and placements). */
  void setSolid(uint32_t index, const DCGridHostVolume* sdf, const DCGridSolid* solid);
  void placeSolid(uint32_t index, const DCGridSolid& solid);
  void setSource(uint32_t index, const DCGridHostVolume* volume, const DCGridPlacement* placement);
  void placeSource(uint32_t index, const DCGridPlacement& placement);
  /** The field a scalar source adds to (checked by the API layer). */
  void setSourceField(uint32_t index, uint32_t field);
  /** Slots from textures the caller owns (referenced, not copied). */
  void setSolidTexture(uint32_t index, WGPUTexture sdf, const DCGridSolid* solid);
  void setSourceTexture(uint32_t index, WGPUTexture volume, const DCGridPlacement* placement);
  /** Overwrites part of a slot set from host memory. */
  void updateSolid(uint32_t index, const uint32_t* offset, const DCGridHostVolume& region);
  void updateSource(uint32_t index, const uint32_t* offset, const DCGridHostVolume& region);
  void setInflowMap(uint32_t face, const float* values);
  /** Weather terrain (the adaptive grid with the weather extension). */
  virtual void setTerrain(const DCGridTerrainMap*) { throw std::invalid_argument("Terrains need the weather extension"); }

  /** Records a field resample into a 3D texture; false while the field pipelines compile. */
  bool sampleField(DCGridField field, WGPUTexture target);
  /** A field read back to the host (`volume` is null on failure), delivered from poll(). */
  using FieldCallback = std::function<void(DCGridResult result, const DCGridHostVolume* volume)>;
  /** Resamples a field to `size` texels and reads it back once the simulation is ready (checked by the API layer). */
  void readField(DCGridField field, const std::array<uint32_t, 3>& size, FieldCallback callback);

  /**
   * Overwrites the density and velocity (each optional) from volumes over the domain; the adaptive
   * grid first adapts to them. Not ready until poll() has finished it.
   */
  void setFields(const DCGridHostVolume* density, const DCGridHostVolume* velocity);
  /** Serialized state (null on failure), delivered from poll(). Steps wait (not ready) until it is recorded. */
  using StateCallback = std::function<void(DCGridResult result, const std::vector<uint8_t>* state)>;
  void saveState(StateCallback callback);
  /** Restores a saved state of a simulation with the same description; not ready until poll() has finished it. */
  void loadState(const uint8_t* data, size_t size);
  /** Submits recorded work. */
  void flush();
  /** Blocks until the GPU finished all submitted work (native tools only). */
  void waitIdle() { runner_.waitIdle(); }

 protected:
  friend class Renderer;
  enum class State { Building, Resetting, Ready, Failed };

  /** WGSL constants and modules the grid's pipelines are built from (without raymarch/field). */
  virtual std::string gridSource() const = 0;
  /** Starts building the grid's pipelines (into builds_). */
  virtual void build() = 0;
  /** Records the reset commands. */
  virtual void recordReset() = 0;
  /** Advances the initialization after a reset; true when done. */
  virtual bool advanceInit() { return true; }
  /** Records one step (submitted by step()). */
  virtual void recordStep() = 0;
  /** Called after a step was submitted. */
  virtual void afterStep() {}
  /** A readback requested by the last step has not arrived yet. */
  virtual bool readbackPending() const { return false; }
  /** Recomputes the fluidity of all cells (after the solids changed). */
  virtual void updateFluidity() = 0;

  // Initial fields (setFields): the grid's part of init.wgsl, its set_fields dispatch, and the
  // adaptive grid's adaptation to the fields (before set_fields runs)
  virtual std::string initSource() const = 0;
  virtual void runSetFields() = 0;
  virtual void beginFieldInit() {}
  /** Records an init.wgsl kernel with the fields' bind group. */
  void runInit(const std::string& name, std::array<uint32_t, 3> workgroups);
  struct FieldInit {
    Texture density, velocity;
    BindGroup group;
    uint32_t mask = 0;
    bool started = false;
  };
  std::optional<FieldInit> fieldInit_;

  // Checkpoints: the buffers that hold the state, and host state besides them
  virtual std::vector<const Buffer*> stateBuffers() const = 0;
  virtual nlohmann::json hostState() const { return nlohmann::json::object(); }
  virtual void restoreHostState(const nlohmann::json&) {}
  /** After loading: the state is complete once this is false (the adaptive grid's pending scores). */
  bool loading_ = false;
  /** Records the extinction bounds emptySpace() reads (empty-space skipping in the raymarch). */
  virtual void prepareEmptySpace() = 0;
  virtual const GridTables* tables() const { return nullptr; }

  /** The user's WGSL hooks (DCGridDesc.userCode), with no-op definitions of those it leaves out. */
  std::string userSource() const;
  /** Throws for DCGRID_CRITERION_USER without a userScore hook. */
  void checkUserCriterion(const DCGridDesc& d) const;
  /** The user's code defines userForce (apply_user_force runs) and userScore. */
  bool userForce_ = false, userScore_ = false;
  /** The density or an extra scalar field has buoyancy (apply_smoke_buoyancy runs). */
  bool smokeBuoyancy() const {
    bool any = desc_.densityBuoyancy != 0;
    for (uint32_t k = 0; k < desc_.scalarCount; k++) any |= desc_.scalars[k].buoyancy != 0;
    return any;
  }
  /** Recomputes what depends on the solids (fluidity; the render module's light volume). */
  void solidsChanged();
  /** Ready, or resetting with the reset commands recorded (the grid can take updates). */
  bool resetRecorded() const { return state_ == State::Ready || (state_ == State::Resetting && !resetRequested_); }
  void bindBuffers(const std::vector<const Buffer*>& buffers);
  void run(const std::string& name, std::array<uint32_t, 3> workgroups, std::array<uint32_t, 4> args = {});
  void run(const std::string& name, uint32_t workgroups1d, std::array<uint32_t, 4> args = {}) {
    run(name, wg1d(workgroups1d), args);
  }
  /** Records a params update before the next recorded commands. */
  void writeParams();
  void fail(const std::string& message);
  WGPUPipelineLayout layoutWithGroup3(WGPUBindGroupLayout group3);

  /**
   * Reads GPU data back to the host: once the simulation is ready, `record` records copies into a
   * staging buffer (MapRead | CopyDst) it returns (or null to try again at a later poll), which is
   * submitted and mapped; poll() then calls `deliver` with its bytes (null on failure, also when the
   * simulation fails or is destroyed first).
   */
  void readBack(std::function<std::unique_ptr<Buffer>()> record, std::function<void(const std::vector<uint8_t>*)> deliver);

  const GpuContext& ctx_;
  /** DCGridDesc.userCode, owned (desc_.userCode points into it). */
  std::string userCode_;
  /** The weather extension's description, owned (desc_.nextInChain points to it with the extension). */
  DCGridWeatherDesc weatherCopy_{};
  DCGridDesc desc_;
  Runner runner_;
  Buffer paramsBuffer_;
  SceneFlags flags_;
  ViewState view_;
  /** Changes with every step and reset (the render module recomputes its light volume). */
  uint64_t version_ = 0;
  std::vector<std::shared_ptr<PipelineBuild>> builds_;
  std::unordered_map<std::string, ComputePipeline> pipelines_;
  BindGroupLayout groupLayout_, sceneLayout_;
  PipelineLayout computeLayout_;
  BindGroup group_, sceneGroup_;

 private:
  /** A solid or source slot: a volume uploaded from host memory, or a texture of the caller's. */
  struct SceneVolume {
    Texture owned;
    GpuHandle<WGPUTexture, wgpuTextureRelease> external;
    TextureView externalView;
    bool set() const { return owned.texture || external; }
    WGPUTextureView view() const { return owned.texture ? owned.view : externalView.get(); }
    void clear() {
      owned = Texture();
      externalView.reset();
      external.reset();
    }
  };

  void rebuildSceneGroup();
  void submitBeforeReplacingSceneTextures();
  void uploadFaceMaps();
  void storeSolid(uint32_t index, const DCGridHostVolume* sdf, const DCGridSolid* solid);
  void storeSource(uint32_t index, const DCGridHostVolume* volume, const DCGridPlacement* placement);
  /** Stores a solid's placement and motion in the uniform's tables. */
  void placeSolidRows(uint32_t index, const DCGridSolid& solid);
  void placeSourceRows(uint32_t index, const DCGridPlacement& placement);
  /** Checks and references a caller's texture for a slot; returns whether it holds vectors. */
  bool referenceTexture(SceneVolume& slot, WGPUTexture texture, bool solid);
  void updateSlot(SceneVolume& slot, const char* what, uint32_t index, const uint32_t* offset,
                  const DCGridHostVolume& region);

  struct HostRead {
    std::function<std::unique_ptr<Buffer>()> record;
    std::function<void(const std::vector<uint8_t>*)> deliver;
    std::unique_ptr<Buffer> staging;
    std::vector<uint8_t> bytes;
    bool recorded = false, done = false, ok = false;
  };
  /** Records reads that can be, and delivers finished ones. */
  void processReads();
  std::vector<std::shared_ptr<HostRead>> reads_;
  /** processReads is running (recording polls, which must not process the reads again). */
  bool processingReads_ = false;

  State state_ = State::Building;
  bool resetRequested_ = true;
  std::string error_;
  uint64_t steps_ = 0;
  std::vector<uint64_t> stepsInFlight_;
  std::vector<PipelineLayout> extraLayouts_;

  std::array<SceneVolume, DCGRID_MAX_SOLIDS> solids_;
  std::array<SceneVolume, DCGRID_MAX_SOURCES> sources_;
  /** Bound to empty slots. */
  Texture emptyVolume_;
  Texture faceMaps_;
  Sampler sceneSampler_;
  std::array<std::vector<float>, 6> faceMapData_;

  /** Saves waiting to be recorded (steps wait for them). */
  int savesWaiting_ = 0;
  std::shared_ptr<PipelineBuild> initBuild_;
  BindGroupLayout initLayout_;

  // Field output (built on first use)
  std::shared_ptr<PipelineBuild> fieldBuild_;
  std::array<BindGroupLayout, 3> fieldLayouts_;
};
