// The CUDA backend behind the C API (include/dcgrid/cuda.h).
#include "api_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "api.h"
#include "dcgrid/fluid_simulation_dcgrid.h"
#include "uniformgrid/fluid_simulation_uniform.h"
#include "utils/sim_utils.h"

namespace {
void cudaCheck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

/** A volume as a 3D CUDA array with a trilinear texture over it (normalized coordinates, clamped). */
struct Volume {
  cudaArray_t array = nullptr;
  cudaTextureObject_t texture = 0;
  int3 size = make_int3(1, 1, 1);

  Volume() = default;
  Volume(const DCGridHostVolume& v, bool vector) {
    size = make_int3(int(v.size[0]), int(v.size[1]), int(v.size[2]));
    const size_t voxels = size_t(v.size[0]) * v.size[1] * v.size[2];
    const cudaChannelFormatDesc format =
        vector ? cudaCreateChannelDesc<float4>() : cudaCreateChannelDesc<float>();
    const cudaExtent extent = make_cudaExtent(v.size[0], v.size[1], v.size[2]);
    cudaCheck(cudaMalloc3DArray(&array, &format, extent), "Allocating a volume");
    std::vector<float> data;
    const float* src = v.data;
    if (vector && v.channels != 4) {
      // Vector volumes may come with 3 channels; textures need 4
      data.assign(voxels * 4, 0.f);
      for (size_t i = 0; i < voxels; i++)
        for (int c = 0; c < 3; c++) data[4 * i + c] = v.data[i * v.channels + c];
      src = data.data();
    }
    cudaMemcpy3DParms copy = {};
    copy.srcPtr = make_cudaPitchedPtr(const_cast<float*>(src), v.size[0] * (vector ? 16 : 4), v.size[0], v.size[1]);
    copy.dstArray = array;
    copy.extent = extent;
    copy.kind = cudaMemcpyHostToDevice;
    cudaCheck(cudaMemcpy3D(&copy), "Uploading a volume");
    cudaResourceDesc resource = {};
    resource.resType = cudaResourceTypeArray;
    resource.res.array.array = array;
    cudaTextureDesc tex = {};
    for (int i = 0; i < 3; i++) tex.addressMode[i] = cudaAddressModeClamp;
    tex.filterMode = cudaFilterModeLinear;
    tex.readMode = cudaReadModeElementType;
    tex.normalizedCoords = 1;
    cudaCheck(cudaCreateTextureObject(&texture, &resource, &tex, nullptr), "Creating a volume texture");
  }
  Volume(const Volume&) = delete;
  Volume& operator=(Volume&& o) noexcept {
    std::swap(array, o.array);
    std::swap(texture, o.texture);
    std::swap(size, o.size);
    return *this;
  }
  ~Volume() {
    if (texture) cudaDestroyTextureObject(texture);
    if (array) cudaFreeArray(array);
  }
};

/**
 * All CUDA simulations share one `__constant__` parameter block per device. An operation selects its
 * simulation's device, copies its parameters and launches its kernels on the legacy default stream
 * while holding this lock; the next operation's copy to the constant block waits on that stream for
 * the kernels before it. So simulations may be used from several threads (one thread per simulation
 * at a time); their host-side work does not overlap.
 */
std::recursive_mutex& cudaLock() {
  static std::recursive_mutex m;
  return m;
}

struct DeviceLock {
  std::lock_guard<std::recursive_mutex> lock{cudaLock()};
  explicit DeviceLock(int device) { cudaCheck(cudaSetDevice(device), "Selecting the CUDA device"); }
};

/** Focus points and criterion weights are WebGPU only. */
void checkRefinement(uint32_t focusCount, const float* weights) {
  if (focusCount != 0 || std::any_of(weights, weights + DCGRID_CRITERION_COUNT, [](float w) { return w != 0; }))
    throw Unsupported("Focus points and criterion weights are WebGPU only");
}

void validateVolume(const DCGridHostVolume& v, bool vector) {
  if (!v.data || v.size[0] == 0 || v.size[1] == 0 || v.size[2] == 0)
    throw std::invalid_argument("A volume needs data and a nonzero size");
  if (vector ? (v.channels != 3 && v.channels != 4) : v.channels != 1)
    throw std::invalid_argument(vector ? "Vector volumes need 3 or 4 channels" : "Scalar volumes need 1 channel");
}

class CudaSimulation : public DCGridSimulation {
 public:
  CudaSimulation(int device, const DCGridDesc& desc) : device_(device), desc_(desc) {
    if (desc.nextInChain) throw Unsupported("Extensions (the weather extension) are WebGPU only");
    desc_.nextInChain = nullptr;
    if (desc.vorticityConfinement != 0) throw Unsupported("Vorticity confinement is WebGPU only");
    if (desc.scalarCount != 0) throw Unsupported("Extra scalar fields are WebGPU only");
    if (desc.densityBuoyancy != 0) throw Unsupported("Buoyancy is WebGPU only");
    if (desc.advection != DCGRID_ADVECTION_SEMI_LAGRANGIAN) throw Unsupported("MacCormack advection is WebGPU only");
    if ((desc.userCode && *desc.userCode) || desc.criterion == DCGRID_CRITERION_USER)
      throw Unsupported("WGSL hooks are WebGPU only");
    checkRefinement(desc.focusCount, desc.criterionWeights);
    DeviceLock lock(device_);
    params_ = SimParams::defaultParams();
    params_.gx = int(desc.size[0]);
    params_.gy = int(desc.size[1]);
    params_.gz = int(desc.size[2]);
    params_.dx = desc.cellSize;
    params_.rdx = 1 / desc.cellSize;
    applyStepParams();
    // The constructors reset the grid, which reads the parameters on the device
    copySimParamsToDevice(params_);
    const int3 size = make_int3(params_.gx, params_.gy, params_.gz);
    if (desc.grid == DCGRID_GRID_ADAPTIVE)
      sim_ = std::make_unique<FluidSimulationDCGrid>(size, desc.maxBlocks);
    else
      sim_ = std::make_unique<FluidSimulationUniform>(size);
    applyStepParams();
    cudaCheck(cudaGetLastError(), "Creating the simulation");
    cudaCheck(cudaEventCreateWithFlags(&lastStep_, cudaEventDisableTiming), "Creating an event");
  }

  ~CudaSimulation() override {
    std::lock_guard<std::recursive_mutex> lock(cudaLock());
    cudaSetDevice(device_);
    cudaDeviceSynchronize();
    sim_.reset();
    for (float4* map : faceMaps_)
      if (map) cudaFree(map);
    if (lastStep_) cudaEventDestroy(lastStep_);
  }

  void poll() override { checkError(); }
  bool ready() const override { return error_.empty(); }
  std::string error() const override { return error_; }

  void reset() override {
    DeviceLock lock(device_);
    sync();
    sim_->reset();
    checkError();
  }

  bool step() override {
    if (!error_.empty()) return false;
    DeviceLock lock(device_);
    sync();
    if (params_.sources) sim_->applySources();
    sim_->advectVelocity();
    sim_->adaptTopology();
    sim_->project();
    sim_->advectDensity();
    cudaEventRecord(lastStep_);
    steps_++;
    checkError();
    return true;
  }

  uint32_t stepsInFlight() override { return steps_ > 0 && cudaEventQuery(lastStep_) == cudaErrorNotReady ? 1 : 0; }
  const DCGridDesc& desc() const override { return desc_; }

  void setStepParams(const DCGridStepParams& p) override {
    // Weather step params change nothing here (no weather), but the chain must be valid
    findChained(p.nextInChain, DCGRID_STYPE_WEATHER_STEP_PARAMS, {DCGRID_STYPE_WEATHER_STEP_PARAMS}, "DCGridStepParams");
    DCGridDesc d = desc_;
    d.dt = p.dt;
    d.criterion = p.criterion;
    std::copy(p.focus, p.focus + 4, d.focus);
    d.densityScale = p.densityScale;
    std::copy(p.faces, p.faces + 6, d.faces);
    d.pressureSmoothing = p.pressureSmoothing;
    d.pressureCoarseSmoothing = p.pressureCoarseSmoothing;
    d.densityDissipation = p.densityDissipation;
    if (p.vorticityConfinement != 0) throw Unsupported("Vorticity confinement is WebGPU only");
    if (p.densityBuoyancy != 0) throw Unsupported("Buoyancy is WebGPU only");
    if (p.advection != DCGRID_ADVECTION_SEMI_LAGRANGIAN) throw Unsupported("MacCormack advection is WebGPU only");
    if (p.criterion == DCGRID_CRITERION_USER) throw Unsupported("WGSL hooks are WebGPU only");
    checkRefinement(p.focusCount, p.criterionWeights);
    if (!(d.dt > 0)) throw std::invalid_argument("The time step must be positive");
    if (d.pressureSmoothing > 100 || d.pressureCoarseSmoothing > 100)
      throw std::invalid_argument("At most 100 pressure iterations per level");
    if (!(d.densityDissipation >= 0) || !std::isfinite(d.densityDissipation))
      throw std::invalid_argument("Dissipation is zero or positive");
    for (const DCGridFace& f : d.faces)
      if (f.type > DCGRID_FACE_OUTFLOW) throw std::invalid_argument("Unknown face type");
    desc_ = d;
    applyStepParams();
  }

  void setSolids(const DCGridHostVolume* sdf) override {
    if (sdf) validateVolume(*sdf, false);
    DeviceLock lock(device_);
    solids_ = sdf ? Volume(*sdf, false) : Volume();
    params_.enable_additional_solids = sdf != nullptr;
    params_.solid_sdf = solids_.texture;
    params_.solid_size = solids_.size;
    sync();
    sim_->updateFluidity();
    checkError();
  }

  void setSources(const DCGridHostVolume* density, const DCGridHostVolume* velocity) override {
    if (density) validateVolume(*density, false);
    if (velocity) validateVolume(*velocity, true);
    DeviceLock lock(device_);
    sourceDensity_ = density ? Volume(*density, false) : Volume();
    sourceVelocity_ = velocity ? Volume(*velocity, true) : Volume();
    params_.sources = density || velocity;
    params_.source_density = sourceDensity_.texture;
    params_.source_density_size = sourceDensity_.size;
    params_.source_velocity = sourceVelocity_.texture;
    params_.source_velocity_size = sourceVelocity_.size;
  }

  void setInflowMap(uint32_t face, const float* values) override {
    DeviceLock lock(device_);
    if (faceMaps_[face]) {
      cudaDeviceSynchronize();
      cudaFree(faceMaps_[face]);
      faceMaps_[face] = nullptr;
    }
    if (values) {
      const uint32_t* g = desc_.size;
      const size_t u = face / 2 == 0 ? g[1] : g[0], v = face / 2 == 2 ? g[1] : g[2];
      cudaCheck(cudaMalloc(&faceMaps_[face], u * v * sizeof(float4)), "Allocating an inflow map");
      cudaCheck(cudaMemcpy(faceMaps_[face], values, u * v * sizeof(float4), cudaMemcpyHostToDevice),
                "Uploading an inflow map");
    }
    params_.face_map[face] = faceMaps_[face];
  }

  void stats(DCGridStats& s) const override {
    DeviceLock lock(device_);
    sim_->stats(s);
    s.steps = steps_;
  }

  void sampleField(DCGridField field, float* out, const uint32_t size[3], uint32_t channels) {
    DeviceLock lock(device_);
    sync();
    sim_->sampleField(int(field), out, make_int3(int(size[0]), int(size[1]), int(size[2])), int(channels));
    checkError();
  }

  /** Samples into device memory and copies to the host: the callback runs before this returns. */
  void readField(DCGridField field, const uint32_t* size, DCGridFieldCallback callback, void* userdata) override {
    const uint32_t channels = field == DCGRID_FIELD_VELOCITY ? 4 : 1;
    const size_t n = size_t(channels) * size[0] * size[1] * size[2];
    DeviceLock lock(device_);
    struct DeviceArray {
      float* data = nullptr;
      ~DeviceArray() {
        if (data) cudaFree(data);
      }
    } device;
    cudaCheck(cudaMalloc(&device.data, 4 * n), "Allocating a field readback");
    sampleField(field, device.data, size, channels);
    std::vector<float> host(n);
    cudaCheck(cudaMemcpy(host.data(), device.data, 4 * n, cudaMemcpyDeviceToHost), "Reading a field back");
    const DCGridHostVolume volume{{size[0], size[1], size[2]}, channels, host.data()};
    callback(DCGRID_SUCCESS, &volume, userdata);
  }

  FluidSimulation& sim() { return *sim_; }
  SimParams& params() { return params_; }
  /** Copies the parameters to the device (all CUDA simulations share them). */
  void sync() {
    DeviceLock lock(device_);
    copySimParamsToDevice(params_);
  }

 private:
  void applyStepParams() {
    params_.dt = desc_.dt;
    params_.criterion = int(desc_.criterion);
    params_.focus = make_float4(desc_.focus[0], desc_.focus[1], desc_.focus[2], desc_.focus[3]);
    params_.density_scale = desc_.densityScale;
    params_.density_decay = std::exp(-desc_.densityDissipation * desc_.dt);
    for (int f = 0; f < 6; f++) {
      const DCGridFace& face = desc_.faces[f];
      params_.face_type[f] = int(face.type);
      params_.face_value[f] = make_float4(face.velocity[0], face.velocity[1], face.velocity[2], face.density);
    }
    if (sim_) {
      sim_->pressureSmoothing = int(desc_.pressureSmoothing);
      sim_->pressureCoarseSmoothing = int(desc_.pressureCoarseSmoothing);
    }
  }

  void checkError() {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess && error_.empty()) error_ = std::string("CUDA: ") + cudaGetErrorString(e);
  }

  int device_;
  DCGridDesc desc_;
  SimParams params_;
  std::unique_ptr<FluidSimulation> sim_;
  Volume solids_, sourceDensity_, sourceVelocity_;
  float4* faceMaps_[6] = {};
  cudaEvent_t lastStep_ = nullptr;
  uint64_t steps_ = 0;
  std::string error_;
};

CudaSimulation* cuda(DCGridSimulation* sim) { return dynamic_cast<CudaSimulation*>(sim); }
}  // namespace

FluidSimulation* cudaSimulation(DCGridSimulation* sim) {
  CudaSimulation* s = cuda(sim);
  return s ? &s->sim() : nullptr;
}

SimParams* cudaParams(DCGridSimulation* sim) {
  CudaSimulation* s = cuda(sim);
  return s ? &s->params() : nullptr;
}

void cudaSyncParams(DCGridSimulation* sim) {
  if (CudaSimulation* s = cuda(sim)) s->sync();
}

extern "C" {

DCGridResult dcgridCreateCUDA(int deviceOrdinal, const DCGridDesc* desc, DCGridSimulation** sim) {
  return guard([&] {
    if (!desc || !sim) throw std::invalid_argument("dcgridCreateCUDA needs a description and an output");
    *sim = nullptr;
    for (uint32_t s : desc->size)
      if (s < 8 || s > 4096) throw std::invalid_argument("Each grid dimension needs 8 to 4096 cells");
    if (!(desc->cellSize > 0) || !(desc->dt > 0)) throw std::invalid_argument("The cell size and time step must be positive");
    *sim = new CudaSimulation(deviceOrdinal, *desc);
  });
}

DCGridResult dcgridSampleFieldCUDA(DCGridSimulation* sim, DCGridField field, float* deviceData, const uint32_t size[3],
                                   uint32_t channels) {
  return guard([&] {
    CudaSimulation* s = cuda(sim);
    if (!s) throw std::invalid_argument("Not a CUDA simulation");
    if (!deviceData || !size || (channels != 1 && channels != 4) || field > DCGRID_FIELD_CELL_SIZE)
      throw std::invalid_argument("dcgridSampleFieldCUDA needs a field, device memory, a size and 1 or 4 channels");
    s->sampleField(field, deviceData, size, channels);
  });
}

}  // extern "C"
