#pragma once
#include <cuda_runtime.h>
#include <dcgrid/cuda.h>

class FluidSimulation {
public:
  FluidSimulation(const int3 &size);
  virtual ~FluidSimulation();

  virtual void init() = 0;
  virtual void reset() = 0;
  virtual void adaptTopology() = 0;

  virtual void advectVelocity() = 0;
  virtual void project() = 0;
  virtual void projectLocal() = 0;
  virtual void advectDensity() = 0;

  virtual void render(cudaSurfaceObject_t dest, const int2 &resolution,
                      const float3 &eyePos, const float3 &eyeDir,
                      const float &fov, const float3 &sunDir) = 0;

  virtual void debugStats() = 0;

  // The C API (src/api_cuda.cpp)
  /** Adds the source volumes (params.sources) at each cell's center. */
  virtual void applySources() = 0;
  /** Recomputes the fluidity of all cells after the solids changed. */
  virtual void updateFluidity() = 0;
  /** Resamples a field (DCGRID_FIELD_*) into n texels of `channels` (1 or 4) floats in device memory. */
  virtual void sampleField(int field, float *out, const int3 &n, int channels) = 0;
  virtual void stats(DCGridStats &s) const = 0;

  /** Jacobi iteration pairs per level below the coarsest and on the coarsest (0: the grid's default). */
  int pressureSmoothing = 0, pressureCoarseSmoothing = 0;

protected:
  int3 size;
  size_t numCells;
};