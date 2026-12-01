// Scene input and field output for the C API: source volumes, fluidity after the solids changed and
// resampling a field into a dense array (as apply_sources, update_fluidity and field.wgsl on WebGPU).
#include "dcgrid.h"
#include "dcgrid_sampling.cuh"
#include "dcgrid_utils.cuh"
#include "utils/sim_utils.h"

__global__ void k_dcgrid_apply_sources(DCGrid *grid) {
  USE_CELL_INDEX
  USE_CELL_POS
  const int scale = 1 << grid->blockLevels[blockIndex];
  grid->density[cellIndex] += params.dt * sourceDensityAt(x, y, z, scale);
  grid->velocity[cellIndex] += params.dt * sourceVelocityAt(x, y, z, scale);
}

// Field numbers: DCGRID_FIELD_* (include/dcgrid/dcgrid.h)
__global__ void k_dcgrid_sample_field(DCGrid *grid, float *out, int3 n,
                                      int channels, int field) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  const int z = blockIdx.z * blockDim.z + threadIdx.z;
  if (x >= n.x || y >= n.y || z >= n.z)
    return;
  const float3 pos = (make_float3(x, y, z) + .5f) / make_float3(n) *
                     make_float3(params.gx, params.gy, params.gz);
  MarchAux aux;
  samplePrecise(grid, pos, aux);
  float4 v = make_float4(aux.density, 0.f, 0.f, 0.f);
  if (field == 1)
    v = make_float4(aux.interpolate(grid->velocity), 0.f);
  else if (field == 2)
    v.x = aux.interpolate(grid->fluidity);
  else if (field == 3)
    v.x = aux.scale;
  float *o = out + ((size_t(z) * n.y + y) * n.x + x) * channels;
  o[0] = v.x;
  if (channels == 4) {
    o[1] = v.y;
    o[2] = v.z;
    o[3] = v.w;
  }
}
