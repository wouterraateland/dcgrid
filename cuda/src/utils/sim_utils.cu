#include "helper_cuda.h"
#include "helper_math.h"
#include "sdf.cuh"
#include "sim_utils.h"

__constant__ SimParams params;
void copySimParamsToDevice(SimParams &h_params) {
  cudaMemcpyToSymbol(params, &h_params, sizeof(SimParams));
}

__device__ float3 domainSize() { return make_float3(params.gx, params.gy, params.gz); }

// Texture coordinates of a point (finest cells) in a scene volume of n voxels per axis, with voxels
// on the domain's corners (as in lib/shaders/common.wgsl)
__device__ float3 volumeCoords(const float3 &p, const int3 &n) {
  const float3 size = make_float3(n);
  return p / domainSize() * (size - 1.f) / size + .5f / size;
}

__device__ float solidDistance(const float3 &p) {
  const float3 q = clamp(p, make_float3(0.f), domainSize());
  const float outside = length(p - q);
  const float3 uvw = volumeCoords(q, params.solid_size);
  const float d = tex3D<float>(params.solid_sdf, uvw.x, uvw.y, uvw.z) * params.rdx;
  // Outside, the distance to the nearest domain point bounds the distance to any solid
  return outside > 0.f ? fmaxf(outside, d - outside) : d;
}

__device__ float getCellFluidity(const int &x, const int &y, const int &z,
                                 const int &scale) {
  static const float sqrt3 = 1.73205f; // = sqrt(3)

  if (!params.enable_additional_solids)
    return 1.f;

  const float d = solidDistance((make_float3(x, y, z) + .5f) * scale);
  const float sceneOverlap = clamp(.5f - d / (scale * sqrt3), 0.f, 1.f);

  return 1.f - sceneOverlap;
}

__device__ float sourceDensityAt(const int &x, const int &y, const int &z,
                                 const int &scale) {
  const float3 uvw = volumeCoords((make_float3(x, y, z) + .5f) * scale,
                                  params.source_density_size);
  return params.source_density ? tex3D<float>(params.source_density, uvw.x, uvw.y, uvw.z) : 0.f;
}

__device__ float3 sourceVelocityAt(const int &x, const int &y, const int &z,
                                   const int &scale) {
  const float3 uvw = volumeCoords((make_float3(x, y, z) + .5f) * scale,
                                  params.source_velocity_size);
  if (!params.source_velocity)
    return make_float3(0.f);
  return make_float3(tex3D<float4>(params.source_velocity, uvw.x, uvw.y, uvw.z));
}

// Face types (DCGRID_FACE_*)
#define FACE_NO_SLIP 0
#define FACE_FREE_SLIP 1
#define FACE_INFLOW 2
#define FACE_OUTFLOW 3

// The face whose condition applies to a cell outside the domain (6: inside). Where faces meet,
// inflow wins over no-slip, no-slip over outflow, outflow over free-slip, then the lower index.
__device__ int boundaryFace(const int &x, const int &y, const int &z,
                            const int &scale) {
  const bool outside[6] = {x < 0, x * scale >= params.gx, y < 0,
                           y * scale >= params.gy, z < 0,
                           z * scale >= params.gz};
  const int rank[4] = {1, 3, 0, 2};
  int best = 6, bestRank = 4;
  for (int f = 0; f < 6; f++)
    if (outside[f]) {
      const int r = rank[min(params.face_type[f], 3)];
      if (r < bestRank) {
        best = f;
        bestRank = r;
      }
    }
  return best;
}

// Inflow velocity and density of face f next to a cell
__device__ float4 faceValue(const int &f, const int &x, const int &y,
                            const int &z, const int &scale) {
  const float4 *map = params.face_map[f];
  if (!map)
    return params.face_value[f];
  // Map texels are finest cells along the face's two other axes (x-faces: y, z; y: x, z; z: x, y)
  const int px = x * scale, py = y * scale, pz = z * scale;
  int u, v, w, h;
  if (f / 2 == 0) {
    u = py, v = pz, w = params.gy, h = params.gz;
  } else if (f / 2 == 1) {
    u = px, v = pz, w = params.gx, h = params.gz;
  } else {
    u = px, v = py, w = params.gx, h = params.gy;
  }
  u = clamp(u, 0, w - 1);
  v = clamp(v, 0, h - 1);
  return map[(size_t)v * w + u];
}

__device__ float3 velocityBndCond(const float3 &velocity, const int &x,
                                  const int &y, const int &z,
                                  const int &scale) {
  const int f = boundaryFace(x, y, z, scale);
  if (f == 6)
    return velocity;
  switch (params.face_type[f]) {
  case FACE_INFLOW:
    return make_float3(faceValue(f, x, y, z, scale));
  case FACE_OUTFLOW:
    return velocity;
  case FACE_FREE_SLIP: {
    float3 v = velocity;
    if (f / 2 == 0)
      v.x = 0.f;
    else if (f / 2 == 1)
      v.y = 0.f;
    else
      v.z = 0.f;
    return v;
  }
  default:
    return make_float3(0.f);
  }
}

__device__ float densityBndCond(const float &density, const int &x,
                                const int &y, const int &z, const int &scale) {
  const int f = boundaryFace(x, y, z, scale);
  if (f == 6)
    return density;
  switch (params.face_type[f]) {
  case FACE_INFLOW:
    return faceValue(f, x, y, z, scale).w;
  case FACE_OUTFLOW:
    return density;
  default:
    return 0.f;
  }
}
