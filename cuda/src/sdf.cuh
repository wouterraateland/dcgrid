#pragma once
#include "utils/sim_utils.h"
#include <cuda_runtime.h>
#include <helper_math.h>

// Central differences over half a cell (the volume is sampled with trilinear filtering)
#define EPSILON .5f

// Solids come from the scene's signed distance volume (sim_utils.cu)
inline __device__ float sceneSDF(const float3 &pos) {
  return params.enable_additional_solids ? solidDistance(pos) : 1e9f;
}

inline __device__ float3 estimateNormal(const float3 &p) {
  return normalize(
      make_float3(sceneSDF(make_float3(p.x + EPSILON, p.y, p.z)) -
                      sceneSDF(make_float3(p.x - EPSILON, p.y, p.z)),
                  sceneSDF(make_float3(p.x, p.y + EPSILON, p.z)) -
                      sceneSDF(make_float3(p.x, p.y - EPSILON, p.z)),
                  sceneSDF(make_float3(p.x, p.y, p.z + EPSILON)) -
                      sceneSDF(make_float3(p.x, p.y, p.z - EPSILON))));
}

#undef EPSILON