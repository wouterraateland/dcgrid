#include "raymarching.cuh"
#include "uniformgrid.h"
#include "utils/grid_math.cuh"

#include "uniformgrid_sampling.cuh"

__global__ void k_uniform_render(UniformGrid *grid, cudaSurfaceObject_t dest,
                                 int2 resolution, float3 eyeOrigin,
                                 float3 eyeDir, float fov, float3 sunDir) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x >= resolution.x || y >= resolution.y)
    return;

  const float cx = .5f * resolution.x;
  const float cy = .5f * resolution.y;
  const float s = fov / fmaxf(cx, cy);
  const float step = 1.f / params.aa_samples;

  const float3 rayOrigin = eyeOrigin * params.rdx;
  float4 sample = make_float4(0.f, 0.f, 0.f, 0.f);
  for (float dx = 0; dx < 1.f; dx += step)
    for (float dy = 0; dy < 1.f; dy += step) {
      const float3 viewDir =
          normalize(make_float3((x + dx - cx) * s, (y + dy - cy) * s, 1.f));
      const float3 rayDir =
          make_float3(viewDir.x, viewDir.z * eyeDir.y - viewDir.y * eyeDir.z,
                      viewDir.y * eyeDir.y + viewDir.z * eyeDir.z);

      sample += params.render_precise
                    ? raymarch<UniformGrid, samplePrecise>(grid, rayOrigin,
                                                           rayDir, sunDir)
                    : raymarch<UniformGrid, sampleCoarse>(grid, rayOrigin,
                                                          rayDir, sunDir);
    }
  sample *= step * step;

  surf2Dwrite(sample, dest, sizeof(float4) * x, y);
}
