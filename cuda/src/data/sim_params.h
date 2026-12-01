#pragma once
#include <cuda_runtime.h>

enum class RenderChannel {
  Fluid,

  Density,
  Velocity,
  Fluidity,

  Resolution,
};

struct SimParams {
  // Timestep
  float dt;

  // Grid parameters
  int gx;
  int gy;
  int gz;
  float dx;
  float rdx;

  // Adaptivity: DCGRID_CRITERION_* (include/dcgrid/dcgrid.h), static focus (xyz as a fraction of
  // the domain, w: radius without refinement / gx), density at which the density criterion scores 1
  int criterion;
  float4 focus;
  float density_scale;
  // Factor on the density per step (dissipation)
  float density_decay;

  // Scene input (the C API): solid signed distance [m] and sources as 3D textures (voxels on the
  // domain's corners), per-face boundaries with optional inflow maps (finest cells along the face)
  bool enable_additional_solids;
  cudaTextureObject_t solid_sdf;
  int3 solid_size;
  bool sources;
  cudaTextureObject_t source_density, source_velocity;
  int3 source_density_size, source_velocity_size;
  int face_type[6];
  float4 face_value[6];
  const float4 *face_map[6];

  // Rendering
  bool render_solids;
  bool render_shadows;
  bool render_precise;
  RenderChannel render_channel;
  float aa_samples;

  // Colors
  float ambient;
  float3 background_color;
  float3 floor_color;
  float3 smoke_color;
  float3 scene_color;

  static SimParams defaultParams();
};