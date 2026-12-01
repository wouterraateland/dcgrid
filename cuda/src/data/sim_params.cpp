#include "sim_params.h"
#include <helper_math.h>

SimParams SimParams::defaultParams() {
  SimParams params;
  params.gx = 128;
  params.gy = 128;
  params.gz = 128;
  params.dx = 10000.f / 128;
  params.dt = 3.f;

  params.criterion = 1; // vorticity
  params.focus = make_float4(.5f, .5f, .5f, 0.f);
  params.density_scale = .002f;
  params.density_decay = 1.f;

  // Scene input: none, no-slip walls
  params.enable_additional_solids = false;
  params.solid_sdf = 0;
  params.solid_size = make_int3(1, 1, 1);
  params.sources = false;
  params.source_density = params.source_velocity = 0;
  params.source_density_size = params.source_velocity_size = make_int3(1, 1, 1);
  for (int f = 0; f < 6; f++) {
    params.face_type[f] = 0;
    params.face_value[f] = make_float4(0.f);
    params.face_map[f] = nullptr;
  }

  // Rendering
  params.render_solids = true;
  params.render_shadows = true;
  params.render_precise = true;
  params.render_channel = RenderChannel::Resolution;
  params.aa_samples = 1.f;

  // Colors
  params.ambient = .3f;
  params.background_color = make_float3(0.f, 0.f, 0.f);
  params.floor_color = make_float3(178.f, 158.f, 135.f) / 255.f;
  params.smoke_color = make_float3(.9f, .9f, .9f);
  params.scene_color = make_float3(107.f, 163.f, 204.f) / 255.f;

  return params;
}
