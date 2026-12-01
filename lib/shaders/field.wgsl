// Field output (dcgridSampleField): resamples a field into a 3D texture the caller owns.
// Requires the grid module (sampleGridMode, interpVelocity, interpFluidity, interpScalar, interpWeather).

@group(3) @binding(0) var fieldR32: texture_storage_3d<r32float, write>;
@group(3) @binding(1) var fieldRgba16: texture_storage_3d<rgba16float, write>;
@group(3) @binding(2) var fieldRgba32: texture_storage_3d<rgba32float, write>;

// The hosts look these up by name (FIELD_*).
const FIELD_DENSITY: u32 = 0u;
const FIELD_VELOCITY: u32 = 1u;
const FIELD_FLUIDITY: u32 = 2u;
// Cell size in finest cells (1, 2, 4, ...)
const FIELD_CELL_SIZE: u32 = 3u;
// Extra scalar field i: FIELD_SCALAR_0 + i
const FIELD_SCALAR_0: u32 = 4u;
// Weather field W_* (DCGrid with the weather extension): FIELD_WEATHER_0 + W_*
const FIELD_WEATHER_0: u32 = 8u;

// args.a, b, c: target size; args.d: FIELD_*. Texels sample the domain at their centers.
fn fieldValue(gid: vec3u) -> vec4f {
  let pos = (vec3f(gid) + .5) / vec3f(f32(args.a), f32(args.b), f32(args.c)) * domainSize();
  let aux = sampleGridMode(pos, true);
  if (args.d >= FIELD_WEATHER_0) { return vec4f(interpWeather(aux, args.d - FIELD_WEATHER_0), 0.0, 0.0, 0.0); }
  if (args.d >= FIELD_SCALAR_0) { return vec4f(interpScalar(aux, args.d - FIELD_SCALAR_0), 0.0, 0.0, 0.0); }
  switch (args.d) {
    case FIELD_VELOCITY: { return vec4f(interpVelocity(aux), 0.0); }
    case FIELD_FLUIDITY: { return vec4f(interpFluidity(aux), 0.0, 0.0, 0.0); }
    case FIELD_CELL_SIZE: { return vec4f(f32(aux.scale), 0.0, 0.0, 0.0); }
    default: { return vec4f(aux.density, 0.0, 0.0, 0.0); }
  }
}

fn inField(gid: vec3u) -> bool { return gid.x < args.a && gid.y < args.b && gid.z < args.c; }

@compute @workgroup_size(4, 4, 4)
fn sample_field_r32float(@builtin(global_invocation_id) gid: vec3u) {
  if (inField(gid)) { textureStore(fieldR32, gid, fieldValue(gid)); }
}

@compute @workgroup_size(4, 4, 4)
fn sample_field_rgba16float(@builtin(global_invocation_id) gid: vec3u) {
  if (inField(gid)) { textureStore(fieldRgba16, gid, fieldValue(gid)); }
}

@compute @workgroup_size(4, 4, 4)
fn sample_field_rgba32float(@builtin(global_invocation_id) gid: vec3u) {
  if (inField(gid)) { textureStore(fieldRgba32, gid, fieldValue(gid)); }
}
