// Initial fields (dcgridSetFields): density and velocity volumes over the whole domain, voxels on its
// corners as for the scene volumes, read in full precision (float32, interpolated here: they are not
// filterable). args.a: bit 0 the density is set, bit 1 the velocity. Each grid module appends its
// set_fields kernel (and DCGrid an add_field_scores kernel for the adaptation).

@group(3) @binding(0) var seedDensity: texture_3d<f32>;
@group(3) @binding(1) var seedVelocity: texture_3d<f32>;

// Trilinear sample at a point in finest cells
fn seedSample(t: texture_3d<f32>, p: vec3f) -> vec4f {
  let n = vec3i(textureDimensions(t));
  let g = vec3f(f32(params.gx), f32(params.gy), f32(params.gz));
  let x = clamp(p / g, vec3f(0.0), vec3f(1.0)) * vec3f(n - 1);
  let i0 = min(vec3i(floor(x)), n - 1);
  let i1 = min(i0 + 1, n - 1);
  let f = x - vec3f(i0);
  var r = vec4f(0.0);
  for (var k = 0; k < 8; k++) {
    let hi = vec3i(k & 1, (k >> 1) & 1, (k >> 2) & 1) == vec3i(1);
    let w = select(1.0 - f, f, hi);
    r += w.x * w.y * w.z * textureLoad(t, select(i0, i1, hi), 0);
  }
  return r;
}

fn seedDensitySet() -> bool { return (args.a & 1u) != 0u; }
fn seedVelocitySet() -> bool { return (args.a & 2u) != 0u; }
fn seedDensityAt(p: vec3f) -> f32 { return seedSample(seedDensity, p).x; }
fn seedVelocityAt(p: vec3f) -> vec3f { return seedSample(seedVelocity, p).xyz; }
