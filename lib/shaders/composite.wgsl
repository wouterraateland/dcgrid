// Composites the slabs of several simulations' renders (render_slabs) front to back into one image.
// Within a slab, the domains' media mix: their opacities combine, and their colors in proportion.

struct Composite { count: u32, slabs: u32, premultiplied: u32, hdr: u32 }

@group(0) @binding(0) var<uniform> comp: Composite;
@group(0) @binding(1) var slabs0: texture_2d_array<f32>;
@group(0) @binding(2) var slabs1: texture_2d_array<f32>;
@group(0) @binding(3) var slabs2: texture_2d_array<f32>;
@group(0) @binding(4) var slabs3: texture_2d_array<f32>;
@group(0) @binding(5) var out8: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(6) var out16: texture_storage_2d<rgba16float, write>;

fn slabAt(i: u32, p: vec2u, k: u32) -> vec4f {
  switch (i) {
    case 0u: { return textureLoad(slabs0, p, k, 0); }
    case 1u: { return textureLoad(slabs1, p, k, 0); }
    case 2u: { return textureLoad(slabs2, p, k, 0); }
    default: { return textureLoad(slabs3, p, k, 0); }
  }
}

@compute @workgroup_size(8, 8)
fn composite(@builtin(global_invocation_id) gid: vec3u) {
  let size = textureDimensions(slabs0);
  if (gid.x >= size.x || gid.y >= size.y) { return; }
  var acc = vec4f(0.0);
  for (var k = 0u; k < comp.slabs && acc.a < .999; k++) {
    var color = vec3f(0.0);
    var alphaSum = 0.0;
    var transmittance = 1.0;
    for (var i = 0u; i < comp.count; i++) {
      let s = slabAt(i, gid.xy, k);
      color += s.rgb;
      alphaSum += s.a;
      transmittance *= 1.0 - clamp(s.a, 0.0, 1.0);
    }
    let alpha = 1.0 - transmittance;
    if (alpha <= 0.0) { continue; }
    // Premultiplied colors scaled to the combined opacity
    acc += (1.0 - acc.a) * vec4f(color * alpha / max(alphaSum, 1e-6), alpha);
  }
  var out = acc;
  if (comp.premultiplied == 0u) { out = vec4f(acc.rgb / max(acc.a, 1e-6), acc.a); }
  if (comp.hdr != 0u) {
    textureStore(out16, gid.xy, out);
  } else {
    textureStore(out8, gid.xy, clamp(out, vec4f(0.0), vec4f(1.0)));
  }
}
