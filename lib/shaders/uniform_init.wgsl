// The uniform grid's part of init.wgsl.

@compute @workgroup_size(8, 8, 4)
fn set_fields(@builtin(global_invocation_id) g: vec3u) {
  if (!inDomain(g)) { return; }
  let i = idx3(i32(g.x), i32(g.y), i32(g.z));
  let p = vec3f(g) + .5;
  if (seedDensitySet()) { density[i] = seedDensityAt(p); }
  if (seedVelocitySet()) {
    let v = seedVelocityAt(p);
    velocity[3u * i] = v.x;
    velocity[3u * i + 1u] = v.y;
    velocity[3u * i + 2u] = v.z;
  }
}
