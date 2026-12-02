// DCGrid's part of init.wgsl.

@compute @workgroup_size(64)
fn set_fields(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCell(wid, nwg, lid);
  if (!c.valid) { return; }
  let p = (vec3f(c.pos) + .5) * f32(1 << c.level);
  if (seedDensitySet()) { cellData[c.cellIndex] = seedDensityAt(p); }
  if (seedVelocitySet()) { setVelocity(c.cellIndex, seedVelocityAt(p)); }
}

// While the grid adapts to new fields: subblocks score their cells' density as the density criterion
// does and their speed in finest cells per second, so the grid refines where the fields are nonzero
@compute @workgroup_size(64)
fn add_field_scores(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let subblockIndex = wgLinear(wid, nwg) * 64u + lid;
  if (subblockIndex >= 8u * params.M || scores[subblockIndex] == -FLT_MAX) { return; }
  let bp = blockPos[subblockIndex / 8u];
  let scale = 1 << u32(bp.w);
  var score = 0.0;
  for (var i = 0u; i < 8u; i++) {
    let cell = 8u * subblockIndex + i;
    let p = (vec3f(bp.xyz | cellOffset(cell % BV)) + .5) * f32(scale);
    if (seedDensitySet()) { score += abs(seedDensityAt(p)) / params.densityScale; }
    if (seedVelocitySet()) { score += length(seedVelocityAt(p)) * params.rdx; }
  }
  scores[subblockIndex] += score;
}
