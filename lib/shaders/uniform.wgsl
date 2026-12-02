// Port of uniformgrid/*.cu. Sizes are in params: N (cells) and MIP (cells incl. mipmaps).

@group(0) @binding(1) var<storage, read_write> density: array<f32>;
@group(0) @binding(2) var<storage, read_write> velocity: array<f32>;
@group(0) @binding(3) var<storage, read_write> fluidity: array<f32>;
@group(0) @binding(4) var<storage, read_write> pressure: array<f32>;
// temp aliases: t_velocity [0, 3N), t_density [0, N), t_pressure [0, MIP), divergence [MIP, 2 MIP)
@group(0) @binding(5) var<storage, read_write> temp: array<f32>;
// Extra scalar fields, N floats each
@group(0) @binding(6) var<storage, read_write> scalars: array<f32>;

fn densityAt(i: u32) -> f32 { return density[i]; }
fn fluidityAt(i: u32) -> f32 { return fluidity[i]; }
fn scalarAt(k: u32, i: u32) -> f32 { return scalars[k * params.N + i]; }
fn velocityAt(i: u32) -> vec3f { return vec3f(velocity[3u * i], velocity[3u * i + 1u], velocity[3u * i + 2u]); }

fn idx3(x: i32, y: i32, z: i32) -> u32 { return u32((z * params.gy + y) * params.gx + x); }

fn mipmapIdx(x: i32, y: i32, z: i32, scale: i32) -> u32 {
  let n = u32(params.gx) * u32(params.gy) * u32(params.gz);
  var offset = 0u;
  for (var s = 1u; s < u32(scale); s *= 2u) { offset += n / (s * s * s); }
  return offset + u32((z * (params.gy / scale) + y) * (params.gx / scale) + x);
}

struct Sample {
  x0: i32, y0: i32, z0: i32,
  i: array<u32, 8>,
  w: array<f32, 8>,
  wAcc: f32,
}

// INIT_SAMPLE; order 000, 001, 010, 011, 100, 101, 110, 111 (xyz)
fn initSample(pos: vec3f) -> Sample {
  var s: Sample;
  let p = pos - .5;
  let f = floor(p);
  let p0 = vec3i(f);
  let c0 = clampPos(p0);
  let c1 = clampPos(p0 + 1);
  let d = p - f;
  let D = 1.0 - d;
  s.x0 = p0.x; s.y0 = p0.y; s.z0 = p0.z;
  s.i[0] = idx3(c0.x, c0.y, c0.z);
  s.i[1] = idx3(c0.x, c0.y, c1.z);
  s.i[2] = idx3(c0.x, c1.y, c0.z);
  s.i[3] = idx3(c0.x, c1.y, c1.z);
  s.i[4] = idx3(c1.x, c0.y, c0.z);
  s.i[5] = idx3(c1.x, c0.y, c1.z);
  s.i[6] = idx3(c1.x, c1.y, c0.z);
  s.i[7] = idx3(c1.x, c1.y, c1.z);
  s.w[0] = fluidity[s.i[0]] * D.x * D.y * D.z;
  s.w[1] = fluidity[s.i[1]] * D.x * D.y * d.z;
  s.w[2] = fluidity[s.i[2]] * D.x * d.y * D.z;
  s.w[3] = fluidity[s.i[3]] * D.x * d.y * d.z;
  s.w[4] = fluidity[s.i[4]] * d.x * D.y * D.z;
  s.w[5] = fluidity[s.i[5]] * d.x * D.y * d.z;
  s.w[6] = fluidity[s.i[6]] * d.x * d.y * D.z;
  s.w[7] = fluidity[s.i[7]] * d.x * d.y * d.z;
  s.wAcc = 0.0;
  for (var k = 0; k < 8; k++) { s.wAcc += s.w[k]; }
  let wInv = 1.0 / s.wAcc;
  for (var k = 0; k < 8; k++) { s.w[k] *= wInv; }
  return s;
}

fn cornerOffset(k: u32) -> vec3i { return vec3i(i32((k >> 2u) & 1u), i32((k >> 1u) & 1u), i32(k & 1u)); }

fn advectVelocity(pos: vec3f) -> vec3f {
  let s = initSample(pos);
  if (s.wAcc < 1e-6) { return vec3f(0.0); }
  var v = vec3f(0.0);
  for (var k = 0u; k < 8u; k++) {
    let o = cornerOffset(k);
    v += velocityBndCond(velocityAt(s.i[k]), s.x0 + o.x, s.y0 + o.y, s.z0 + o.z, 1) * s.w[k];
  }
  return v;
}

fn advectDensity(pos: vec3f) -> f32 {
  let s = initSample(pos);
  if (s.wAcc < 1e-6) { return 0.0; }
  var q = 0.0;
  for (var k = 0u; k < 8u; k++) {
    let o = cornerOffset(k);
    q += densityBndCond(density[s.i[k]], s.x0 + o.x, s.y0 + o.y, s.z0 + o.z, 1) * s.w[k];
  }
  return q;
}

fn inDomain(g: vec3u) -> bool {
  return g.x < u32(params.gx) && g.y < u32(params.gy) && g.z < u32(params.gz);
}

fn inLevel(g: vec3u, level: u32) -> bool {
  return g.x < (u32(params.gx) >> level) && g.y < (u32(params.gy) >> level) &&
    g.z < (u32(params.gz) >> level);
}

@compute @workgroup_size(8, 8, 4)
fn set_fluidity(@builtin(global_invocation_id) g: vec3u) {
  let level = args.a;
  if (!inLevel(g, level)) { return; }
  let scale = 1 << level;
  let p = vec3i(g);
  fluidity[mipmapIdx(p.x, p.y, p.z, scale)] = getCellFluidity(p.x, p.y, p.z, scale);
}

// Source volumes: density and velocity rates per second at each cell's center
@compute @workgroup_size(8, 8, 4)
fn apply_sources(@builtin(global_invocation_id) g: vec3u) {
  if (!inDomain(g)) { return; }
  let p = vec3i(g);
  let i = idx3(p.x, p.y, p.z);
  let s = sourceAt(p.x, p.y, p.z, 1);
  density[i] += params.dt * s.density;
  for (var k = 0u; k < params.scalarCount; k++) { scalars[k * params.N + i] += params.dt * s.scalars[k]; }
  let v = params.dt * s.velocity;
  velocity[3u * i] += v.x;
  velocity[3u * i + 1u] += v.y;
  velocity[3u * i + 2u] += v.z;
}

@compute @workgroup_size(8, 8, 4)
fn advect_velocity(@builtin(global_invocation_id) g: vec3u) {
  if (!inDomain(g)) { return; }
  let p = vec3i(g);
  let idx = idx3(p.x, p.y, p.z);
  let back = vec3f(g) + .5 - velocityAt(idx) * params.dt * params.rdx;
  let v = advectVelocity(back);
  temp[3u * idx] = v.x;
  temp[3u * idx + 1u] = v.y;
  temp[3u * idx + 2u] = v.z;
}

@compute @workgroup_size(8, 8, 4)
fn advect_density(@builtin(global_invocation_id) g: vec3u) {
  if (!inDomain(g)) { return; }
  let p = vec3i(g);
  let idx = idx3(p.x, p.y, p.z);
  let back = vec3f(g) + .5 - velocityAt(idx) * params.dt * params.rdx;
  temp[idx] = advectDensity(back) * params.densityDecay;
}

// Buoyancy of the density and the extra scalar fields
@compute @workgroup_size(8, 8, 4)
fn apply_smoke_buoyancy(@builtin(global_invocation_id) g: vec3u) {
  if (!inDomain(g)) { return; }
  let p = vec3i(g);
  let i = idx3(p.x, p.y, p.z);
  velocity[3u * i + 1u] += params.dt * smokeLift(density[i], i);
}

// The user's force (userForce hook)
@compute @workgroup_size(8, 8, 4)
fn apply_user_force(@builtin(global_invocation_id) g: vec3u) {
  if (!inDomain(g)) { return; }
  let p = vec3i(g);
  let i = idx3(p.x, p.y, p.z);
  let v = velocityAt(i);
  let a = userForce((vec3f(g) + .5) * params.dx, v, density[i]);
  velocity[3u * i] = v.x + params.dt * a.x;
  velocity[3u * i + 1u] = v.y + params.dt * a.y;
  velocity[3u * i + 2u] = v.z + params.dt * a.z;
}

// Extra scalar fields args.a to args.a + args.b - 1 (at most 3) into the temporary buffer
@compute @workgroup_size(8, 8, 4)
fn advect_scalars(@builtin(global_invocation_id) g: vec3u) {
  if (!inDomain(g)) { return; }
  let p = vec3i(g);
  let idx = idx3(p.x, p.y, p.z);
  let back = vec3f(g) + .5 - velocityAt(idx) * params.dt * params.rdx;
  let s = initSample(back);
  for (var f = 0u; f < args.b; f++) {
    let k = args.a + f;
    var q = 0.0;
    if (s.wAcc >= 1e-6) {
      for (var j = 0u; j < 8u; j++) {
        let o = cornerOffset(j);
        q += scalarBndCond(scalars[k * params.N + s.i[j]], k, s.x0 + o.x, s.y0 + o.y, s.z0 + o.z, 1) * s.w[j];
      }
    }
    temp[f * params.N + idx] = q * params.scalarDecay[k];
  }
}

// ---------------------------------------------------------------- MacCormack advection
//
// Scalars: maccormack_forward writes the semi-Lagrangian result to temp [0, N), maccormack_correct
// the corrected one to temp [N, 2N). Velocity: maccormack_velocity corrects advect_velocity's result
// in temp into the velocity. Next to solids the correction is skipped (the semi-Lagrangian result
// stays): its error estimate mixes in the solid's cells, which left holes in the smoke around solids.

// The sample's corners are all fluid (wAcc is the fluid share of the trilinear weights)
fn allFluid(s: Sample) -> bool { return s.wAcc > .999; }

fn fieldAt(f: u32, i: u32) -> f32 {
  if (f == 0u) { return density[i]; }
  return scalars[(f - 1u) * params.N + i];
}

fn interpolateField(s: Sample, f: u32, fromTemp: bool) -> f32 {
  var q = 0.0;
  for (var k = 0u; k < 8u; k++) {
    let o = cornerOffset(k);
    let v = select(fieldAt(f, s.i[k]), temp[s.i[k]], fromTemp);
    q += fieldBndCond(v, f, s.x0 + o.x, s.y0 + o.y, s.z0 + o.z, 1) * s.w[k];
  }
  return q;
}

// args.a: field
@compute @workgroup_size(8, 8, 4)
fn maccormack_forward(@builtin(global_invocation_id) g: vec3u) {
  if (!inDomain(g)) { return; }
  let p = vec3i(g);
  let idx = idx3(p.x, p.y, p.z);
  let s = initSample(vec3f(g) + .5 - velocityAt(idx) * params.dt * params.rdx);
  var q = 0.0;
  if (s.wAcc >= 1e-6) { q = interpolateField(s, args.a, false); }
  temp[idx] = q;
}

// args.a: field (see the adaptive grid's maccormack_correct)
@compute @workgroup_size(8, 8, 4)
fn maccormack_correct(@builtin(global_invocation_id) g: vec3u) {
  if (!inDomain(g)) { return; }
  let p = vec3i(g);
  let idx = idx3(p.x, p.y, p.z);
  let f = args.a;
  let travel = velocityAt(idx) * params.dt * params.rdx;
  let forward = temp[idx];
  var q = forward;
  let back = initSample(vec3f(g) + .5 - travel);
  let ahead = initSample(vec3f(g) + .5 + travel);
  if (allFluid(back) && allFluid(ahead)) {
    var lo = FLT_MAX;
    var hi = -FLT_MAX;
    for (var k = 0u; k < 8u; k++) {
      if (back.w[k] <= 0.0) { continue; }
      let o = cornerOffset(k);
      let v = fieldBndCond(fieldAt(f, back.i[k]), f, back.x0 + o.x, back.y0 + o.y, back.z0 + o.z, 1);
      lo = min(lo, v);
      hi = max(hi, v);
    }
    // Outside the values the forward step interpolated, keep the semi-Lagrangian result
    let corrected = forward + .5 * (fieldAt(f, idx) - interpolateField(ahead, f, true));
    q = select(corrected, forward, corrected < lo || corrected > hi);
  }
  temp[params.N + idx] = q * fieldDecay(f);
}

// Reads the velocity of its own cell only, so it can write it in place
@compute @workgroup_size(8, 8, 4)
fn maccormack_velocity(@builtin(global_invocation_id) g: vec3u) {
  if (!inDomain(g)) { return; }
  let p = vec3i(g);
  let idx = idx3(p.x, p.y, p.z);
  let u = velocityAt(idx);
  let forward = tempVector(idx);
  var r = forward;
  let ahead = initSample(vec3f(g) + .5 + u * params.dt * params.rdx);
  if (fluidity[idx] > .999 && allFluid(ahead)) {
    var back = vec3f(0.0);
    for (var k = 0u; k < 8u; k++) {
      let o = cornerOffset(k);
      back += velocityBndCond(tempVector(ahead.i[k]), ahead.x0 + o.x, ahead.y0 + o.y, ahead.z0 + o.z, 1) * ahead.w[k];
    }
    var lo = forward;
    var hi = forward;
    let n = neighbors(p.x, p.y, p.z);
    for (var k = 0; k < 6; k++) {
      if (fluidity[n[k]] <= .999) { continue; }
      lo = min(lo, tempVector(n[k]));
      hi = max(hi, tempVector(n[k]));
    }
    // Outside that range the correction would start an oscillation: keep the semi-Lagrangian result
    let corrected = forward + .5 * (u - back);
    r = select(corrected, forward, any(corrected < lo) || any(corrected > hi));
  }
  velocity[3u * idx] = r.x;
  velocity[3u * idx + 1u] = r.y;
  velocity[3u * idx + 2u] = r.z;
}

@compute @workgroup_size(8, 8, 4)
fn calc_divergence(@builtin(global_invocation_id) g: vec3u) {
  if (!inDomain(g)) { return; }
  let x = i32(g.x);
  let y = i32(g.y);
  let z = i32(g.z);
  let idx = idx3(x, y, z);
  let sy = u32(params.gx);
  let sz = u32(params.gx * params.gy);
  let il = select(idx, idx - 1u, x > 0);
  let ir = select(idx, idx + 1u, x < params.gx - 1);
  let id = select(idx, idx - sy, y > 0);
  let iu = select(idx, idx + sy, y < params.gy - 1);
  let ib = select(idx, idx - sz, z > 0);
  let jf = select(idx, idx + sz, z < params.gz - 1);

  pressure[idx] = 0.0;
  temp[idx] = 0.0;

  let vl = velocityBndCond(velocityAt(il), x - 1, y, z, 1);
  let vr = velocityBndCond(velocityAt(ir), x + 1, y, z, 1);
  let vd = velocityBndCond(velocityAt(id), x, y - 1, z, 1);
  let vu = velocityBndCond(velocityAt(iu), x, y + 1, z, 1);
  let vb = velocityBndCond(velocityAt(ib), x, y, z - 1, 1);
  let vf = velocityBndCond(velocityAt(jf), x, y, z + 1, 1);

  // Moving solids push through the faces of the cells they fill
  let fl = fluidity[il];
  let fr = fluidity[ir];
  let fd = fluidity[id];
  let fu = fluidity[iu];
  let fb = fluidity[ib];
  let ff = fluidity[jf];
  temp[params.MIP + idx] = .5 * params.rdx *
    (fr * vr.x + solidFlux(fr, x + 1, y, z, 1).x - fl * vl.x - solidFlux(fl, x - 1, y, z, 1).x +
     fu * vu.y + solidFlux(fu, x, y + 1, z, 1).y - fd * vd.y - solidFlux(fd, x, y - 1, z, 1).y +
     ff * vf.z + solidFlux(ff, x, y, z + 1, 1).z - fb * vb.z - solidFlux(fb, x, y, z - 1, 1).z);
}

// Neighbor indices of a cell (-x, +x, -y, +y, -z, +z), clamped to the domain
fn neighbors(x: i32, y: i32, z: i32) -> array<u32, 6> {
  let idx = idx3(x, y, z);
  let sy = u32(params.gx);
  let sz = u32(params.gx * params.gy);
  return array<u32, 6>(select(idx, idx - 1u, x > 0), select(idx, idx + 1u, x < params.gx - 1),
    select(idx, idx - sy, y > 0), select(idx, idx + sy, y < params.gy - 1),
    select(idx, idx - sz, z > 0), select(idx, idx + sz, z < params.gz - 1));
}

fn tempVector(i: u32) -> vec3f { return vec3f(temp[3u * i], temp[3u * i + 1u], temp[3u * i + 2u]); }

// Vorticity (curl of the fluid velocity) into the temporary buffer
@compute @workgroup_size(8, 8, 4)
fn calc_vorticity(@builtin(global_invocation_id) g: vec3u) {
  if (!inDomain(g)) { return; }
  let p = vec3i(g);
  let n = neighbors(p.x, p.y, p.z);
  let vl = fluidity[n[0]] * velocityAt(n[0]);
  let vr = fluidity[n[1]] * velocityAt(n[1]);
  let vd = fluidity[n[2]] * velocityAt(n[2]);
  let vu = fluidity[n[3]] * velocityAt(n[3]);
  let vb = fluidity[n[4]] * velocityAt(n[4]);
  let vf = fluidity[n[5]] * velocityAt(n[5]);
  let w = .5 * params.rdx * vec3f((vu.z - vd.z) - (vf.y - vb.y), (vf.x - vb.x) - (vr.z - vl.z), (vr.y - vl.y) - (vu.x - vd.x));
  let idx = idx3(p.x, p.y, p.z);
  temp[3u * idx] = w.x;
  temp[3u * idx + 1u] = w.y;
  temp[3u * idx + 2u] = w.z;
}

// Vorticity confinement; needs calc_vorticity first
@compute @workgroup_size(8, 8, 4)
fn apply_vorticity(@builtin(global_invocation_id) g: vec3u) {
  if (!inDomain(g)) { return; }
  let p = vec3i(g);
  let n = neighbors(p.x, p.y, p.z);
  var grad = vec3f(length(tempVector(n[1])) - length(tempVector(n[0])), length(tempVector(n[3])) - length(tempVector(n[2])),
    length(tempVector(n[5])) - length(tempVector(n[4])));
  grad /= length(grad) + 1e-6;
  let idx = idx3(p.x, p.y, p.z);
  let v = velocityAt(idx) + cross(grad, tempVector(idx)) * params.vortConfinement * params.dt;
  velocity[3u * idx] = v.x;
  velocity[3u * idx + 1u] = v.y;
  velocity[3u * idx + 2u] = v.z;
}

@compute @workgroup_size(8, 8, 4)
fn restrict_divergence(@builtin(global_invocation_id) g: vec3u) {
  let level = args.a;
  if (!inLevel(g, level)) { return; }
  let p = vec3i(g);
  let scale = 1 << level;
  let childScale = scale / 2;
  let w = u32(params.gx / childScale);
  let h = u32(params.gy / childScale);
  let idx = mipmapIdx(p.x, p.y, p.z, scale);
  let i000 = mipmapIdx(p.x * 2, p.y * 2, p.z * 2, childScale);

  pressure[idx] = 0.0;
  temp[idx] = 0.0;
  temp[params.MIP + idx] = .125 * (
    temp[params.MIP + i000] + temp[params.MIP + i000 + 1u] +
    temp[params.MIP + i000 + w] + temp[params.MIP + i000 + w + 1u] +
    temp[params.MIP + i000 + w * h] + temp[params.MIP + i000 + w * h + 1u] +
    temp[params.MIP + i000 + w * h + w] + temp[params.MIP + i000 + w * h + w + 1u]);
}

fn readP(i: u32, fromTemp: bool) -> f32 {
  if (fromTemp) { return temp[i]; }
  return pressure[i];
}

// args.a = level, args.b = 0: pressure -> t_pressure, 1: t_pressure -> pressure
@compute @workgroup_size(8, 8, 4)
fn jacobi(@builtin(global_invocation_id) g: vec3u) {
  let level = args.a;
  if (!inLevel(g, level)) { return; }
  let x = i32(g.x);
  let y = i32(g.y);
  let z = i32(g.z);
  let scale = 1 << level;
  let idx = mipmapIdx(x, y, z, scale);
  let alpha = params.dx * params.dx * f32(scale * scale);
  let w = params.gx / scale;
  let h = params.gy / scale;
  let d = params.gz / scale;
  let uw = u32(w);
  let uwh = u32(w * h);
  let fromTemp = args.b == 1u;

  let pl = readP(select(idx, idx - 1u, x > 0), fromTemp);
  let pr = readP(select(idx, idx + 1u, x < w - 1), fromTemp);
  let pd = readP(select(idx, idx - uw, y > 0), fromTemp);
  let pu = readP(select(idx, idx + uw, y < h - 1), fromTemp);
  let pb = readP(select(idx, idx - uwh, z > 0), fromTemp);
  let pf = readP(select(idx, idx + uwh, z < d - 1), fromTemp);

  let result = (pl + pr + pd + pu + pb + pf - alpha * temp[params.MIP + idx]) / 6.0;
  if (fromTemp) { pressure[idx] = result; } else { temp[idx] = result; }
}

@compute @workgroup_size(8, 8, 4)
fn prolongate(@builtin(global_invocation_id) g: vec3u) {
  let level = args.a;
  if (!inLevel(g, level)) { return; }
  let x = i32(g.x);
  let y = i32(g.y);
  let z = i32(g.z);
  let scale = 1 << level;
  let w = params.gx / scale;
  let h = params.gy / scale;
  let d = params.gz / scale;
  let idx = mipmapIdx(x, y, z, scale);
  let i000 = i32(mipmapIdx(x / 2, y / 2, z / 2, 2 * scale));

  let sx = select(2 * (x % 2) - 1, 0, x == 0 || x == w - 1);
  let sy = select(2 * (y % 2) - 1, 0, y == 0 || y == h - 1);
  let sz = select(2 * (z % 2) - 1, 0, z == 0 || z == d - 1);

  let i001 = i000 + sx;
  let i010 = i000 + sy * w / 2;
  let i011 = i010 + sx;
  let i100 = i000 + sz * (w / 2) * (h / 2);
  let i101 = i100 + sx;
  let i110 = i100 + sy * (w / 2);
  let i111 = i110 + sx;

  pressure[idx] = (27.0 * pressure[i000] +
    9.0 * (pressure[i001] + pressure[i010] + pressure[i100]) +
    3.0 * (pressure[i011] + pressure[i101] + pressure[i110]) + pressure[i111]) / 64.0;
}

@compute @workgroup_size(8, 8, 4)
fn apply_pressure(@builtin(global_invocation_id) g: vec3u) {
  if (!inDomain(g)) { return; }
  let x = i32(g.x);
  let y = i32(g.y);
  let z = i32(g.z);
  let idx = idx3(x, y, z);
  let sy = u32(params.gx);
  let sz = u32(params.gx * params.gy);
  let il = select(idx, idx - 1u, x > 0);
  let ir = select(idx, idx + 1u, x < params.gx - 1);
  let id = select(idx, idx - sy, y > 0);
  let iu = select(idx, idx + sy, y < params.gy - 1);
  let ib = select(idx, idx - sz, z > 0);
  let jf = select(idx, idx + sz, z < params.gz - 1);

  let alpha = .5 * params.rdx;
  let p = pressure[idx];
  velocity[3u * idx] -= alpha * (fluidity[ir] * (pressure[ir] - p) + fluidity[il] * (p - pressure[il]));
  velocity[3u * idx + 1u] -= alpha * (fluidity[iu] * (pressure[iu] - p) + fluidity[id] * (p - pressure[id]));
  velocity[3u * idx + 2u] -= alpha * (fluidity[jf] * (pressure[jf] - p) + fluidity[ib] * (p - pressure[ib]));
  // Cells without fluid move with their solid
  if (fluidity[idx] < 1e-6) {
    let v = solidCellVelocity(vec3f(f32(x), f32(y), f32(z)) + .5);
    velocity[3u * idx] = v.x;
    velocity[3u * idx + 1u] = v.y;
    velocity[3u * idx + 2u] = v.z;
  }
}

// Raymarch sampling (sampleCoarse / samplePrecise)
fn sampleGrid(pos: vec3f) -> Aux { return sampleGridMode(pos, params.renderPrecise != 0u); }

// trilinear: interpolated; otherwise the value of the cell containing pos
fn sampleGridMode(pos: vec3f, trilinear: bool) -> Aux {
  var aux: Aux;
  aux.scale = 1;
  if (!trilinear) {
    aux.ipos = clampPos(vec3i(floor(pos)));
    let i = idx3(aux.ipos.x, aux.ipos.y, aux.ipos.z);
    for (var k = 0u; k < 8u; k++) { aux.ci[k] = i; }
    aux.density = density[i];
    return aux;
  }
  let p = pos - .5;
  let f = floor(p);
  aux.ipos = vec3i(f);
  aux.fraction = p - f;
  let c = clampPos(aux.ipos);
  let xs = select(0u, 1u, aux.ipos.x < params.gx - 1);
  let ys = select(0u, u32(params.gx), aux.ipos.y < params.gy - 1);
  let zs = select(0u, u32(params.gx * params.gy), aux.ipos.z < params.gz - 1);
  aux.ci[0] = idx3(c.x, c.y, c.z);
  aux.ci[1] = aux.ci[0] + zs;
  aux.ci[2] = aux.ci[0] + ys;
  aux.ci[3] = aux.ci[1] + ys;
  aux.ci[4] = aux.ci[0] + xs;
  aux.ci[5] = aux.ci[4] + zs;
  aux.ci[6] = aux.ci[4] + ys;
  aux.ci[7] = aux.ci[6] + zs;
  aux.density = interpDensity(aux);
  return aux;
}

// ---------------------------------------------------------------- empty-space skipping
//
// Extinction bounds per brick of BRICK³ cells, including the one-cell ring trilinear sampling
// reads, and per super brick of 4³ bricks. Stored in the temporary buffer, which is free between
// steps: bricks at [0, nb), super bricks after them.

const BRICK: i32 = 8;

fn brickCounts() -> vec3i { return vec3i(iDivUp(params.gx, BRICK), iDivUp(params.gy, BRICK), iDivUp(params.gz, BRICK)); }
fn superCounts() -> vec3i { return (brickCounts() + 3) / 4; }
fn brickIdx(b: vec3i) -> u32 { let n = brickCounts(); return u32((b.z * n.y + b.y) * n.x + b.x); }
fn superIdx(s: vec3i) -> u32 {
  let n = brickCounts();
  let m = superCounts();
  return u32(n.x * n.y * n.z) + u32((s.z * m.y + s.y) * m.x + s.x);
}

@compute @workgroup_size(4, 4, 4)
fn brick_extinction(@builtin(global_invocation_id) g: vec3u) {
  let b = vec3i(g);
  if (any(b >= brickCounts())) { return; }
  let lo = max(b * BRICK - 1, vec3i(0));
  let hi = min(b * BRICK + BRICK + 1, vec3i(params.gx, params.gy, params.gz));
  var e = 0.0;
  for (var z = lo.z; z < hi.z; z++) {
    for (var y = lo.y; y < hi.y; y++) {
      for (var x = lo.x; x < hi.x; x++) {
        let i = idx3(x, y, z);
        e = max(e, abs(density[i]) + scalarExtinction(i));
      }
    }
  }
  temp[brickIdx(b)] = e;
}

@compute @workgroup_size(4, 4, 4)
fn superbrick_extinction(@builtin(global_invocation_id) g: vec3u) {
  let s = vec3i(g);
  if (any(s >= superCounts())) { return; }
  let n = brickCounts();
  var e = 0.0;
  for (var z = 4 * s.z; z < min(4 * s.z + 4, n.z); z++) {
    for (var y = 4 * s.y; y < min(4 * s.y + 4, n.y); y++) {
      for (var x = 4 * s.x; x < min(4 * s.x + 4, n.x); x++) { e = max(e, temp[brickIdx(vec3i(x, y, z))]); }
    }
  }
  temp[superIdx(s)] = e;
}

fn emptySpace(pos: vec3f) -> EmptyBox {
  let b = clampPos(vec3i(floor(pos))) / BRICK;
  let s = b / 4;
  if (temp[superIdx(s)] <= EMPTY_EPS) {
    let lo = vec3f(s * 4 * BRICK);
    return EmptyBox(true, lo, lo + f32(4 * BRICK));
  }
  let lo = vec3f(b * BRICK);
  return EmptyBox(temp[brickIdx(b)] <= EMPTY_EPS, lo, lo + f32(BRICK));
}

// Terrain hooks; weather scenes only run on DCGrid
fn terrainHeightCells(x: f32, z: f32) -> f32 { return 0.0; }
fn terrainOverlap(x: i32, y: i32, z: i32, scale: i32) -> f32 { return 0.0; }
fn terrainColor(p: vec3f) -> vec3f { return vec3f(.5); }
fn terrainNormal(p: vec3f) -> vec3f { return vec3f(0.0, 1.0, 0.0); }

// The weather extension runs on DCGrid only (field output reads 0)
fn interpWeather(aux: Aux, field: u32) -> f32 { return 0.0; }
