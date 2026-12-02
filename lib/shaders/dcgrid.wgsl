// Port of dcgrid_structure.cu, dcgrid_fluid.cu, dcgrid_multigrid_solver.cu,
// dcgrid_adaptation.cu (non-atomic kernels) and dcgrid_rendering.cu.

@group(0) @binding(4) var<storage, read_write> links: array<u32>;
@group(0) @binding(5) var<storage, read_write> hashTbl: array<u32>;

fn parentIndex(b: u32) -> u32 { return links[b]; }
fn childIndex(s: u32) -> u32 { return links[params.CHILD + s]; }
fn blockFlags(b: u32) -> u32 { return links[params.FLAGS + b]; }
fn blockLoads(l: u32) -> u32 { return links[params.LOADS + l]; }

// Returns (found, value)
fn hashFind(key: u32, level: u32) -> vec2u {
  let o = hashOffset(level);
  let size = hashSize(level);
  var slot = key % size;
  let slot0 = slot;
  loop {
    let k = hashTbl[o + slot];
    if (k == key) { return vec2u(1u, hashTbl[params.HASH_VALUES + o + slot]); }
    if (k == HASH_EMPTY) { break; }
    slot = (slot + 127u) % size;
    if (slot == slot0) { break; }
  }
  return vec2u(0u, NOT_FOUND);
}

fn getBlockIndex(p: vec3i, level: u32) -> u32 {
  if (level >= params.sparseLevels) { return orderedBlockIndex(p, level); }
  return hashFind(gridHash(p), level).y;
}

struct Deep { index: u32, pos: vec3i, level: u32 }

// Find the finest block containing a position, starting at the given level
fn getBlockIndexDeep(posIn: vec3i, levelIn: u32) -> Deep {
  var pos = posIn;
  var level = levelIn;
  if (level < params.sparseLevels) {
    var key = gridHash(pos);
    loop {
      if (level >= params.sparseLevels) { break; }
      let r = hashFind(key, level);
      if (r.x == 1u) { return Deep(r.y, pos, level); }
      level += 1u;
      key >>= 3u;
      pos /= 2;
    }
  }
  return Deep(orderedBlockIndex(pos, level), pos, level);
}

// ---------------------------------------------------------------- structure

@compute @workgroup_size(64)
fn init_apron_indices(@builtin(global_invocation_id) gid: vec3u) {
  let blockIndex = gid.x;
  if (blockIndex >= params.M) { return; }
  let base = blockIndex * AV;
  for (var i = 0u; i < AV; i++) { apron[base + i] = NOT_FOUND; }

  var cellIndex = BV * blockIndex;
  for (var b = 0u; b < 8u; b++) {
    for (var c = 0u; c < 8u; c++) {
      let x = 1 + 2 * i32((b >> 2u) & 1u) + i32((c >> 2u) & 1u);
      let y = 1 + 2 * i32((b >> 1u) & 1u) + i32((c >> 1u) & 1u);
      let z = 1 + 2 * i32(b & 1u) + i32(c & 1u);
      apron[base + u32(AA * x + AW * y + z)] = cellIndex;
      cellIndex += 1u;
    }
  }
}

fn apronAt(blockIndex: u32, i: i32, j: i32, k: i32) -> u32 {
  return blockIndex * AV + u32(AA * i + AW * j + k);
}

// args.a = level
@compute @workgroup_size(4, 4, 4)
fn activate_level(@builtin(global_invocation_id) gid: vec3u) {
  let level = args.a;
  let pos = BW * vec3i(gid);
  let scale = 1 << level;
  if (pos.x * scale >= params.gx || pos.y * scale >= params.gy || pos.z * scale >= params.gz) { return; }

  let blockIndex = getBlockIndex(pos, level);
  if (blockIndex >= levelOffset(level) + maxBlocksLevel(level)) { return; }

  blockPos[blockIndex] = vec4i(pos, i32(level));

  if (level < params.levels - 1u) {
    links[blockIndex] = 8u * getBlockIndex(pos / 2, level + 1u) +
      u32((pos.x % (2 * BW)) + (pos.y % (2 * BW)) / 2 + (pos.z % (2 * BW)) / 4);
  }

  if (level >= 1u && level - 1u >= params.sparseLevels) {
    for (var b = 0u; b < 8u; b++) {
      let d = vec3i(i32((b / 4u) % 2u), i32((b / 2u) % 2u), i32(b % 2u));
      links[params.CHILD + 8u * blockIndex + b] = getBlockIndex(2 * pos + BW * d, level - 1u);
    }
  }

  let i0 = select(1, 0, pos.x > 0);
  let i1 = AW - select(0, 1, (pos.x + BW) * scale >= params.gx);
  let j0 = select(1, 0, pos.y > 0);
  let j1 = AW - select(0, 1, (pos.y + BW) * scale >= params.gy);
  let k0 = select(1, 0, pos.z > 0);
  let k1 = AW - select(0, 1, (pos.z + BW) * scale >= params.gz);

  for (var i = i0; i < i1; i++) {
    for (var j = j0; j < j1; j++) {
      for (var k = k0; k < k1; k++) {
        let nBlockIndex = getBlockIndex(pos + vec3i(i - 1, j - 1, k - 1), level);
        apron[apronAt(blockIndex, i, j, k)] = apron[apronAt(nBlockIndex,
          1 + ((i - 1 + BW) % BW), 1 + ((j - 1 + BW) % BW), 1 + ((k - 1 + BW) % BW))];
      }
    }
  }

  for (var i = 0; i < AW; i++) {
    let ic = clamp(i, 1, BW);
    for (var j = 0; j < AW; j++) {
      let jc = clamp(j, 1, BW);
      for (var k = 0; k < AW; k++) {
        let kc = clamp(k, 1, BW);
        let a = apronAt(blockIndex, i, j, k);
        if (apron[a] == NOT_FOUND) { apron[a] = apron[apronAt(blockIndex, ic, jc, kc)]; }
      }
    }
  }

  for (var i = 1; i <= BW; i++) {
    for (var j = 1; j <= BW; j++) {
      for (var k = 1; k <= BW; k++) {
        let p = pos + vec3i(i - 1, j - 1, k - 1);
        let cellIndex = apron[apronAt(blockIndex, i, j, k)];
        cellData[cellIndex] = 0.0;
        setVelocity(cellIndex, vec3f(0.0));
        cellData[params.FLUID + cellIndex] = getCellFluidity(p.x, p.y, p.z, scale);
        if (isWeather()) {
          for (var f = 0u; f < W_FIELDS; f++) { wSet(f, cellIndex, 0.0); }
          let altitude = (f32(p.y) + .5) * f32(scale) * params.dx;
          wSet(W_T, cellIndex, defaultTemperature(altitude));
          wSet(W_VAPOR, cellIndex, defaultVapor(altitude));
        }
      }
    }
  }
}

// One workgroup per block, one thread per apron cell
@compute @workgroup_size(216)
fn refresh_apron_indices(
  @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u,
  @builtin(local_invocation_index) apronIndex: u32
) {
  let blockIndex = wgLinear(wid, nwg);
  if (blockIndex >= params.M) { return; }
  let bp = blockPos[blockIndex];
  if (bp.w == INACTIVE) { return; }

  // Skip inner cells
  let i = i32(apronIndex) / AA % AW;
  let j = i32(apronIndex) / AW % AW;
  let k = i32(apronIndex) % AW;
  if (i % (AW - 1) != 0 && j % (AW - 1) != 0 && k % (AW - 1) != 0) { return; }

  let a = blockIndex * AV + apronIndex;
  let cellIndex = apron[a];
  let p0 = bp.xyz;
  let level = u32(bp.w);
  var newNeighbor = NOT_FOUND;
  var nPos = vec3i(p0.x + i - 1, p0.y + j - 1, p0.z + k - 1);

  if ((blockFlags(blockIndex) & BLOCK_MOVED) != 0u) {
    let scale = 1 << level;
    if (isOutside(nPos.x, nPos.y, nPos.z, scale)) {
      apron[a] = blockIndex * BV + localCellIndex(vec3i(clamp(i, 1, BW), clamp(j, 1, BW), clamp(k, 1, BW)) - 1);
      return;
    }
    newNeighbor = getBlockIndexDeep(nPos, level).index;
  } else {
    // Search moved or refined neighbors
    let prevNeighbor = cellIndex / BV;
    let cmpFlags = blockFlags(prevNeighbor);
    if ((cmpFlags & BLOCK_MOVED) != 0u) {
      newNeighbor = getBlockIndexDeep(nPos, level).index;
    } else if ((cmpFlags & BLOCK_REFINED) != 0u && u32(blockPos[prevNeighbor].w) > level) {
      newNeighbor = childIndex(cellIndex / 8u);
    }
  }

  if (newNeighbor == NOT_FOUND) { return; }

  let np = blockPos[newNeighbor];
  let s = 1 << (u32(np.w) - level);
  apron[a] = newNeighbor * BV + localCellIndex(nPos / s - np.xyz);
}

// ---------------------------------------------------------------- cell helpers

struct Cell { valid: bool, blockIndex: u32, cellIndex: u32, subblockIndex: u32, pos: vec3i, level: u32, apronIndex: i32 }

fn makeCell(blockIndex: u32, lid: u32) -> Cell {
  var c: Cell;
  c.valid = false;
  if (blockIndex >= params.M) { return c; }
  let bp = blockPos[blockIndex];
  if (bp.w == INACTIVE) { return c; }
  c.valid = true;
  c.blockIndex = blockIndex;
  c.cellIndex = blockIndex * BV + lid;
  c.subblockIndex = c.cellIndex >> 3u;
  let o = cellOffset(lid);
  c.pos = bp.xyz | o;
  c.level = u32(bp.w);
  c.apronIndex = AA * (1 + o.x) + AW * (1 + o.y) + (1 + o.z);
  return c;
}

// USE_CELL_INDEX: one workgroup per block
fn useCell(wid: vec3u, nwg: vec3u, lid: u32) -> Cell { return makeCell(wgLinear(wid, nwg), lid); }

// USE_CELL_INDEX_LEVEL: one workgroup per block of the target level
fn useCellLevel(wid: vec3u, nwg: vec3u, lid: u32, level: u32) -> Cell {
  var c: Cell;
  c.valid = false;
  let local = wgLinear(wid, nwg);
  if (local >= maxBlocksLevel(level)) { return c; }
  let blockIndex = levelOffset(level) + local;
  if (blockIndex >= params.M || u32(blockPos[blockIndex].w) != level) { return c; }
  return makeCell(blockIndex, lid);
}

fn neighbor(c: Cell, offset: i32) -> u32 { return apron[c.blockIndex * AV + u32(c.apronIndex + offset)]; }

// ---------------------------------------------------------------- fluid

// x0 (lower corner, xyz) is a vec4i: a vec3i followed by a scalar is packed in Metal, which the
// Metal backend of wgpu (naga) cannot add to (as_type of packed_int3)
struct Sample { x0: vec4i, scale: i32, i: array<u32, 8>, w: array<f32, 8>, wAcc: f32 }

fn cornerOffset(k: u32) -> vec3i { return vec3i(i32((k >> 2u) & 1u), i32((k >> 1u) & 1u), i32(k & 1u)); }

fn cornerApron(k: u32) -> i32 {
  let o = cornerOffset(k);
  return AA * o.x + AW * o.y + o.z;
}

// The interpolation stencil at a point (finest cells): on the level of the finest block containing
// it, or on a coarser one where the stencil reaches into a coarser block. The apron holds the coarse
// cell covering each fine corner there, which the interpolation would place at the fine corner's
// position, so that the two sides of a level boundary disagree; interpolating on the coarser level
// uses cells both sides share (repeated while that level's stencil reaches coarser still).
struct Stencil { level: u32, x0: vec3i, d: vec3f, i: array<u32, 8> }

fn levelStencil(pos: vec3f) -> Stencil {
  var s: Stencil;
  let ipos = clampPos(vec3i(floor(pos)));
  let r = getBlockIndexDeep(ipos, 0u);
  s.level = r.level;
  var block = r.index;
  for (var iteration = 0; iteration < 8; iteration++) {
    let p = pos / f32(1 << s.level) - .5;
    let f = floor(p);
    s.d = p - f;
    s.x0 = vec3i(f);
    let bp = blockPos[block].xyz;
    let ijk = clamp(s.x0 + 1 - bp, vec3i(0), vec3i(AW - 2));
    let base = AV * block + u32(AA * ijk.x + AW * ijk.y + ijk.z);
    var coarsest = s.level;
    for (var k = 0u; k < 8u; k++) {
      s.i[k] = apron[base + u32(cornerApron(k))];
      coarsest = max(coarsest, u32(blockPos[s.i[k] / BV].w));
    }
    if (coarsest == s.level) { break; }
    let c = getBlockIndexDeep(ipos >> vec3u(coarsest), coarsest);
    s.level = c.level;
    block = c.index;
  }
  return s;
}

fn initSample(pos: vec3f) -> Sample {
  var s: Sample;
  let st = levelStencil(pos);
  s.scale = 1 << st.level;
  let d = st.d;
  let D = 1.0 - d;
  s.x0 = vec4i(st.x0, 0);
  for (var k = 0u; k < 8u; k++) {
    s.i[k] = st.i[k];
    let o = cornerOffset(k);
    let wx = select(D.x, d.x, o.x == 1);
    let wy = select(D.y, d.y, o.y == 1);
    let wz = select(D.z, d.z, o.z == 1);
    s.w[k] = cellData[params.FLUID + s.i[k]] * wx * wy * wz;
  }
  s.wAcc = 0.0;
  for (var k = 0; k < 8; k++) { s.wAcc += s.w[k]; }
  let wInv = 1.0 / s.wAcc;
  for (var k = 0; k < 8; k++) { s.w[k] *= wInv; }
  return s;
}

fn advectVelocity(pos: vec3f) -> vec3f {
  let s = initSample(pos);
  if (s.wAcc < 1e-6) { return vec3f(0.0); }
  var v = vec3f(0.0);
  for (var k = 0u; k < 8u; k++) {
    let p = s.x0.xyz + cornerOffset(k);
    v += velocityBndCond(velocityAt(s.i[k]), p.x, p.y, p.z, s.scale) * s.w[k];
  }
  return v;
}

fn advectDensity(pos: vec3f) -> f32 {
  let s = initSample(pos);
  if (s.wAcc < 1e-6) { return 0.0; }
  var q = 0.0;
  for (var k = 0u; k < 8u; k++) {
    let p = s.x0.xyz + cornerOffset(k);
    q += densityBndCond(cellData[s.i[k]], p.x, p.y, p.z, s.scale) * s.w[k];
  }
  return q;
}

// After the solids changed
@compute @workgroup_size(64)
fn update_fluidity(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCell(wid, nwg, lid);
  if (!c.valid) { return; }
  cellData[params.FLUID + c.cellIndex] = getCellFluidity(c.pos.x, c.pos.y, c.pos.z, 1 << c.level);
}

// Source volumes: density and velocity rates per second at each cell's center
@compute @workgroup_size(64)
fn apply_sources(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCell(wid, nwg, lid);
  if (!c.valid) { return; }
  let scale = 1 << c.level;
  let i = c.cellIndex;
  let s = sourceAt(c.pos.x, c.pos.y, c.pos.z, scale);
  cellData[i] += params.dt * s.density;
  setVelocity(i, velocityAt(i) + params.dt * s.velocity);
  for (var k = 0u; k < params.scalarCount; k++) { cellData[params.SCALARS + k * params.NC + i] += params.dt * s.scalars[k]; }
}

@compute @workgroup_size(64)
fn advect_velocity(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCell(wid, nwg, lid);
  if (!c.valid) { return; }
  var v = vec3f(0.0);
  if (childIndex(c.subblockIndex) == NOT_FOUND) {
    let scale = f32(1 << c.level);
    let back = (vec3f(c.pos) + .5) * scale - velocityAt(c.cellIndex) * params.dt * params.rdx;
    v = advectVelocity(back);
  }
  let b = params.TEMP + 3u * c.cellIndex;
  cellData[b] = v.x;
  cellData[b + 1u] = v.y;
  cellData[b + 2u] = v.z;
}

@compute @workgroup_size(64)
fn advect_density(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCell(wid, nwg, lid);
  if (!c.valid) { return; }
  var q = 0.0;
  if (childIndex(c.subblockIndex) == NOT_FOUND) {
    let scale = f32(1 << c.level);
    let back = (vec3f(c.pos) + .5) * scale - velocityAt(c.cellIndex) * params.dt * params.rdx;
    q = advectDensity(back) * params.densityDecay;
  }
  cellData[params.TEMP + c.cellIndex] = q;
}

// Buoyancy of the density and the extra scalar fields
@compute @workgroup_size(64)
fn apply_smoke_buoyancy(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCell(wid, nwg, lid);
  if (!c.valid) { return; }
  let i = c.cellIndex;
  var v = velocityAt(i);
  v.y += params.dt * smokeLift(cellData[i], i);
  setVelocity(i, v);
}

// The user's force (userForce hook)
@compute @workgroup_size(64)
fn apply_user_force(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCell(wid, nwg, lid);
  if (!c.valid) { return; }
  let i = c.cellIndex;
  let v = velocityAt(i);
  setVelocity(i, v + params.dt * userForce(cellCenter(c) * params.dx, v, cellData[i]));
}

// Extra scalar fields args.a to args.a + args.b - 1 (at most 3) into the temporaries
@compute @workgroup_size(64)
fn advect_scalars(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCell(wid, nwg, lid);
  if (!c.valid) { return; }
  if (childIndex(c.subblockIndex) != NOT_FOUND) {
    for (var f = 0u; f < args.b; f++) { cellData[params.TEMP + f * params.NC + c.cellIndex] = 0.0; }
    return;
  }
  let scale = f32(1 << c.level);
  let back = (vec3f(c.pos) + .5) * scale - velocityAt(c.cellIndex) * params.dt * params.rdx;
  let s = initSample(back);
  for (var f = 0u; f < args.b; f++) {
    let k = args.a + f;
    var q = 0.0;
    if (s.wAcc >= 1e-6) {
      for (var j = 0u; j < 8u; j++) {
        let p = s.x0.xyz + cornerOffset(j);
        q += scalarBndCond(scalarAt(k, s.i[j]), k, p.x, p.y, p.z, s.scale) * s.w[j];
      }
    }
    cellData[params.TEMP + f * params.NC + c.cellIndex] = q * params.scalarDecay[k];
  }
}

// ---------------------------------------------------------------- MacCormack advection
//
// Scalars (maccormack_forward, then maccormack_correct): the forward semi-Lagrangian result goes to
// TEMP (accumulated into coarse cells by the host), the corrected one to TEMP + NC. Velocity
// (maccormack_velocity): from advect_velocity's result in TEMP, corrected in place. Next to solids the
// correction is skipped (the semi-Lagrangian result stays): its error estimate mixes in the solid's
// cells, which left holes in the smoke around solids.

// The sample's corners are all fluid (wAcc is the fluid share of the trilinear weights)
fn allFluid(s: Sample) -> bool { return s.wAcc > .999; }

fn cellCenter(c: Cell) -> vec3f { return (vec3f(c.pos) + .5) * f32(1 << c.level); }

fn fieldAt(f: u32, i: u32) -> f32 {
  if (f == 0u) { return cellData[i]; }
  return scalarAt(f - 1u, i);
}

// Field f (or its forward result in TEMP) interpolated at a sample
fn interpolateField(s: Sample, f: u32, fromTemp: bool) -> f32 {
  var q = 0.0;
  for (var k = 0u; k < 8u; k++) {
    let p = s.x0.xyz + cornerOffset(k);
    let v = select(fieldAt(f, s.i[k]), cellData[params.TEMP + s.i[k]], fromTemp);
    q += fieldBndCond(v, f, p.x, p.y, p.z, s.scale) * s.w[k];
  }
  return q;
}

// args.a: field
@compute @workgroup_size(64)
fn maccormack_forward(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCell(wid, nwg, lid);
  if (!c.valid) { return; }
  var q = 0.0;
  if (childIndex(c.subblockIndex) == NOT_FOUND) {
    let s = initSample(cellCenter(c) - velocityAt(c.cellIndex) * params.dt * params.rdx);
    if (s.wAcc >= 1e-6) { q = interpolateField(s, args.a, false); }
  }
  cellData[params.TEMP + c.cellIndex] = q;
}

// args.a: field. The error estimate is half the difference between the field and the forward result
// traced back; the result is clamped to the values the forward step interpolated.
@compute @workgroup_size(64)
fn maccormack_correct(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCell(wid, nwg, lid);
  if (!c.valid) { return; }
  var q = 0.0;
  if (childIndex(c.subblockIndex) == NOT_FOUND) {
    let f = args.a;
    let travel = velocityAt(c.cellIndex) * params.dt * params.rdx;
    let forward = cellData[params.TEMP + c.cellIndex];
    q = forward;
    let back = initSample(cellCenter(c) - travel);
    let ahead = initSample(cellCenter(c) + travel);
    if (allFluid(back) && allFluid(ahead)) {
      var lo = FLT_MAX;
      var hi = -FLT_MAX;
      for (var k = 0u; k < 8u; k++) {
        if (back.w[k] <= 0.0) { continue; }
        let p = back.x0.xyz + cornerOffset(k);
        let v = fieldBndCond(fieldAt(f, back.i[k]), f, p.x, p.y, p.z, back.scale);
        lo = min(lo, v);
        hi = max(hi, v);
      }
      // Outside the values the forward step interpolated, keep the semi-Lagrangian result
      let corrected = forward + .5 * (fieldAt(f, c.cellIndex) - interpolateField(ahead, f, true));
      q = select(corrected, forward, corrected < lo || corrected > hi);
    }
    q *= fieldDecay(f);
  }
  cellData[params.TEMP + params.NC + c.cellIndex] = q;
}

fn tempVelocity(i: u32) -> vec3f {
  let b = params.TEMP + 3u * i;
  return vec3f(cellData[b], cellData[b + 1u], cellData[b + 2u]);
}

// Reads the velocity of its own cell only, so it can write it in place
@compute @workgroup_size(64)
fn maccormack_velocity(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCell(wid, nwg, lid);
  if (!c.valid || childIndex(c.subblockIndex) != NOT_FOUND) { return; }
  let u = velocityAt(c.cellIndex);
  let forward = tempVelocity(c.cellIndex);
  var r = forward;
  let ahead = initSample(cellCenter(c) + u * params.dt * params.rdx);
  if (fluidityAt(c.cellIndex) > .999 && allFluid(ahead)) {
    var back = vec3f(0.0);
    for (var k = 0u; k < 8u; k++) {
      let p = ahead.x0.xyz + cornerOffset(k);
      back += velocityBndCond(tempVelocity(ahead.i[k]), p.x, p.y, p.z, ahead.scale) * ahead.w[k];
    }
    var lo = forward;
    var hi = forward;
    let offsets = array<i32, 6>(-AA, AA, -AW, AW, -1, 1);
    for (var k = 0; k < 6; k++) {
      let i = neighbor(c, offsets[k]);
      if (fluidityAt(i) <= .999) { continue; }
      lo = min(lo, tempVelocity(i));
      hi = max(hi, tempVelocity(i));
    }
    // Outside that range the correction would start an oscillation: keep the semi-Lagrangian result
    let corrected = forward + .5 * (u - back);
    r = select(corrected, forward, any(corrected < lo) || any(corrected > hi));
  }
  setVelocity(c.cellIndex, r);
}

@compute @workgroup_size(64)
fn calc_divergence(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCell(wid, nwg, lid);
  if (!c.valid) { return; }
  cellData[params.PRES + c.cellIndex] = 0.0;
  cellData[params.TPRES + c.cellIndex] = 0.0;
  cellData[params.DIV + c.cellIndex] = 0.0;
  if (childIndex(c.subblockIndex) != NOT_FOUND) { return; }

  let scale = 1 << c.level;
  let o = c.pos;
  let il = neighbor(c, -AA);
  let ir = neighbor(c, AA);
  let id = neighbor(c, -AW);
  let iu = neighbor(c, AW);
  let ib = neighbor(c, -1);
  let jf = neighbor(c, 1);
  // Boundary conditions apply to apron (out-of-block) neighbors only
  let local = cellOffset(lid);
  var vl = velocityAt(il);
  var vr = velocityAt(ir);
  var vd = velocityAt(id);
  var vu = velocityAt(iu);
  var vb = velocityAt(ib);
  var vf = velocityAt(jf);
  if (local.x == 0) { vl = velocityBndCond(vl, o.x - 1, o.y, o.z, scale); }
  if (local.y == 0) { vd = velocityBndCond(vd, o.x, o.y - 1, o.z, scale); }
  if (local.z == 0) { vb = velocityBndCond(vb, o.x, o.y, o.z - 1, scale); }
  if (local.x == BW - 1) { vr = velocityBndCond(vr, o.x + 1, o.y, o.z, scale); }
  if (local.y == BW - 1) { vu = velocityBndCond(vu, o.x, o.y + 1, o.z, scale); }
  if (local.z == BW - 1) { vf = velocityBndCond(vf, o.x, o.y, o.z + 1, scale); }

  // Moving solids push through the faces of the cells they fill
  let fl = fluidityAt(il);
  let fr = fluidityAt(ir);
  let fd = fluidityAt(id);
  let fu = fluidityAt(iu);
  let fb = fluidityAt(ib);
  let ff = fluidityAt(jf);
  let alpha = .5 * params.rdx / f32(scale);
  cellData[params.DIV + c.cellIndex] = alpha * (
    fr * vr.x + solidFlux(fr, o.x + 1, o.y, o.z, scale).x - fl * vl.x - solidFlux(fl, o.x - 1, o.y, o.z, scale).x +
    fu * vu.y + solidFlux(fu, o.x, o.y + 1, o.z, scale).y - fd * vd.y - solidFlux(fd, o.x, o.y - 1, o.z, scale).y +
    ff * vf.z + solidFlux(ff, o.x, o.y, o.z + 1, scale).z - fb * vb.z - solidFlux(fb, o.x, o.y, o.z - 1, scale).z);
}

@compute @workgroup_size(64)
fn apply_pressure(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCell(wid, nwg, lid);
  if (!c.valid) { return; }
  if (childIndex(c.subblockIndex) != NOT_FOUND) { return; }

  let alpha = .5 * params.rdx / f32(1 << c.level);
  let p = cellData[params.PRES + c.cellIndex];
  let il = neighbor(c, -AA);
  let ir = neighbor(c, AA);
  let id = neighbor(c, -AW);
  let iu = neighbor(c, AW);
  let ib = neighbor(c, -1);
  let jf = neighbor(c, 1);
  var v = velocityAt(c.cellIndex);
  v.x -= alpha * (fluidityAt(ir) * (cellData[params.PRES + ir] - p) + fluidityAt(il) * (p - cellData[params.PRES + il]));
  v.y -= alpha * (fluidityAt(iu) * (cellData[params.PRES + iu] - p) + fluidityAt(id) * (p - cellData[params.PRES + id]));
  v.z -= alpha * (fluidityAt(jf) * (cellData[params.PRES + jf] - p) + fluidityAt(ib) * (p - cellData[params.PRES + ib]));
  // Cells without fluid move with their solid
  if (fluidityAt(c.cellIndex) < 1e-6) { v = solidCellVelocity((vec3f(c.pos) + .5) * f32(1 << c.level)); }
  setVelocity(c.cellIndex, v);
}

// ---------------------------------------------------------------- multigrid

// args.a = level, args.b = 0: pressure -> t_pressure, 1: t_pressure -> pressure
@compute @workgroup_size(64)
fn jacobi(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let level = args.a;
  let c = useCellLevel(wid, nwg, lid, level);
  if (!c.valid) { return; }
  let src = select(params.PRES, params.TPRES, args.b == 1u);
  let dst = select(params.TPRES, params.PRES, args.b == 1u);
  let blockScale = f32(1 << level);
  let alpha = blockScale * blockScale * params.dx * params.dx;
  let sum = cellData[src + neighbor(c, -AA)] + cellData[src + neighbor(c, AA)] +
    cellData[src + neighbor(c, -AW)] + cellData[src + neighbor(c, AW)] +
    cellData[src + neighbor(c, -1)] + cellData[src + neighbor(c, 1)];
  cellData[dst + c.cellIndex] = (sum - alpha * cellData[params.DIV + c.cellIndex]) / 6.0;
}

struct ParentStencil { i: array<u32, 8>, valid: bool }

// Parent cells used for trilinear prolongation (27/9/3/1 weights)
fn parentStencil(c: Cell) -> ParentStencil {
  var s: ParentStencil;
  s.valid = false;
  let parentSubblockIndex = parentIndex(c.blockIndex);
  if (parentSubblockIndex == NOT_FOUND) { return s; }
  s.valid = true;
  let base = (parentSubblockIndex / 8u) * AV;
  let p = (c.pos / 2) % BW;
  let idx = AA * (1 + p.x) + AW * (1 + p.y) + (1 + p.z);
  let i = select(-AA, AA, c.pos.x % 2 != 0);
  let j = select(-AW, AW, c.pos.y % 2 != 0);
  let k = select(-1, 1, c.pos.z % 2 != 0);
  s.i[0] = apron[base + u32(idx)];
  s.i[1] = apron[base + u32(idx + k)];
  s.i[2] = apron[base + u32(idx + j)];
  s.i[3] = apron[base + u32(idx + i)];
  s.i[4] = apron[base + u32(idx + j + k)];
  s.i[5] = apron[base + u32(idx + i + k)];
  s.i[6] = apron[base + u32(idx + i + j)];
  s.i[7] = apron[base + u32(idx + i + j + k)];
  return s;
}

fn prolongScalar(s: ParentStencil, offset: u32) -> f32 {
  return (27.0 * cellData[offset + s.i[0]] +
    9.0 * (cellData[offset + s.i[1]] + cellData[offset + s.i[2]] + cellData[offset + s.i[3]]) +
    3.0 * (cellData[offset + s.i[4]] + cellData[offset + s.i[5]] + cellData[offset + s.i[6]]) +
    cellData[offset + s.i[7]]) / 64.0;
}

// args.a = level
@compute @workgroup_size(64)
fn prolongate(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCellLevel(wid, nwg, lid, args.a);
  if (!c.valid) { return; }
  let s = parentStencil(c);
  if (!s.valid) { return; }
  cellData[params.PRES + c.cellIndex] = prolongScalar(s, params.PRES);
}

// args.a = level, args.b = 0: velocity, 1: scalar field at offset args.c, 2: vector field at offset
// args.c (xyz interleaved). One thread per subblock.
@compute @workgroup_size(64)
fn accumulate(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let level = args.a;
  let localSub = wgLinear(wid, nwg) * 64u + lid;
  let localBlock = localSub / 8u;
  if (localBlock >= maxBlocksLevel(level)) { return; }
  let blockIndex = levelOffset(level) + localBlock;
  if (u32(blockPos[blockIndex].w) != level) { return; }
  let subblockIndex = localSub + 8u * levelOffset(level);

  let parentSubblockIndex = parentIndex(blockIndex);
  if (parentSubblockIndex == NOT_FOUND) { return; }
  let parentCell = 8u * parentSubblockIndex + (subblockIndex % 8u);
  let first = 8u * subblockIndex;

  if (args.b == 0u) {
    var v = vec3f(0.0);
    for (var i = 0u; i < 8u; i++) { v += velocityAt(first + i); }
    setVelocity(parentCell, v * .125);
  } else if (args.b == 2u) {
    var v = vec3f(0.0);
    for (var i = 0u; i < 8u; i++) {
      let b = args.c + 3u * (first + i);
      v += vec3f(cellData[b], cellData[b + 1u], cellData[b + 2u]);
    }
    let b = args.c + 3u * parentCell;
    cellData[b] = v.x * .125;
    cellData[b + 1u] = v.y * .125;
    cellData[b + 2u] = v.z * .125;
  } else {
    let offset = args.c;
    var q = 0.0;
    for (var i = 0u; i < 8u; i++) { q += cellData[offset + first + i]; }
    cellData[offset + parentCell] = q * .125;
  }
}

// ---------------------------------------------------------------- adaptation

fn levelBlocked(level: u32) -> bool {
  if (level == 0u) { return blockLoads(0u) == fullBlocksLevel(0u); }
  return blockLoads(level - 1u) == fullBlocksLevel(level - 1u);
}

// k_dcgrid_calc_vorticity; stored in the temporary buffer (t_velocity alias)
@compute @workgroup_size(64)
fn calc_vorticity(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCell(wid, nwg, lid);
  if (!c.valid) { return; }
  let alpha = .5 * params.rdx / f32(1 << c.level);
  let il = neighbor(c, -AA);
  let ir = neighbor(c, AA);
  let id = neighbor(c, -AW);
  let iu = neighbor(c, AW);
  let ib = neighbor(c, -1);
  let jf = neighbor(c, 1);
  let vl = fluidityAt(il) * velocityAt(il);
  let vr = fluidityAt(ir) * velocityAt(ir);
  let vd = fluidityAt(id) * velocityAt(id);
  let vu = fluidityAt(iu) * velocityAt(iu);
  let vb = fluidityAt(ib) * velocityAt(ib);
  let vf = fluidityAt(jf) * velocityAt(jf);
  let w = alpha * vec3f((vu.z - vd.z) - (vf.y - vb.y), (vf.x - vb.x) - (vr.z - vl.z), (vr.y - vl.y) - (vu.x - vd.x));
  let b = params.TEMP + 3u * c.cellIndex;
  cellData[b] = w.x;
  cellData[b + 1u] = w.y;
  cellData[b + 2u] = w.z;
}

fn vorticityLength(i: u32) -> f32 {
  let b = params.TEMP + 3u * i;
  return length(vec3f(cellData[b], cellData[b + 1u], cellData[b + 2u]));
}

// Vorticity confinement (k_dcgrid_apply_vorticity); needs calc_vorticity first
@compute @workgroup_size(64)
fn apply_vorticity(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCell(wid, nwg, lid);
  if (!c.valid) { return; }
  var grad = vec3f(
    vorticityLength(neighbor(c, AA)) - vorticityLength(neighbor(c, -AA)),
    vorticityLength(neighbor(c, AW)) - vorticityLength(neighbor(c, -AW)),
    vorticityLength(neighbor(c, 1)) - vorticityLength(neighbor(c, -1)));
  grad /= length(grad) + 1e-6;
  let b = params.TEMP + 3u * c.cellIndex;
  let w = vec3f(cellData[b], cellData[b + 1u], cellData[b + 2u]);
  setVelocity(c.cellIndex, velocityAt(c.cellIndex) + cross(grad, w) * params.vortConfinement * params.dt);
}

fn cellScore(criterion: u32, cellIndex: u32) -> f32 {
  if (criterion == CRITERION_USER) {
    let bp = blockPos[cellIndex / BV];
    let p = (vec3f(bp.xyz | cellOffset(cellIndex % BV)) + .5) * f32(1 << u32(bp.w)) * params.dx;
    let s = userScore(p, velocityAt(cellIndex), cellData[cellIndex]);
    return select(0.0, s, s > 0.0);
  }
  if (criterion == CRITERION_SMOKE) {
    if (isWeather()) {
      return 1e3 * (wGet(W_CLOUD, cellIndex) + wGet(W_ICE, cellIndex) + wGet(W_RAIN, cellIndex)) +
        3e2 * SMOKE_DENSITY_RATE * wGet(W_ASH, cellIndex) + cellData[cellIndex] / params.densityScale;
    }
    return cellData[cellIndex] / params.densityScale;
  }
  let b = params.TEMP + 3u * cellIndex;
  return length(vec3f(cellData[b], cellData[b + 1u], cellData[b + 2u]));
}

// Distance to a focus point (the active code path in the CUDA version)
fn focusScore(p: vec3f, focus: vec4f) -> f32 {
  let g = vec3f(f32(params.gx), f32(params.gy), f32(params.gz));
  let d = length(p - focus.xyz * g);
  return select(f32(params.gx) / d, 0.0, d < focus.w * f32(params.gx));
}

fn criterionScore(criterion: u32, subblockIndex: u32, bp: vec4i) -> f32 {
  if (criterion == CRITERION_STATIC) {
    let o = vec3f(f32((subblockIndex >> 2u) & 1u), f32((subblockIndex >> 1u) & 1u), f32(subblockIndex & 1u));
    let p = f32(1 << u32(bp.w)) * (vec3f(bp.xyz) + 2.0 * o + 1.0);
    if (params.focusCount == 0u) { return focusScore(p, params.focus); }
    var s = 0.0;
    for (var i = 0u; i < params.focusCount; i++) { s = max(s, focusScore(p, params.focusPoints[i])); }
    return s;
  }
  // Sum over the subblock's cells (the commented-out code path in the CUDA version)
  var score = 0.0;
  for (var i = 0u; i < 8u; i++) { score += cellScore(criterion, 8u * subblockIndex + i); }
  return score;
}

@compute @workgroup_size(64)
fn calc_subblock_scores(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let subblockIndex = wgLinear(wid, nwg) * 64u + lid;
  let blockIndex = subblockIndex / 8u;
  if (blockIndex >= params.M) { return; }
  let bp = blockPos[blockIndex];
  if (bp.w == INACTIVE || childIndex(subblockIndex) != NOT_FOUND || levelBlocked(u32(bp.w))) {
    scores[subblockIndex] = -FLT_MAX;
    return;
  }

  var score = 0.0;
  if (all(params.criterionWeights == vec4f(0.0))) {
    score = criterionScore(params.criterion, subblockIndex, bp);
  } else {
    for (var c = 0u; c < 4u; c++) {
      let w = params.criterionWeights[c];
      if (w != 0.0) { score += w * criterionScore(c, subblockIndex, bp); }
    }
  }
  if (params.scoreSourceMask != 0u) {
    let scale = 1 << u32(bp.w);
    for (var i = 0u; i < 8u; i++) {
      let cell = 8u * subblockIndex + i;
      let p = (vec3f(bp.xyz | cellOffset(cell % BV)) + .5) * f32(scale);
      score += scoreSourceAt(p);
    }
  }
  scores[subblockIndex] = score;
}

@compute @workgroup_size(64)
fn accumulate_subblock_scores(@builtin(global_invocation_id) gid: vec3u) {
  let blockIndex = gid.x;
  if (blockIndex >= params.M) { return; }
  scores[params.BLOCK_SCORES + blockIndex] = -FLT_MAX;
  let bp = blockPos[blockIndex];
  if (bp.w == INACTIVE || levelBlocked(u32(bp.w))) { return; }
  // Blocks with refined subblocks (negative scores) cannot move
  var sum = 0.0;
  for (var i = 0u; i < 8u; i++) {
    let s = scores[8u * blockIndex + i];
    if (s < 0.0) { return; }
    sum += s;
  }
  scores[params.BLOCK_SCORES + blockIndex] = .125 * sum;
}

// args.a = level, args.b = number of touched blocks. One workgroup per touched block.
@compute @workgroup_size(64)
fn propagate_values(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let t = wgLinear(wid, nwg);
  if (t >= args.b) { return; }
  let blockIndex = work[params.TOUCHED + t];
  if (blockIndex >= params.M || u32(blockPos[blockIndex].w) != args.a) { return; }
  let c = makeCell(blockIndex, lid);
  if (!c.valid) { return; }
  let s = parentStencil(c);
  if (!s.valid) { return; }

  cellData[c.cellIndex] = prolongScalar(s, 0u);
  var v = vec3f(0.0);
  var w = array<f32, 8>(27.0, 9.0, 9.0, 9.0, 3.0, 3.0, 3.0, 1.0);
  for (var k = 0u; k < 8u; k++) { v += w[k] * velocityAt(s.i[k]); }
  setVelocity(c.cellIndex, v / 64.0);
  cellData[params.FLUID + c.cellIndex] = getCellFluidity(c.pos.x, c.pos.y, c.pos.z, 1 << c.level);
  if (isWeather()) {
    for (var f = 0u; f < W_FIELDS; f++) { wSet(f, c.cellIndex, prolongScalar(s, params.W0 + f * params.NC)); }
  }
  for (var k = 0u; k < params.scalarCount; k++) {
    cellData[params.SCALARS + k * params.NC + c.cellIndex] = prolongScalar(s, params.SCALARS + k * params.NC);
  }
}

@compute @workgroup_size(64)
fn fill_hash(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let i = wgLinear(wid, nwg) * 64u + lid;
  if (i < 2u * params.HASH_VALUES) { hashTbl[i] = HASH_EMPTY; }
}

// ---------------------------------------------------------------- empty-space skipping
//
// Per block, an upper bound on the extinction any sample resolving to that block, or to a block
// below it in the hierarchy, can see. Stored in the temporary cell data, which is free between
// steps: from params.TEMP, the bound over a block's own cells; from params.TEMP + params.M, the
// bound over its own cells, its apron and all its descendants.

// Extinction bound of one cell, matching what sampleGrid and shading turn into density
fn cellExtinction(i: u32) -> f32 {
  if (isWeather()) {
    return CLOUD_DENSITY_RATE * (max(wGet(W_CLOUD, i), 0.0) + max(wGet(W_ICE, i), 0.0)) +
      (SMOKE_DENSITY_RATE + FIRE_DENSITY_RATE) * max(wGet(W_ASH, i), 0.0) +
      PRECIPITATION_DENSITY_RATE * max(wGet(W_RAIN, i), 0.0) + abs(cellData[i]) + scalarExtinction(i);
  }
  return abs(cellData[i]) + scalarExtinction(i);
}

var<workgroup> extinctionScratch: array<f32, 64>;

// One workgroup per block: maximum over the block's 64 cells
@compute @workgroup_size(64)
fn block_extinction(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let blockIndex = wgLinear(wid, nwg);
  var e = 0.0;
  if (blockIndex < params.M && blockPos[blockIndex].w != INACTIVE) { e = cellExtinction(blockIndex * BV + lid); }
  extinctionScratch[lid] = e;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (lid < s) { extinctionScratch[lid] = max(extinctionScratch[lid], extinctionScratch[lid + s]); }
    workgroupBarrier();
  }
  if (lid == 0u && blockIndex < params.M) { cellData[params.TEMP + blockIndex] = extinctionScratch[0]; }
}

// One thread per block: include the blocks the apron reads from (trilinear support)
@compute @workgroup_size(64)
fn block_extinction_apron(@builtin(global_invocation_id) gid: vec3u) {
  let blockIndex = gid.x;
  if (blockIndex >= params.M) { return; }
  var e = cellData[params.TEMP + blockIndex];
  if (blockPos[blockIndex].w != INACTIVE) {
    for (var i = 0u; i < AV; i++) {
      let c = apron[blockIndex * AV + i];
      if (c != NOT_FOUND) { e = max(e, cellData[params.TEMP + c / BV]); }
    }
  }
  cellData[(params.TEMP + params.M) + blockIndex] = e;
}

// args.a = level >= 1: fold the (final) bounds of the children at level - 1 into their parents
@compute @workgroup_size(64)
fn block_extinction_up(@builtin(global_invocation_id) gid: vec3u) {
  let level = args.a;
  if (gid.x >= maxBlocksLevel(level)) { return; }
  let blockIndex = levelOffset(level) + gid.x;
  if (u32(blockPos[blockIndex].w) != level) { return; }
  var e = cellData[(params.TEMP + params.M) + blockIndex];
  for (var s = 0u; s < 8u; s++) {
    let child = childIndex(8u * blockIndex + s);
    if (child != NOT_FOUND) { e = max(e, cellData[(params.TEMP + params.M) + child]); }
  }
  cellData[(params.TEMP + params.M) + blockIndex] = e;
}

fn blockBox(blockIndex: u32) -> EmptyBox {
  let bp = blockPos[blockIndex];
  let scale = f32(1 << u32(bp.w));
  let lo = vec3f(bp.xyz) * scale;
  return EmptyBox(true, lo, lo + f32(BW) * scale);
}

// The finest block at pos, or, if it is empty, its largest empty ancestor
fn emptySpace(pos: vec3f) -> EmptyBox {
  var b = getBlockIndexDeep(clampPos(vec3i(floor(pos))), 0u).index;
  if (cellData[(params.TEMP + params.M) + b] > EMPTY_EPS) {
    var box = blockBox(b);
    box.empty = false;
    return box;
  }
  loop {
    let parentSubblock = parentIndex(b);
    if (parentSubblock == NOT_FOUND) { break; }
    let parent = parentSubblock / 8u;
    if (cellData[(params.TEMP + params.M) + parent] > EMPTY_EPS) { break; }
    b = parent;
  }
  return blockBox(b);
}

// ---------------------------------------------------------------- rendering

fn sampleGrid(pos: vec3f) -> Aux { return sampleGridMode(pos, params.renderPrecise != 0u); }

// trilinear: interpolated; otherwise the value of the cell containing pos
fn sampleGridMode(pos: vec3f, trilinear: bool) -> Aux {
  var aux: Aux;
  let ipos = clampPos(vec3i(floor(pos)));
  let r = getBlockIndexDeep(ipos, 0u);
  aux.scale = 1 << r.level;

  if (!trilinear) {
    aux.ipos = r.pos;
    let i = BV * r.index + localCellIndex(r.pos % BW);
    for (var k = 0u; k < 8u; k++) { aux.ci[k] = i; }
    aux.density = cellData[i];
    if (isWeather()) { weatherSample(&aux, pos); }
    return aux;
  }

  aux.ipos = r.pos;
  // On a coarser level where the stencil reaches into a coarser block (levelStencil); aux.scale keeps
  // the finest level, for the raymarch's step length
  let st = levelStencil(pos);
  aux.fraction = st.d;
  aux.ci = st.i;
  aux.density = interpDensity(aux);
  if (isWeather()) { weatherSample(&aux, pos); }
  return aux;
}

const CLOUD_DENSITY_RATE: f32 = 1.8;
// Smoke (ash, kg/m³): the mass extinction coefficient of wildfire smoke, about 3-5 m²/g (mostly
// organic, gray); fire glows ten times as strongly where the air is hot
const SMOKE_DENSITY_RATE: f32 = 3.5e3;
const FIRE_DENSITY_RATE: f32 = 3.5e4;
const PRECIPITATION_DENSITY_RATE: f32 = .1;

fn interpWeather(aux: Aux, field: u32) -> f32 {
  var c: array<f32, 8>;
  for (var i = 0u; i < 8u; i++) { c[i] = wGet(field, aux.ci[i]); }
  return trilerp(aux.fraction, c);
}

// Extinction densities for the weather scenes at pos (finest cells); aux.density is what blocks
// sunlight (fire does not). Smoke from sources (the density field) shades as in smoke scenes.
fn weatherSample(aux: ptr<function, Aux>, pos: vec3f) {
  let a = *aux;
  (*aux).smoke = max(a.density, 0.0);
  let cloud = CLOUD_DENSITY_RATE * (interpWeather(a, W_CLOUD) + interpWeather(a, W_ICE));
  let ashAmount = interpWeather(a, W_ASH);
  let smoke = SMOKE_DENSITY_RATE * ashAmount;
  // Flames are thinner than a cell: near the ground they glow at the burning ground's temperature,
  // fading into the air's over the surface layer
  let aboveGround = max(0.0, pos.y * params.dx - sBilinear(S_HEIGHT, pos.x, pos.z));
  let flameT = mix(interpWeather(a, W_T), sBilinear(S_T, pos.x, pos.z), exp(-aboveGround / SURFACE_DIFFUSION_HEIGHT));
  let fire = FIRE_DENSITY_RATE * ashAmount * smoothstep(323.15, 523.15, flameT);
  let rain = PRECIPITATION_DENSITY_RATE * interpWeather(a, W_RAIN);
  (*aux).weather = max(vec4f(cloud, smoke, fire, rain), vec4f(0.0));
  (*aux).density = max(cloud + smoke + rain, 0.0) + (*aux).smoke;
}
