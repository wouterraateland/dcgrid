// Port of dcgrid.h / dcgrid_utils.cuh. Constant M (max blocks) is injected.
// All indices are u32 (size_t in CUDA); NOT_FOUND replaces SIZE_MAX.

const BW: i32 = 4;
const BV: u32 = 64u;
const AW: i32 = 6;
const AA: i32 = 36;
const AV: u32 = 216u;
const NOT_FOUND: u32 = 0xffffffffu;
const HASH_EMPTY: u32 = 0xffffffffu;
const INACTIVE: i32 = 255;

const BLOCK_MOVED: u32 = 1u;
const BLOCK_REFINED: u32 = 2u;

const NC: u32 = M * BV;
// cellData: density [0, NC), velocity [NC, 4NC), fluidity [4NC, 5NC), temp [5NC, 8NC)
// temp aliases: t_velocity [0, 3NC), t_density / divergence [0, NC), pressure [NC, 2NC), t_pressure [2NC, 3NC)
const VEL: u32 = NC;
const FLUID: u32 = 4u * NC;
const TEMP: u32 = 5u * NC;
const DIV: u32 = 5u * NC;
const PRES: u32 = 6u * NC;
const TPRES: u32 = 7u * NC;
// links: parent [0, M), child [M, 9M), flags [9M, 10M)
const CHILD: u32 = M;
const FLAGS: u32 = 9u * M;
// hash: keys [0, HT), values [HT, 2HT)
const HT: u32 = 4u * M;
// meta: blockLoads [0, 8), freeBlockIndices [8, 8 + M)
const FREE: u32 = 8u;
// scores: subblock [0, 8M), block [8M, 9M)
const BLOCK_SCORES: u32 = 8u * M;
// work: blocks to move [0, M), destination / refine subblocks [M, 9M), touched blocks [9M, 10M)
const DEST: u32 = M;
const TOUCHED: u32 = 9u * M;

@group(0) @binding(1) var<storage, read_write> cellData: array<f32>;
@group(0) @binding(2) var<storage, read_write> apron: array<u32>;
@group(0) @binding(3) var<storage, read_write> blockPos: array<vec4i>;
@group(0) @binding(7) var<storage, read_write> scores: array<f32>;
@group(0) @binding(8) var<storage, read_write> work: array<u32>;

// Tables are indexed in place: passing a uniform array to a function does not translate to Metal
// in the Vulkan port (SPIRV-Cross)
fn levelOffset(l: u32) -> u32 { return params.levelOffsets[l / 4u][l % 4u]; }
fn maxBlocksLevel(l: u32) -> u32 { return params.maxNumBlocksLevel[l / 4u][l % 4u]; }
fn fullBlocksLevel(l: u32) -> u32 { return params.fullBlocksLevel[l / 4u][l % 4u]; }
fn hashSize(l: u32) -> u32 { return params.hashTableSize[l / 4u][l % 4u]; }
fn hashOffset(l: u32) -> u32 { return params.hashTableOffset[l / 4u][l % 4u]; }

fn densityAt(i: u32) -> f32 { return cellData[i]; }
fn fluidityAt(i: u32) -> f32 { return cellData[FLUID + i]; }
fn velocityAt(i: u32) -> vec3f {
  let b = VEL + 3u * i;
  return vec3f(cellData[b], cellData[b + 1u], cellData[b + 2u]);
}
fn setVelocity(i: u32, v: vec3f) {
  let b = VEL + 3u * i;
  cellData[b] = v.x;
  cellData[b + 1u] = v.y;
  cellData[b + 2u] = v.z;
}

fn bitSpread3(dataIn: u32) -> u32 {
  var data = dataIn;
  var res = 0u;
  for (var mask = 1u; mask != 0u; mask <<= 3u) {
    res |= data & mask;
    data <<= 2u;
  }
  return res;
}

fn gridHash(p: vec3i) -> u32 {
  return (bitSpread3(u32(p.x / BW)) << 2u) | (bitSpread3(u32(p.y / BW)) << 1u) | bitSpread3(u32(p.z / BW));
}

// Block index for levels that are fully allocated in order
fn orderedBlockIndex(p: vec3i, level: u32) -> u32 {
  let extent = BW << level;
  let rx = iDivUp(params.gx, extent);
  let ry = iDivUp(params.gy, extent);
  let rz = iDivUp(params.gz, extent);
  let px = p.x / BW;
  let py = p.y / BW;
  let pz = p.z / BW;
  if (px >= rx || py >= ry || pz >= rz) { return NOT_FOUND; }
  return levelOffset(level) + u32((px * ry + py) * rz + pz);
}

// Position of a cell inside a block (IDX2POS)
fn cellOffset(cellIndex: u32) -> vec3i {
  return vec3i(
    i32((((cellIndex >> 5u) & 1u) << 1u) | ((cellIndex >> 2u) & 1u)),
    i32((((cellIndex >> 4u) & 1u) << 1u) | ((cellIndex >> 1u) & 1u)),
    i32((((cellIndex >> 3u) & 1u) << 1u) | (cellIndex & 1u)));
}

fn spread(v: i32, offset: u32) -> u32 {
  let d = u32(v);
  return ((d & 1u) | ((d << 2u) & 8u)) << offset;
}

fn localCellIndex(p: vec3i) -> u32 { return spread(p.x, 2u) + spread(p.y, 1u) + spread(p.z, 0u); }

// ---------------------------------------------------------------- weather scenes
// Constant MIP2 (cells in a gx × gz mip pyramid) is injected.

// Weather cell fields, after the 8 regular floats per cell
const W0: u32 = 8u * NC;
const W_T: u32 = 0u; // potential temperature [K]
const W_VAPOR: u32 = 1u;
const W_CLOUD: u32 = 2u;
const W_ICE: u32 = 3u;
const W_ASH: u32 = 4u;
const W_RAIN: u32 = 5u;
const W_FIELDS: u32 = 6u;

fn wGet(f: u32, i: u32) -> f32 { return cellData[W0 + f * NC + i]; }
fn wSet(f: u32, i: u32, v: f32) { cellData[W0 + f * NC + i] = v; }

// Surface (2D) fields, each a gx × gz mip pyramid
const S_HEIGHT: u32 = 0u; // terrain height [m] (mipmapped)
const S_GRADX: u32 = 1u; // height gradient [m / cell]
const S_GRADZ: u32 = 2u;
const S_GHEAT: u32 = 3u; // ground heat (mipmapped)
const S_GHUM: u32 = 4u; // ground humidity
const S_T: u32 = 5u; // surface temperature [K] (mipmapped)
const S_HUM: u32 = 6u; // surface humidity (mipmapped)
const S_ASH: u32 = 7u; // ash produced this step (mipmapped)
const S_FUEL: u32 = 8u;
const S_WATER: u32 = 9u;
const S_SUBWATER: u32 = 10u;
const S_TT: u32 = 11u; // temporaries
const S_TW: u32 = 12u;
const S_TSW: u32 = 13u;
const SL_T: u32 = 14u; // fluid quantities near the ground (slice)
const SL_VAPOR: u32 = 15u;
const SL_CLOUD: u32 = 16u;
const SL_ICE: u32 = 17u;
const SL_RAIN: u32 = 18u;
const S_FIELDS: u32 = 19u;

@group(0) @binding(9) var<storage, read_write> surface: array<f32>;

fn mip2Idx(x: i32, z: i32, scale: i32) -> u32 {
  let n = u32(params.gx) * u32(params.gz);
  var offset = 0u;
  for (var s = 1u; s < u32(scale); s *= 2u) { offset += n / (s * s); }
  let w = params.gx / scale;
  let xc = clamp(x, 0, w - 1);
  let zc = clamp(z, 0, params.gz / scale - 1);
  return offset + u32(zc * w + xc);
}

fn sGet(f: u32, i: u32) -> f32 { return surface[f * MIP2 + i]; }
fn sSet(f: u32, i: u32, v: f32) { surface[f * MIP2 + i] = v; }

fn idx2(x: i32, z: i32) -> u32 { return u32(z * params.gx + x); }

// Bilinear lookup of a finest-level surface field at cell coordinates (getMapHeight)
fn sBilinear(f: u32, x: f32, z: f32) -> f32 {
  let xl = clamp(i32(x), 0, params.gx - 1);
  let xr = min(xl + 1, params.gx - 1);
  let zt = clamp(i32(z), 0, params.gz - 1);
  let zb = min(zt + 1, params.gz - 1);
  let dx = clamp(x - f32(xl), 0.0, 1.0);
  let dz = clamp(z - f32(zt), 0.0, 1.0);
  let c0 = mix(sGet(f, idx2(xl, zt)), sGet(f, idx2(xr, zt)), dx);
  let c1 = mix(sGet(f, idx2(xl, zb)), sGet(f, idx2(xr, zb)), dx);
  return mix(c0, c1, dz);
}

fn terrainHeightCells(x: f32, z: f32) -> f32 { return sBilinear(S_HEIGHT, x, z) * params.rdx; }

fn terrainOverlap(x: i32, y: i32, z: i32, scale: i32) -> f32 {
  let h = sGet(S_HEIGHT, mip2Idx(x, z, scale)) * params.rdx / f32(scale);
  return clamp(h - f32(y), 0.0, 1.0);
}

fn terrainNormal(p: vec3f) -> vec3f {
  let g = vec2f(sBilinear(S_GRADX, p.x, p.z), sBilinear(S_GRADZ, p.x, p.z)) * params.rdx;
  return normalize(vec3f(-g.x, 1.0, -g.y));
}

// SurfaceCell::getColor
const FUEL_IGNITION_T: f32 = 423.15;
fn terrainColor(p: vec3f) -> vec3f {
  let t = sBilinear(S_T, p.x, p.z);
  let humidity = clamp(sBilinear(S_HUM, p.x, p.z), 0.0, 1.0);
  let fuel = sBilinear(S_FUEL, p.x, p.z);
  let fireIntensity = max(0.0, (t - FUEL_IGNITION_T) / 150.0);
  let wetGrass = vec3f(80.0, 209.0, 116.0) / 255.0;
  let dryGrass = vec3f(247.0, 227.0, 119.0) / 255.0;
  let dirt = vec3f(.22, .17, .15);
  let grass = mix(dryGrass, wetGrass, humidity);
  var color = mix(dirt, grass, clamp(fuel, 0.0, 1.0));
  color += fireIntensity * vec3f(1.0, .56, .15);
  return clamp(color, vec3f(0.0), vec3f(1.0));
}
