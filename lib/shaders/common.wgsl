// Port of sim_params.h, sim_utils.cu, sdf.cuh, colors.cuh and grid_math.cuh.

// The hosts compute this struct's layout from the source below and pack it by field name
// (packParams in params.ts / params.cpp), so fields can be added or reordered here freely.
struct Params {
  gx: i32, gy: i32, gz: i32, dt: f32,
  dx: f32, rdx: f32, densityScale: f32, solids: u32,
  renderSolids: u32, renderShadows: u32, renderPrecise: u32, renderChannel: u32,
  aaSamples: f32, ambient: f32, shadowSamples: u32, sources: u32,
  backgroundColor: vec4f, floorColor: vec4f, smokeColor: vec4f,
  // Solid color: solidColor at the floor, blending to solidColorTop.rgb at solidColorTop.w × gy
  // (no blend when w = 0)
  solidColor: vec4f, solidColorTop: vec4f,
  eye: vec4f, right: vec4f, up: vec4f, forward: vec4f, sunDir: vec4f,
  resolution: vec2u, fovScale: f32,
  // Grid tables (DCGrid only)
  maxNumBlocks: u32, levels: u32, sparseLevels: u32,
  levelOffsets: array<vec4u, 2>,
  maxNumBlocksLevel: array<vec4u, 2>,
  fullBlocksLevel: array<vec4u, 2>,
  hashTableSize: array<vec4u, 2>,
  hashTableOffset: array<vec4u, 2>,
  // Domain faces (-x, +x, -y, +y, -z, +z): FACE_* types; inflow velocity (xyz) and density (w),
  // read from faceMaps instead for faces whose bit is set in faceMapped
  faceType: array<vec4u, 2>,
  faceValue: array<vec4f, 6>,
  faceMapped: u32,
  // Weather extension: 0 or 1
  weather: u32,
  criterion: u32,
  // Static refinement focus (xyz as a fraction of the domain, w: radius without refinement / gx)
  focus: vec4f,
  // Weather extension
  wind: vec2f, vortConfinement: f32, emitHeat: f32,
  emitRelativeHumidity: f32,
  sunColor: vec4f,
  ambientColor: vec4f,
}

// Scene input (@group(2)): solid signed distance in meters (negative inside), source rates per
// second (density; velocity xyz), inflow maps per face. Volumes span the domain at any resolution,
// with voxels on its corners (volumeCoords).
@group(2) @binding(0) var solidSdf: texture_3d<f32>;
@group(2) @binding(1) var sourceDensity: texture_3d<f32>;
@group(2) @binding(2) var sourceVelocity: texture_3d<f32>;
@group(2) @binding(3) var faceMaps: texture_2d_array<f32>;
@group(2) @binding(4) var sceneSampler: sampler;

// Boundary condition of a domain face. The hosts look these up by name (FACE_*).
// No-slip wall: zero velocity, no density
const FACE_NO_SLIP: u32 = 0u;
// Free-slip wall: zero normal velocity, no density
const FACE_FREE_SLIP: u32 = 1u;
// Prescribed velocity and density (faceValue, or faceMaps per cell)
const FACE_INFLOW: u32 = 2u;
// Zero gradient: values continue past the face
const FACE_OUTFLOW: u32 = 3u;

// Weather scenes (ported from the weather code that DCGrid was stripped from) simulate temperature,
// vapor, clouds, ash and rain over a terrain height map. They need the DCGrid surface buffer.
// The weather extension brings its own terrain (from the DCGrid surface buffer) and boundaries.
fn isWeather() -> bool { return params.weather != 0u; }

const CRITERION_STATIC: u32 = 0u;
const CRITERION_VORTICITY: u32 = 1u;
const CRITERION_SMOKE: u32 = 2u;

struct Args { a: u32, b: u32, c: u32, d: u32 }

@group(0) @binding(0) var<uniform> params: Params;
@group(1) @binding(0) var<uniform> args: Args;

const CH_FLUID: u32 = 0u;
const CH_DENSITY: u32 = 1u;
const CH_VELOCITY: u32 = 2u;
const CH_FLUIDITY: u32 = 3u;
const CH_RESOLUTION: u32 = 4u;

const FLT_MAX: f32 = 3.402823e38;

fn iDivUp(a: i32, b: i32) -> i32 { return (a + b - 1) / b; }

fn wgLinear(wid: vec3u, nwg: vec3u) -> u32 { return wid.x + wid.y * nwg.x; }

fn clampPos(p: vec3i) -> vec3i {
  return clamp(p, vec3i(0), vec3i(params.gx - 1, params.gy - 1, params.gz - 1));
}

fn domainSize() -> vec3f { return vec3f(f32(params.gx), f32(params.gy), f32(params.gz)); }

// Texture coordinates of a point (finest cells) in a scene volume. Volumes have voxels on the
// domain's corners: voxel 0 at 0, voxel n - 1 at the far side.
fn volumeCoords(p: vec3f, n: vec3u) -> vec3f {
  let size = vec3f(n);
  return p / domainSize() * (size - 1.0) / size + .5 / size;
}

// Distance to solids in finest cells (a lower bound outside the domain)
fn solidDistance(p: vec3f) -> f32 {
  let q = clamp(p, vec3f(0.0), domainSize());
  let outside = length(p - q);
  let uvw = volumeCoords(q, textureDimensions(solidSdf));
  let d = textureSampleLevel(solidSdf, sceneSampler, uvw, 0.0).r * params.rdx;
  // Outside, the distance to the nearest domain point bounds the distance to any solid
  return select(d, max(outside, d - outside), outside > 0.0);
}

fn sceneSDF(p: vec3f) -> f32 {
  if (isWeather()) {
    // Height field inside the domain footprint, with vertical walls at its edges
    let outside = max(max(-p.x, p.x - f32(params.gx)), max(-p.z, p.z - f32(params.gz)));
    let edge = clamp(p.xz, vec2f(0.0), vec2f(f32(params.gx), f32(params.gz)) - .5);
    let above = (p.y - terrainHeightCells(edge.x, edge.y)) * .5;
    return select(above, max(outside, above), outside > 0.0);
  }
  if (params.solids == 0u) { return 1e9; }
  return solidDistance(p);
}

fn sceneNormal(p: vec3f) -> vec3f {
  let e = .5;
  if (!isWeather()) {
    // Differences inside the domain only (one-sided at its faces): the solid volume ends there
    let g = domainSize();
    let lo = clamp(p - e, vec3f(0.0), g);
    let hi = clamp(p + e, vec3f(0.0), g);
    let q = clamp(p, vec3f(0.0), g);
    return normalize(vec3f(
      (solidDistance(vec3f(hi.x, q.y, q.z)) - solidDistance(vec3f(lo.x, q.y, q.z))) / max(hi.x - lo.x, 1e-3),
      (solidDistance(vec3f(q.x, hi.y, q.z)) - solidDistance(vec3f(q.x, lo.y, q.z))) / max(hi.y - lo.y, 1e-3),
      (solidDistance(vec3f(q.x, q.y, hi.z)) - solidDistance(vec3f(q.x, q.y, lo.z))) / max(hi.z - lo.z, 1e-3)));
  }
  return normalize(vec3f(
    sceneSDF(p + vec3f(e, 0.0, 0.0)) - sceneSDF(p - vec3f(e, 0.0, 0.0)),
    sceneSDF(p + vec3f(0.0, e, 0.0)) - sceneSDF(p - vec3f(0.0, e, 0.0)),
    sceneSDF(p + vec3f(0.0, 0.0, e)) - sceneSDF(p - vec3f(0.0, 0.0, e))));
}

fn hasSolids() -> bool { return params.solids != 0u || isWeather(); }

fn getCellFluidity(x: i32, y: i32, z: i32, scale: i32) -> f32 {
  if (isWeather()) { return 1.0 - terrainOverlap(x, y, z, scale); }
  if (params.solids == 0u) { return 1.0; }
  let d = solidDistance((vec3f(f32(x), f32(y), f32(z)) + .5) * f32(scale));
  let overlap = clamp(.5 - d / (f32(scale) * 1.73205), 0.0, 1.0);
  return 1.0 - overlap;
}

// Source rates at the center of a cell
fn sourceDensityAt(x: i32, y: i32, z: i32, scale: i32) -> f32 {
  let p = (vec3f(f32(x), f32(y), f32(z)) + .5) * f32(scale);
  return textureSampleLevel(sourceDensity, sceneSampler, volumeCoords(p, textureDimensions(sourceDensity)), 0.0).r;
}

fn sourceVelocityAt(x: i32, y: i32, z: i32, scale: i32) -> vec3f {
  let p = (vec3f(f32(x), f32(y), f32(z)) + .5) * f32(scale);
  return textureSampleLevel(sourceVelocity, sceneSampler, volumeCoords(p, textureDimensions(sourceVelocity)), 0.0).xyz;
}

fn isOutside(x: i32, y: i32, z: i32, scale: i32) -> bool {
  return x < 0 || y < 0 || z < 0 || x * scale >= params.gx || y * scale >= params.gy ||
    z * scale >= params.gz;
}

fn faceType(f: u32) -> u32 { return params.faceType[f / 4u][f % 4u]; }

// The face whose condition applies to a cell outside the domain (6: inside). Where faces meet,
// inflow wins over no-slip, no-slip over outflow, outflow over free-slip, then the lower index.
fn boundaryFace(x: i32, y: i32, z: i32, scale: i32) -> u32 {
  let outside = array<bool, 6>((x < 0), (x * scale >= params.gx), (y < 0), (y * scale >= params.gy), (z < 0),
    (z * scale >= params.gz));
  // Rank of FACE_NO_SLIP, FACE_FREE_SLIP, FACE_INFLOW, FACE_OUTFLOW
  let rank = array<u32, 4>(1u, 3u, 0u, 2u);
  var best = 6u;
  var bestRank = 4u;
  for (var f = 0u; f < 6u; f++) {
    if (outside[f]) {
      let r = rank[min(faceType(f), 3u)];
      if (r < bestRank) {
        best = f;
        bestRank = r;
      }
    }
  }
  return best;
}

// Inflow velocity and density of face f next to a cell
fn faceValue(f: u32, x: i32, y: i32, z: i32, scale: i32) -> vec4f {
  if (((params.faceMapped >> f) & 1u) == 0u) { return params.faceValue[f]; }
  // Map texels are finest cells along the face's two other axes (x-faces: y, z; y: x, z; z: x, y)
  let p = vec3i(x, y, z) * scale;
  let g = vec3i(params.gx, params.gy, params.gz);
  let axis = f / 2u;
  var uv = p.yz;
  var size = g.yz;
  if (axis == 1u) {
    uv = p.xz;
    size = g.xz;
  } else if (axis == 2u) {
    uv = p.xy;
    size = g.xy;
  }
  return textureLoad(faceMaps, clamp(uv, vec2i(0), size - 1), f, 0);
}

// v is the value of the nearest cell inside the domain
fn velocityBndCond(v: vec3f, x: i32, y: i32, z: i32, scale: i32) -> vec3f {
  if (isWeather()) {
    // Sides: wind. Top and bottom: free-slip
    if (x < 0 || z < 0 || x * scale >= params.gx || z * scale >= params.gz) {
      return vec3f(params.wind.x, v.y, params.wind.y);
    }
    if (y < 0 || y * scale >= params.gy) { return vec3f(v.x, 0.0, v.z); }
    return v;
  }
  let f = boundaryFace(x, y, z, scale);
  if (f == 6u) { return v; }
  switch (faceType(f)) {
    case FACE_INFLOW: { return faceValue(f, x, y, z, scale).xyz; }
    case FACE_OUTFLOW: { return v; }
    case FACE_FREE_SLIP: {
      var r = v;
      r[f / 2u] = 0.0;
      return r;
    }
    default: { return vec3f(0.0); }
  }
}

fn densityBndCond(q: f32, x: i32, y: i32, z: i32, scale: i32) -> f32 {
  let f = boundaryFace(x, y, z, scale);
  if (f == 6u) { return q; }
  switch (faceType(f)) {
    case FACE_INFLOW: { return faceValue(f, x, y, z, scale).w; }
    case FACE_OUTFLOW: { return q; }
    default: { return 0.0; }
  }
}

// Sampling state shared by the raymarcher (MarchAux in raymarching.cuh).
// ci[1] is +z, ci[2] is +y, ci[4] is +x.
struct Aux {
  ipos: vec3i,
  fraction: vec3f,
  ci: array<u32, 8>,
  scale: i32,
  density: f32,
  // Weather scenes: (cloud + ice, ash, fire, rain) densities
  weather: vec4f,
}

// Empty-space skipping: each grid module provides emptySpace(pos), the box (in finest cells)
// around pos that the raymarch may step over (empty) or that holds visible matter (not empty).
// A box is empty when no sample inside it can shade: the bound written by the grid's extinction
// kernels covers every cell that trilinear or nearest sampling inside the box reads.
struct EmptyBox { empty: bool, lo: vec3f, hi: vec3f }

// Upper bound on what shading sees from one cell; at or below EMPTY_EPS a sample shades nothing
// (smoke: aux.density > 1e-6; weather: shadeWeather's sum of the four densities > 1e-6).
const EMPTY_EPS: f32 = 1e-6;

fn trilerp(f: vec3f, c: array<f32, 8>) -> f32 {
  let c00 = mix(c[0], c[4], f.x);
  let c01 = mix(c[1], c[5], f.x);
  let c10 = mix(c[2], c[6], f.x);
  let c11 = mix(c[3], c[7], f.x);
  return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

fn interpDensity(aux: Aux) -> f32 {
  var c: array<f32, 8>;
  for (var i = 0u; i < 8u; i++) { c[i] = densityAt(aux.ci[i]); }
  return trilerp(aux.fraction, c);
}

fn interpFluidity(aux: Aux) -> f32 {
  var c: array<f32, 8>;
  for (var i = 0u; i < 8u; i++) { c[i] = fluidityAt(aux.ci[i]); }
  return trilerp(aux.fraction, c);
}

fn interpVelocity(aux: Aux) -> vec3f {
  var cx: array<f32, 8>;
  var cy: array<f32, 8>;
  var cz: array<f32, 8>;
  for (var i = 0u; i < 8u; i++) {
    let v = velocityAt(aux.ci[i]);
    cx[i] = v.x;
    cy[i] = v.y;
    cz[i] = v.z;
  }
  return vec3f(trilerp(aux.fraction, cx), trilerp(aux.fraction, cy), trilerp(aux.fraction, cz));
}
