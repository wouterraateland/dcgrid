// Port of sim_params.h, sim_utils.cu, sdf.cuh, colors.cuh and grid_math.cuh.

struct Params {
  gx: i32, gy: i32, gz: i32, dt: f32,
  dx: f32, rdx: f32, velocityEmission: f32, densityEmission: f32,
  emissionRadius: f32, additionalSolids: u32, renderSolids: u32, renderShadows: u32,
  renderPrecise: u32, renderChannel: u32, aaSamples: f32, ambient: f32,
  backgroundColor: vec4f, floorColor: vec4f, smokeColor: vec4f, sceneColor: vec4f,
  eye: vec4f, right: vec4f, up: vec4f, forward: vec4f, sunDir: vec4f,
  resolution: vec2u, fovScale: f32, shadowSamples: u32,
  maxNumBlocks: u32, levels: u32, sparseLevels: u32, scene: u32,
  levelOffsets: array<vec4u, 2>,
  maxNumBlocksLevel: array<vec4u, 2>,
  fullBlocksLevel: array<vec4u, 2>,
  hashTableSize: array<vec4u, 2>,
  hashTableOffset: array<vec4u, 2>,
  // Static refinement focus (xyz as a fraction of the domain, w: radius without refinement / gx)
  focus: vec4f,
  criterion: u32, pad1: u32, pad2: u32, pad3: u32,
  // Weather scenes: (wind x, wind z, vorticity confinement, emit heat), (emit relative humidity, ...)
  weather: vec4f,
  weather2: vec4f,
  sunColor: vec4f,
  ambientColor: vec4f,
}

const SCENE_SPHERE: u32 = 0u;
const SCENE_OPEN: u32 = 1u;
const SCENE_HILLS: u32 = 2u;
const SCENE_WILDFIRE: u32 = 3u;
const SCENE_MOUNTAIN: u32 = 4u;

// Weather scenes (ported from the weather code that DCGrid was stripped from) simulate temperature,
// vapor, clouds, ash and rain over a terrain height map. They need the DCGrid surface buffer.
fn isWeather() -> bool { return params.scene >= SCENE_WILDFIRE; }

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

fn sphereCenter() -> vec3f {
  return vec3f(f32(params.gx) * .5, f32(params.gy) * .45, f32(params.gz) * .5);
}

fn bump(u: vec2f, c: vec2f, width: f32) -> f32 {
  let d = u - c;
  return exp(-dot(d, d) / width);
}

// Terrain height in cells for the hills scene
fn hillHeight(x: f32, z: f32) -> f32 {
  let u = vec2f(x / f32(params.gx), z / f32(params.gz));
  // Gentle ripples that fade out towards the domain edges
  let edge = smoothstep(0.0, .1, min(min(u.x, 1.0 - u.x), min(u.y, 1.0 - u.y)));
  let h = .55 * bump(u, vec2f(.32, .5), .012) + .4 * bump(u, vec2f(.55, .28), .008) +
    .5 * bump(u, vec2f(.62, .72), .01) + .3 * bump(u, vec2f(.82, .45), .015) +
    edge * .03 * (1.0 + sin(u.x * 31.0) * sin(u.y * 23.0 + 1.0));
  return f32(params.gy) * max(h, 0.0);
}

fn sceneSDF(p: vec3f) -> f32 {
  switch (params.scene) {
    case SCENE_HILLS: {
      // Terrain only covers the domain footprint; outside it sits just below the floor
      let outside = max(max(-p.x, p.x - f32(params.gx)), max(-p.z, p.z - f32(params.gz)));
      if (outside > 0.0) { return max(outside, p.y + 1.0); }
      // Conservative distance bound for the height field
      return (p.y - hillHeight(p.x, p.z)) * .6;
    }
    case SCENE_OPEN: {
      return 1e9;
    }
    case SCENE_WILDFIRE, SCENE_MOUNTAIN: {
      // Height field inside the domain footprint, with vertical walls at its edges
      let outside = max(max(-p.x, p.x - f32(params.gx)), max(-p.z, p.z - f32(params.gz)));
      let edge = clamp(p.xz, vec2f(0.0), vec2f(f32(params.gx), f32(params.gz)) - .5);
      let above = (p.y - terrainHeightCells(edge.x, edge.y)) * .5;
      return select(above, max(outside, above), outside > 0.0);
    }
    default: {
      return length(p - sphereCenter()) - 2000.0 * params.rdx;
    }
  }
}

fn sceneNormal(p: vec3f) -> vec3f {
  if (params.scene == SCENE_SPHERE) { return normalize(p - sphereCenter()); }
  let e = .5;
  return normalize(vec3f(
    sceneSDF(p + vec3f(e, 0.0, 0.0)) - sceneSDF(p - vec3f(e, 0.0, 0.0)),
    sceneSDF(p + vec3f(0.0, e, 0.0)) - sceneSDF(p - vec3f(0.0, e, 0.0)),
    sceneSDF(p + vec3f(0.0, 0.0, e)) - sceneSDF(p - vec3f(0.0, 0.0, e))));
}

fn getCellFluidity(x: i32, y: i32, z: i32, scale: i32) -> f32 {
  if (isWeather()) { return 1.0 - terrainOverlap(x, y, z, scale); }
  if (params.additionalSolids == 0u) { return 1.0; }
  let d = sceneSDF((vec3f(f32(x), f32(y), f32(z)) + .5) * f32(scale));
  let sceneOverlap = clamp(.5 - d / (f32(scale) * 1.73205), 0.0, 1.0);
  return 1.0 - sceneOverlap;
}

fn isInlet(x: i32, y: i32, z: i32, scale: i32) -> bool {
  return y < 0 &&
    length(vec2f(f32(x * scale) - .5 * f32(params.gx), f32(z * scale) - .5 * f32(params.gz))) <
      params.emissionRadius * params.rdx;
}

fn isOutside(x: i32, y: i32, z: i32, scale: i32) -> bool {
  return x < 0 || y < 0 || z < 0 || x * scale >= params.gx || y * scale >= params.gy ||
    z * scale >= params.gz;
}

// Wind scene: smoke enters through a band low on the inflow face
fn isWindSmoke(y: i32, z: i32, scale: i32) -> bool {
  let fz = (f32(z * scale) + .5) / f32(params.gz);
  let fy = (f32(y * scale) + .5) / f32(params.gy);
  return fy < .35 && abs(fz - .5) < .3 && fract(fz * 5.0) < .5;
}

// v is the value of the nearest cell inside the domain
fn velocityBndCond(v: vec3f, x: i32, y: i32, z: i32, scale: i32) -> vec3f {
  if (isWeather()) {
    // Sides: wind. Top and bottom: free-slip
    if (x < 0 || z < 0 || x * scale >= params.gx || z * scale >= params.gz) {
      return vec3f(params.weather.x, v.y, params.weather.y);
    }
    if (y < 0 || y * scale >= params.gy) { return vec3f(v.x, 0.0, v.z); }
    return v;
  }
  if (params.scene == SCENE_HILLS) {
    // Wind inflow at -x, outflow at +x, no-slip ground, free-slip top and sides
    if (x < 0) { return vec3f(params.velocityEmission, 0.0, 0.0); }
    if (y < 0) { return vec3f(0.0); }
    if (x * scale >= params.gx) { return v; }
    if (y * scale >= params.gy) { return vec3f(v.x, 0.0, v.z); }
    if (z < 0 || z * scale >= params.gz) { return vec3f(v.x, v.y, 0.0); }
    return v;
  }
  // Bottom center: inlet
  if (isInlet(x, y, z, scale)) { return vec3f(0.0, params.velocityEmission, 0.0); }
  // Other boundaries: no-slip
  if (isOutside(x, y, z, scale)) { return vec3f(0.0); }
  return v;
}

fn densityBndCond(q: f32, x: i32, y: i32, z: i32, scale: i32) -> f32 {
  if (params.scene == SCENE_HILLS) {
    if (x < 0) { return select(0.0, params.densityEmission, isWindSmoke(y, z, scale)); }
    if (x * scale >= params.gx) { return q; }
    if (isOutside(x, y, z, scale)) { return 0.0; }
    return q;
  }
  if (isInlet(x, y, z, scale)) { return params.densityEmission; }
  if (isOutside(x, y, z, scale)) { return 0.0; }
  return q;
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
