// Port of sim_params.h, sim_utils.cu, sdf.cuh, colors.cuh and grid_math.cuh.

// The hosts compute this struct's layout from the source below and pack it by field name
// (packParams in params.ts / params.cpp), so fields can be added or reordered here freely.
struct Params {
  gx: i32, gy: i32, gz: i32, dt: f32,
  dx: f32, rdx: f32, densityScale: f32,
  // Factor on the density per step (dissipation): exp(-rate × dt)
  densityDecay: f32,
  renderSolids: u32, renderShadows: u32, renderPrecise: u32, renderChannel: u32,
  aaSamples: f32, ambient: f32, shadowSamples: u32,
  // Raymarch step length in cells of the level sampled last; raymarch the light volume's density
  raymarchStep: f32, sampleLightVolume: u32,
  backgroundColor: vec4f, floorColor: vec4f, smokeColor: vec4f,
  // Solid color: solidColor at the floor, blending to solidColorTop.rgb at solidColorTop.w × gy
  // (no blend when w = 0)
  solidColor: vec4f, solidColorTop: vec4f,
  eye: vec4f, right: vec4f, up: vec4f, forward: vec4f, sunDir: vec4f,
  resolution: vec2u, fovScale: f32,
  // Matrix camera (cameraMatrix != 0): clip to domain meters, columns; rays start zNear cells out
  inverseViewProjection: array<vec4f, 4>,
  cameraMatrix: u32,
  zNear: f32,
  // Compositing: the host's depth bounds the rays; the depth of the first hit is written (clip depth
  // through viewProjection for a matrix camera); output premultiplied by alpha
  hostDepth: u32,
  depthOutput: u32,
  premultiplied: u32,
  viewProjection: array<vec4f, 4>,
  // Debug slice: the axis it cuts (0 x, 1 y, 2 z), its position along it (cells) and the value range
  // its colors span (density, speed)
  sliceAxis: u32,
  slicePosition: f32,
  sliceRange: vec2f,
  // Several simulations in one image (render_slabs): depth slabs, and per domain (this one too) three
  // rows mapping this domain's cells to the domain's unit cube; the other domains' density volumes
  // shade the sun (light_foreign), rows mapping this domain's cells to their texture coordinates
  slabCount: u32,
  boxCount: u32,
  boxXform: array<vec4f, 12>,
  foreignCount: u32,
  foreignXform: array<vec4f, 9>,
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
  // Extra scalar fields: how many, the factor on each per step (dissipation), their inflow values per
  // face, and per field a render color (rgb) with its opacity per unit (w); renderScalars has a bit per
  // field with an opacity
  scalarCount: u32,
  renderScalars: u32,
  scalarDecay: vec4f,
  // Buoyancy: upward acceleration (m/s²) per unit of each extra scalar field and of the density
  scalarBuoyancy: vec4f,
  densityBuoyancy: f32,
  faceScalars: array<vec4f, 6>,
  scalarColors: array<vec4f, 4>,
  // Weather extension: 0 or 1
  weather: u32,
  criterion: u32,
  // Static refinement focus (xyz as a fraction of the domain, w: radius without refinement / gx), or
  // focusCount points like it; weights per criterion (all zero: criterion alone); a bit per source
  // that adds to the score
  focus: vec4f,
  focusCount: u32,
  focusPoints: array<vec4f, 8>,
  criterionWeights: vec4f,
  scoreSourceMask: u32,
  // Weather extension
  wind: vec2f, vortConfinement: f32, emitHeat: f32,
  emitRelativeHumidity: f32,
  sunColor: vec4f,
  // Phase function: Henyey-Greenstein anisotropies (x, y), blend (z) and strength (w); base; applied
  // to smoke (smokePhase) or only to weather
  phase: vec4f,
  phaseBase: f32,
  smokePhase: u32,
  // Floor on/off, plain (0) or checkerboard (1); smoke color stops (rgb at density w)
  renderFloor: u32,
  floorPattern: u32,
  smokeRampCount: u32,
  smokeRamp: array<vec4f, 4>,
  // Weather colors
  fireColor: vec4f, ashColor: vec4f, rainColor: vec4f, cloudColor: vec4f,
  // Lights besides the sun (domain cells): type (LIGHT_*), color × intensity, position (xyz) with
  // range (w), direction, spot (cos inner, cos outer), shadows (z: 1) and light-volume channel (w: 2
  // or 3, 0 for none)
  lightCount: u32,
  lightType: vec4u,
  lightColor: array<vec4f, 4>,
  lightPosition: array<vec4f, 4>,
  lightDirection: array<vec4f, 4>,
  lightSpot: array<vec4f, 4>,
  // Emissive smoke: field (0 none, 1 density, 2 + k scalar k), opacity per unit, color stops
  emissionField: u32,
  emissionOpacity: f32,
  emissionRampCount: u32,
  emissionRamp: array<vec4f, 4>,
  ambientColor: vec4f,
  // Scene volumes: a bit per slot that is set (sources: and per velocity source). Per slot, three
  // rows map a point in finest cells to the volume box's [0, 1]³ (local = (dot(row.xyz, p) + row.w));
  // solids also keep the box extent in cells (xyz)
  solidMask: u32, sourceMask: u32, sourceVelocityMask: u32,
  solidXform: array<vec4f, 24>,
  solidExtent: array<vec4f, 8>,
  // Moving solids: a bit per solid; per solid velocity (m/s), angular velocity (rad/s) and the
  // center it turns about (finest cells)
  movingSolidMask: u32,
  solidMotion: array<vec4f, 24>,
  sourceXform: array<vec4f, 12>,
  // Per source: the field a scalar source adds to (0: density, 1 + i: extra scalar i)
  sourceField: vec4u,
  // Values the user's hooks read (userParam)
  user: array<vec4f, 4>,
  // Grid sizes, in params rather than constants so that the shader text, and with it the compiled
  // shaders a driver caches, does not depend on the size or block budget. Upper-case fields are set
  // by the grid that uses them and are zero otherwise. DCGrid: max blocks, M × BV cells, cells of
  // the weather surface's mip pyramid, and the offset of every region of dcgrid_layout.json (words)
  M: u32, NC: u32, MIP2: u32,
  DENSITY: u32, VEL: u32, FLUID: u32, TEMP: u32, DIV: u32, PRES: u32, TPRES: u32, W0: u32, SCALARS: u32,
  APRON: u32, BLOCK_POS: u32,
  PARENT: u32, CHILD: u32, FLAGS: u32, LOADS: u32, FREE: u32,
  HASH_KEYS: u32, HASH_VALUES: u32,
  SUBBLOCK_SCORES: u32, BLOCK_SCORES: u32,
  MOVE: u32, DEST: u32, TOUCHED: u32,
  // Uniform grid: cells, and cells including the mipmaps
  N: u32, MIP: u32,
}

// Scene input (@group(2)): solid signed distances in meters (negative inside), source rates per
// second (density in r, or velocity in xyz), inflow maps per face. Each volume fills a box placed in
// the domain (Params.solidXform, sourceXform), with voxels on the box's corners (volumeCoords).
// WGSL cannot index bindings, so the slots are spelled out (sampleSolid, sampleSource).
const MAX_SOLIDS: u32 = 8u;
const MAX_SOURCES: u32 = 4u;
@group(2) @binding(0) var solid0: texture_3d<f32>;
@group(2) @binding(1) var solid1: texture_3d<f32>;
@group(2) @binding(2) var solid2: texture_3d<f32>;
@group(2) @binding(3) var solid3: texture_3d<f32>;
@group(2) @binding(4) var solid4: texture_3d<f32>;
@group(2) @binding(5) var solid5: texture_3d<f32>;
@group(2) @binding(6) var solid6: texture_3d<f32>;
@group(2) @binding(7) var solid7: texture_3d<f32>;
@group(2) @binding(8) var source0: texture_3d<f32>;
@group(2) @binding(9) var source1: texture_3d<f32>;
@group(2) @binding(10) var source2: texture_3d<f32>;
@group(2) @binding(11) var source3: texture_3d<f32>;
@group(2) @binding(12) var faceMaps: texture_2d_array<f32>;
@group(2) @binding(13) var sceneSampler: sampler;

fn solidDims(i: u32) -> vec3u {
  switch (i) {
    case 0u: { return textureDimensions(solid0); }
    case 1u: { return textureDimensions(solid1); }
    case 2u: { return textureDimensions(solid2); }
    case 3u: { return textureDimensions(solid3); }
    case 4u: { return textureDimensions(solid4); }
    case 5u: { return textureDimensions(solid5); }
    case 6u: { return textureDimensions(solid6); }
    default: { return textureDimensions(solid7); }
  }
}

fn sampleSolid(i: u32, uvw: vec3f) -> f32 {
  switch (i) {
    case 0u: { return textureSampleLevel(solid0, sceneSampler, uvw, 0.0).r; }
    case 1u: { return textureSampleLevel(solid1, sceneSampler, uvw, 0.0).r; }
    case 2u: { return textureSampleLevel(solid2, sceneSampler, uvw, 0.0).r; }
    case 3u: { return textureSampleLevel(solid3, sceneSampler, uvw, 0.0).r; }
    case 4u: { return textureSampleLevel(solid4, sceneSampler, uvw, 0.0).r; }
    case 5u: { return textureSampleLevel(solid5, sceneSampler, uvw, 0.0).r; }
    case 6u: { return textureSampleLevel(solid6, sceneSampler, uvw, 0.0).r; }
    default: { return textureSampleLevel(solid7, sceneSampler, uvw, 0.0).r; }
  }
}

fn sourceDims(i: u32) -> vec3u {
  switch (i) {
    case 0u: { return textureDimensions(source0); }
    case 1u: { return textureDimensions(source1); }
    case 2u: { return textureDimensions(source2); }
    default: { return textureDimensions(source3); }
  }
}

fn sampleSource(i: u32, uvw: vec3f) -> vec4f {
  switch (i) {
    case 0u: { return textureSampleLevel(source0, sceneSampler, uvw, 0.0); }
    case 1u: { return textureSampleLevel(source1, sceneSampler, uvw, 0.0); }
    case 2u: { return textureSampleLevel(source2, sceneSampler, uvw, 0.0); }
    default: { return textureSampleLevel(source3, sceneSampler, uvw, 0.0); }
  }
}

// Boundary condition of a domain face. The hosts look these up by name (FACE_*).
// No-slip wall: zero velocity, no density
const FACE_NO_SLIP: u32 = 0u;
// Free-slip wall: zero normal velocity, no density
const FACE_FREE_SLIP: u32 = 1u;
// Prescribed velocity and density (faceValue, or faceMaps per cell)
const FACE_INFLOW: u32 = 2u;
// Zero gradient: values continue past the face
const FACE_OUTFLOW: u32 = 3u;
// Weather extension: the horizontal wind (Params.wind) blows through; vertical velocity and density
// continue past the face
const FACE_WIND: u32 = 4u;

// Weather scenes (ported from the weather code that DCGrid was stripped from) simulate temperature,
// vapor, clouds, ash and rain over a terrain height map. They need the DCGrid surface buffer.
// The terrain joins the solids; faces, solids and sources apply as in other scenes.
fn isWeather() -> bool { return params.weather != 0u; }

const CRITERION_STATIC: u32 = 0u;
const CRITERION_VORTICITY: u32 = 1u;
const CRITERION_SMOKE: u32 = 2u;
// The user's userScore hook (DCGridDesc.userCode)
const CRITERION_USER: u32 = 3u;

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

// Texture coordinates of a point in a scene volume's box ([0, 1]³). Volumes have voxels on the
// box's corners: voxel 0 at 0, voxel n - 1 at the far side.
fn volumeCoords(local: vec3f, n: vec3u) -> vec3f {
  let size = vec3f(n);
  return local * (size - 1.0) / size + .5 / size;
}

fn xform(rows: ptr<function, array<vec4f, 3>>, p: vec3f) -> vec3f {
  return vec3f(dot((*rows)[0].xyz, p) + (*rows)[0].w, dot((*rows)[1].xyz, p) + (*rows)[1].w,
    dot((*rows)[2].xyz, p) + (*rows)[2].w);
}

fn solidLocal(i: u32, p: vec3f) -> vec3f {
  var rows = array<vec4f, 3>(params.solidXform[3u * i], params.solidXform[3u * i + 1u], params.solidXform[3u * i + 2u]);
  return xform(&rows, p);
}

// Distance from p to the box of solid i, in finest cells (0 inside)
fn solidBoxDistance(i: u32, local: vec3f) -> f32 {
  return length((local - clamp(local, vec3f(0.0), vec3f(1.0))) * params.solidExtent[i].xyz);
}

// Distance to solid i in finest cells (a lower bound outside its box)
fn solidDistanceOf(i: u32, local: vec3f, outside: f32) -> f32 {
  let q = clamp(local, vec3f(0.0), vec3f(1.0));
  let d = sampleSolid(i, volumeCoords(q, solidDims(i))) * params.rdx;
  // Outside, the distance to the nearest box point bounds the distance to the solid
  return select(d, max(outside, d - outside), outside > 0.0);
}

struct NearestSolid { d: f32, i: u32 }

// The nearest solid to p and the distance to it in finest cells (FLT_MAX and MAX_SOLIDS without
// solids). Not capped: the soft-shadow march grows its steps with the distance and must not see a
// far-away cap as a solid.
fn nearestSolid(p: vec3f) -> NearestSolid {
  var r = NearestSolid(FLT_MAX, MAX_SOLIDS);
  for (var i = 0u; i < MAX_SOLIDS; i++) {
    if (((params.solidMask >> i) & 1u) == 0u) { continue; }
    let local = solidLocal(i, p);
    let outside = solidBoxDistance(i, local);
    // The box distance bounds the solid's: skip the texture when it cannot be nearer
    if (outside >= r.d) { continue; }
    let d = solidDistanceOf(i, local, outside);
    if (d < r.d) { r = NearestSolid(d, i); }
  }
  return r;
}

// Distance to the union of the solids in finest cells
fn solidDistance(p: vec3f) -> f32 { return nearestSolid(p).d; }

// Velocity in m/s of the solid nearest to p (finest cells): its rigid motion, zero if it is still
fn solidVelocity(p: vec3f) -> vec3f {
  if (params.movingSolidMask == 0u) { return vec3f(0.0); }
  let i = nearestSolid(p).i;
  if (i >= MAX_SOLIDS || ((params.movingSolidMask >> i) & 1u) == 0u) { return vec3f(0.0); }
  let m = 3u * i;
  let arm = (p - params.solidMotion[m + 2u].xyz) * params.dx;
  return params.solidMotion[m].xyz + cross(params.solidMotion[m + 1u].xyz, arm);
}

// Velocity of a cell that solids fill completely (no fluid), p its center in finest cells: the
// motion of the solid it lies in, zero in a still solid or the terrain. The projection leaves these
// cells alone (everything weights a cell by its fluidity), so without it they kept whatever
// advection wrote into them, and readbacks and exports showed it.
fn solidCellVelocity(p: vec3f) -> vec3f {
  if (params.movingSolidMask == 0u || params.solidMask == 0u || solidDistance(p) > 0.0) { return vec3f(0.0); }
  return solidVelocity(p);
}

// What a neighbor cell (x, y, z) of fluidity f at a level of cell size `scale` adds to the flux
// through the face between it and a cell, besides f × its fluid velocity: the velocity of the
// solid that fills the rest of it. Zero unless a solid moves.
fn solidFlux(f: f32, x: i32, y: i32, z: i32, scale: i32) -> vec3f {
  if (params.movingSolidMask == 0u || f >= 1.0) { return vec3f(0.0); }
  return (1.0 - f) * solidVelocity((vec3f(f32(x), f32(y), f32(z)) + .5) * f32(scale));
}

// Weather terrain: a height field inside the domain footprint, with vertical walls at its edges
fn terrainSDF(p: vec3f) -> f32 {
  let outside = max(max(-p.x, p.x - f32(params.gx)), max(-p.z, p.z - f32(params.gz)));
  let edge = clamp(p.xz, vec2f(0.0), vec2f(f32(params.gx), f32(params.gz)) - .5);
  let above = (p.y - terrainHeightCells(edge.x, edge.y)) * .5;
  return select(above, max(outside, above), outside > 0.0);
}

// One call of solidDistance: the compiler inlines it, with its loop over the solids, at every call
fn sceneSDF(p: vec3f) -> f32 {
  let weather = isWeather();
  var d = 1e9;
  if (weather) { d = terrainSDF(p); }
  if (params.solidMask != 0u) {
    let solid = solidDistance(p);
    d = select(solid, min(d, solid), weather);
  }
  return d;
}

// Central differences of the scene's distance. The six distances come from one call site in a loop:
// the compiler inlines the distance, with its loop over the solids, at every call.
fn sceneNormal(p: vec3f) -> vec3f {
  let e = .5;
  let weather = isWeather();
  var lo = p - e;
  var hi = p + e;
  var q = p;
  if (!weather) {
    // Differences inside the domain only (one-sided at its faces): the solid volume ends there
    let g = domainSize();
    lo = clamp(lo, vec3f(0.0), g);
    hi = clamp(hi, vec3f(0.0), g);
    q = clamp(p, vec3f(0.0), g);
  }
  var d: array<f32, 6>;
  for (var i = 0u; i < 6u; i++) {
    let k = i / 2u;
    var x = q;
    x[k] = select(lo[k], hi[k], i % 2u == 0u);
    d[i] = sceneSDF(x);
  }
  var n = vec3f(d[0] - d[1], d[2] - d[3], d[4] - d[5]);
  if (!weather) { n /= max(hi - lo, vec3f(1e-3)); }
  return normalize(n);
}

fn hasSolids() -> bool { return params.solidMask != 0u || isWeather(); }

fn getCellFluidity(x: i32, y: i32, z: i32, scale: i32) -> f32 {
  var overlap = 0.0;
  if (params.solidMask != 0u) {
    let d = solidDistance((vec3f(f32(x), f32(y), f32(z)) + .5) * f32(scale));
    overlap = clamp(.5 - d / (f32(scale) * 1.73205), 0.0, 1.0);
  }
  if (isWeather()) { overlap = max(overlap, terrainOverlap(x, y, z, scale)); }
  return 1.0 - overlap;
}

struct SourceRates { velocity: vec3f, density: f32, scalars: vec4f }

// Source rates per second at the center of a cell, summed over the sources whose box holds it
fn sourceAt(x: i32, y: i32, z: i32, scale: i32) -> SourceRates {
  let p = (vec3f(f32(x), f32(y), f32(z)) + .5) * f32(scale);
  var r = SourceRates(vec3f(0.0), 0.0, vec4f(0.0));
  for (var i = 0u; i < MAX_SOURCES; i++) {
    if (((params.sourceMask >> i) & 1u) == 0u) { continue; }
    var rows = array<vec4f, 3>(params.sourceXform[3u * i], params.sourceXform[3u * i + 1u], params.sourceXform[3u * i + 2u]);
    let local = xform(&rows, p);
    if (any(local < vec3f(0.0)) || any(local > vec3f(1.0)) || ((params.scoreSourceMask >> i) & 1u) != 0u) { continue; }
    let s = sampleSource(i, volumeCoords(local, sourceDims(i)));
    if (((params.sourceVelocityMask >> i) & 1u) != 0u) {
      r.velocity += s.xyz;
    } else if (params.sourceField[i] == 0u) {
      r.density += s.r;
    } else {
      r.scalars[params.sourceField[i] - 1u] += s.r;
    }
  }
  return r;
}

fn isOutside(x: i32, y: i32, z: i32, scale: i32) -> bool {
  return x < 0 || y < 0 || z < 0 || x * scale >= params.gx || y * scale >= params.gy ||
    z * scale >= params.gz;
}

fn faceType(f: u32) -> u32 { return params.faceType[f / 4u][f % 4u]; }

// The face whose condition applies to a cell outside the domain (6: inside). Where faces meet,
// inflow and wind win over no-slip, no-slip over outflow, outflow over free-slip, then the lower
// index.
fn boundaryFace(x: i32, y: i32, z: i32, scale: i32) -> u32 {
  let outside = array<bool, 6>((x < 0), (x * scale >= params.gx), (y < 0), (y * scale >= params.gy), (z < 0),
    (z * scale >= params.gz));
  // Rank of FACE_NO_SLIP, FACE_FREE_SLIP, FACE_INFLOW, FACE_OUTFLOW, FACE_WIND
  let rank = array<u32, 5>(1u, 3u, 0u, 2u, 0u);
  var best = 6u;
  var bestRank = 5u;
  for (var f = 0u; f < 6u; f++) {
    if (outside[f]) {
      let r = rank[min(faceType(f), 4u)];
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
  let f = boundaryFace(x, y, z, scale);
  if (f == 6u) { return v; }
  switch (faceType(f)) {
    case FACE_INFLOW: { return faceValue(f, x, y, z, scale).xyz; }
    case FACE_OUTFLOW: {
      // The flow continues past the face, but only outwards: flow drawn back in through an open face
      // fed swirls that grew without bound
      var r = v;
      let axis = f / 2u;
      r[axis] = select(max(r[axis], 0.0), min(r[axis], 0.0), f % 2u == 0u);
      return r;
    }
    case FACE_WIND: { return vec3f(params.wind.x, v.y, params.wind.y); }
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
    case FACE_OUTFLOW, FACE_WIND: { return q; }
    default: { return 0.0; }
  }
}

// Upward acceleration of a cell from the density and the extra scalar fields (buoyancy)
fn smokeLift(density: f32, i: u32) -> f32 {
  var a = params.densityBuoyancy * density;
  for (var k = 0u; k < params.scalarCount; k++) { a += params.scalarBuoyancy[k] * scalarAt(k, i); }
  return a;
}

// Refinement score the score sources add at p (finest cells)
fn scoreSourceAt(p: vec3f) -> f32 {
  var r = 0.0;
  for (var i = 0u; i < MAX_SOURCES; i++) {
    if (((params.scoreSourceMask >> i) & 1u) == 0u) { continue; }
    var rows = array<vec4f, 3>(params.sourceXform[3u * i], params.sourceXform[3u * i + 1u], params.sourceXform[3u * i + 2u]);
    let local = xform(&rows, p);
    if (any(local < vec3f(0.0)) || any(local > vec3f(1.0))) { continue; }
    r += sampleSource(i, volumeCoords(local, sourceDims(i))).r;
  }
  return r;
}

// Extra scalar field k next to a cell (walls hold 0)
fn scalarBndCond(q: f32, k: u32, x: i32, y: i32, z: i32, scale: i32) -> f32 {
  let f = boundaryFace(x, y, z, scale);
  if (f == 6u) { return q; }
  switch (faceType(f)) {
    case FACE_INFLOW: { return params.faceScalars[f][k]; }
    case FACE_OUTFLOW, FACE_WIND: { return q; }
    default: { return 0.0; }
  }
}

// Field f of the advected scalars: 0 the density, 1 + k extra scalar field k
fn fieldBndCond(q: f32, f: u32, x: i32, y: i32, z: i32, scale: i32) -> f32 {
  if (f == 0u) { return densityBndCond(q, x, y, z, scale); }
  return scalarBndCond(q, f - 1u, x, y, z, scale);
}

fn fieldDecay(f: u32) -> f32 {
  if (f == 0u) { return params.densityDecay; }
  return params.scalarDecay[f - 1u];
}

// Sampling state shared by the raymarcher (MarchAux in raymarching.cuh).
// ci[1] is +z, ci[2] is +y, ci[4] is +x.
struct Aux {
  ipos: vec3i,
  fraction: vec3f,
  ci: array<u32, 8>,
  scale: i32,
  density: f32,
  // Weather scenes: (cloud + ice, ash, fire, rain) densities, and smoke from sources
  weather: vec4f,
  smoke: f32,
  // Color of the smoke (the density and the extra scalar fields drawn in colors of their own)
  tint: vec3f,
  // Value of the emissive field (Params.emissionField)
  emit: f32,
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

fn interpScalar(aux: Aux, k: u32) -> f32 {
  var c: array<f32, 8>;
  for (var i = 0u; i < 8u; i++) { c[i] = scalarAt(k, aux.ci[i]); }
  return trilerp(aux.fraction, c);
}

// Opacity the extra scalar fields drawn in color (or glowing) add to a cell (empty-space bounds)
fn scalarExtinction(i: u32) -> f32 {
  var e = 0.0;
  if (params.emissionField >= 2u) { e += params.emissionOpacity * abs(scalarAt(params.emissionField - 2u, i)); }
  for (var k = 0u; k < params.scalarCount; k++) {
    if (((params.renderScalars >> k) & 1u) != 0u) { e += params.scalarColors[k].w * abs(scalarAt(k, i)); }
  }
  return e;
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
