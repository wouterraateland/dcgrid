// Port of raymarching.cuh and the k_*_render kernels.
// Requires the grid module to define sampleGrid(pos) -> Aux, densityAt, velocityAt, fluidityAt.

@group(3) @binding(0) var outTex: texture_storage_2d<rgba8unorm, write>;
// HDR target (render_hdr), the host's depth buffer and the depth output (Params.hostDepth, depthOutput)
@group(3) @binding(7) var outHdr: texture_storage_2d<rgba16float, write>;
@group(3) @binding(8) var hostDepthTex: texture_depth_2d;
@group(3) @binding(9) var depthOut: texture_storage_2d<r32float, write>;
// Sun transmittance volume, written by light_volume once per simulation step
@group(3) @binding(1) var lightTex: texture_3d<f32>;
@group(3) @binding(2) var lightSampler: sampler;
@group(3) @binding(3) var lightOut: texture_storage_3d<rgba16float, write>;
// Extinction density at light-volume resolution: written by light_density, then marched through by
// light_volume with hardware filtering instead of sampling the grid at every shadow-ray step
@group(3) @binding(4) var densityOut: texture_storage_3d<rgba16float, write>;
@group(3) @binding(5) var densityTex: texture_3d<f32>;
@group(3) @binding(6) var densitySampler: sampler;
// Several simulations (dcgridRenderMulti): the slabs this domain's part of the image goes into; the
// sun's transmittance through the other domains (light_foreign writes it, light_volume reads it)
@group(3) @binding(10) var slabsOut: texture_storage_2d_array<rgba16float, write>;
@group(3) @binding(11) var foreignOut: texture_storage_3d<r32float, write>;
@group(3) @binding(12) var foreignDensity0: texture_3d<f32>;
@group(3) @binding(13) var foreignDensity1: texture_3d<f32>;
@group(3) @binding(14) var foreignDensity2: texture_3d<f32>;
@group(3) @binding(15) var foreignSampler: sampler;
@group(3) @binding(16) var foreignTex: texture_3d<f32>;

const STEP_MULTIPLIER: f32 = 1.0;

const R_NONE: u32 = 0u;
const R_SCENE: u32 = 1u;
const R_FLOOR: u32 = 2u;
const R_DEBUG: u32 = 3u;

// What the raymarch sees at pos: the grid's sample, with the extra scalar fields drawn in color added
// to the smoke's opacity and color
// Smoke color at a density (smokeRamp, or smokeColor without stops)
fn smokeColorAt(density: f32) -> vec3f {
  let n = params.smokeRampCount;
  if (n == 0u) { return params.smokeColor.rgb; }
  var c = params.smokeRamp[0].rgb;
  for (var i = 1u; i < n; i++) {
    let a = params.smokeRamp[i - 1u];
    let b = params.smokeRamp[i];
    if (density > a.w) { c = mix(a.rgb, b.rgb, clamp((density - a.w) / max(b.w - a.w, 1e-12), 0.0, 1.0)); }
  }
  return c;
}

fn renderSample(pos: vec3f) -> Aux {
  var aux = sampleGrid(pos);
  if (params.emissionField == 1u) {
    aux.emit = max(select(aux.density, aux.smoke, isWeather()), 0.0);
  } else if (params.emissionField >= 2u) {
    aux.emit = max(interpScalar(aux, params.emissionField - 2u), 0.0);
  }
  let smoke = smokeColorAt(select(max(aux.density, 0.0), aux.smoke, isWeather()));
  aux.tint = smoke;
  if (params.renderScalars == 0u) { return aux; }
  let base = select(max(aux.density, 0.0), aux.smoke, isWeather());
  var opacity = 0.0;
  var color = base * smoke;
  for (var k = 0u; k < params.scalarCount; k++) {
    if (((params.renderScalars >> k) & 1u) == 0u) { continue; }
    let e = params.scalarColors[k].w * max(interpScalar(aux, k), 0.0);
    opacity += e;
    color += e * params.scalarColors[k].rgb;
  }
  aux.density += opacity;
  if (isWeather()) { aux.smoke += opacity; }
  if (base + opacity > 0.0) { aux.tint = color / (base + opacity); }
  return aux;
}

// The smoke from the light volume (sampleLightVolume): its density, filtered, in the smoke's color;
// scale: finest cells per light voxel
fn lightVolumeSample(pos: vec3f) -> Aux {
  var aux: Aux;
  aux.density = textureSampleLevel(lightTex, lightSampler, pos * invDomainSize(), 0.0).g;
  aux.scale = max(1, i32(round(f32(params.gx) / f32(textureDimensions(lightTex).x))));
  aux.tint = smokeColorAt(max(aux.density, 0.0));
  return aux;
}

fn safeDir(d: vec3f) -> vec3f {
  let s = select(vec3f(-1.0), vec3f(1.0), d >= vec3f(0.0));
  return select(d, s * 1e-7, abs(d) < vec3f(1e-7));
}

fn densityToAlpha(distance: f32, density: f32) -> f32 {
  return 1.0 - exp(-distance * params.dx * density);
}

fn mixColor(src: vec3f, srcAlpha: f32, dst: ptr<function, vec4f>) {
  if (srcAlpha > 1e-6) {
    let d = *dst;
    let impact = (1.0 - d.a) * srcAlpha;
    *dst = vec4f((d.rgb * d.a + src * impact) / (d.a + impact), d.a + impact);
  }
}

// Returns (dNear, dFar); hit when dNear < dFar && dFar > 0.
fn rayDomainIntersections(o: vec3f, dirInv: vec3f) -> vec2f {
  let c = vec3f(f32(params.gx), f32(params.gy), f32(params.gz)) * .5;
  let n = dirInv * (o - c);
  let k = abs(dirInv) * c;
  let t1 = -n - k;
  let t2 = -n + k;
  return vec2f(max(max(t1.x, t1.y), t1.z), min(min(t2.x, t2.y), t2.z));
}

fn lightmarchChannel(origin: vec3f, sunDir: vec3f, sunDirInv: vec3f, withFluid: bool) -> f32 {
  var lightTransport = 1.0;

  // Solids shade only within the domain: the march ends where the sun ray leaves it
  let nfSolid = rayDomainIntersections(origin, sunDirInv);
  if (params.renderSolids != 0u && hasSolids() && nfSolid.x < nfSolid.y && nfSolid.y > 0.0) {
    var dScene = max(nfSolid.x, 0.0);
    for (var i = 0; i < 100 && dScene < nfSolid.y; i++) {
      let sdf = sceneSDF(origin + sunDir * dScene);
      if (dScene > 0.0) {
        lightTransport = min(lightTransport, (sdf / dScene) / .06);
      }
      if (lightTransport <= 1e-2) { return 0.0; }
      dScene += max(sdf, 1e-2);
    }
  }

  if (withFluid) {
    let nf = rayDomainIntersections(origin, sunDirInv);
    var dNear = nf.x;
    var dFar = nf.y;
    if (dNear < dFar && dFar > 0.0) {
      var pos = origin;
      if (dNear > 0.0) {
        pos += sunDir * dNear;
        dFar -= dNear;
      }
      let stepSize = max(dFar / f32(params.shadowSamples), 1e-1);
      var density = 0.0;
      var dCurrent = stepSize;
      for (var i = 0u; i < params.shadowSamples && dCurrent < dFar && density < 5.0; i++) {
        pos += sunDir * stepSize;
        let aux = renderSample(pos);
        density += aux.density * params.dx * stepSize;
        dCurrent += stepSize;
      }
      lightTransport *= exp(-density);
    }
  }

  return lightTransport;
}

// Henyey-Greenstein phase function blend (weather.cuh)
fn hg(a: f32, g: f32) -> f32 {
  let g2 = g * g;
  let f = g2 - 2.0 * g * a + 1.0;
  return (1.0 - g2) / (4.0 * 3.1415 * f * sqrt(f));
}

fn phase(a: f32) -> f32 {
  let p = params.phase;
  return params.phaseBase + (hg(a, p.x) * p.z + hg(a, p.y) * (1.0 - p.z)) * p.w;
}

fn shadeWeather(aux: Aux, pos: vec3f, dir: vec3f, sunDir: vec3f, stepSize: f32, color: ptr<function, vec4f>) {
  let d = aux.weather;
  if (d.x + d.y + d.z + d.w + aux.smoke <= 1e-6) { return; }
  var illumination = params.sunColor.rgb * phase(dot(dir, sunDir));
  if (params.renderShadows != 0u) { illumination *= cachedSunLight(pos); }
  illumination = params.ambientColor.rgb + (1.0 - params.ambient) * illumination + volumeLights(pos);
  mixColor(params.fireColor.rgb, densityToAlpha(d.z, stepSize), color);
  mixColor(illumination * params.cloudColor.rgb, densityToAlpha(d.x, stepSize), color);
  mixColor(illumination * params.ashColor.rgb, densityToAlpha(d.y, stepSize), color);
  mixColor(illumination * params.rainColor.rgb, densityToAlpha(d.w, stepSize), color);
  mixColor(illumination * aux.tint, densityToAlpha(aux.smoke, stepSize), color);
}

// ---------------------------------------------------------------- lights besides the sun

const LIGHT_DIRECTIONAL: u32 = 0u;
const LIGHT_POINT: u32 = 1u;
const LIGHT_SPOT: u32 = 2u;

// Glow of the emissive field at a value (emissionRamp)
fn emissionColorAt(v: f32) -> vec3f {
  let n = params.emissionRampCount;
  if (n == 0u) { return vec3f(0.0); }
  var c = params.emissionRamp[0].rgb;
  for (var i = 1u; i < n; i++) {
    let a = params.emissionRamp[i - 1u];
    let b = params.emissionRamp[i];
    if (v > a.w) { c = mix(a.rgb, b.rgb, clamp((v - a.w) / max(b.w - a.w, 1e-12), 0.0, 1.0)); }
  }
  return c;
}

// Smoke transmittance from p to q (cells), marched through the light volume's density
fn smokeTransmittance(p: vec3f, q: vec3f) -> f32 {
  const STEPS: u32 = 16u;
  let d = q - p;
  let step = length(d) / f32(STEPS);
  var density = 0.0;
  for (var i = 0u; i < STEPS; i++) {
    let s = p + d * ((f32(i) + .5) / f32(STEPS));
    if (any(s < vec3f(0.0)) || any(s > domainSize())) { continue; }
    density += textureSampleLevel(lightTex, lightSampler, s * invDomainSize(), 0.0).g * params.dx * step;
  }
  return exp(-density);
}

// Soft shadow of the solids between p and q (cells), as lightmarchChannel's
fn solidShadow(p: vec3f, q: vec3f) -> f32 {
  if (params.renderSolids == 0u || !hasSolids()) { return 1.0; }
  let d = q - p;
  let len = length(d);
  let dir = d / max(len, 1e-6);
  var t = 1.0;
  var dScene = 1e-1;
  for (var i = 0; i < 100 && dScene < len; i++) {
    let sdf = sceneSDF(p + dir * dScene);
    t = min(t, (sdf / dScene) / .06);
    if (t <= 1e-2) { return 0.0; }
    dScene += max(sdf, 1e-2);
  }
  return t;
}

struct LightRay { radiance: vec3f, toLight: vec3f }

// Light i arriving at p (cells): its radiance after falloff, cone and shadows, and the direction
// towards it. surface: shadowed by solids too.
fn lightRay(i: u32, p: vec3f, surface: bool) -> LightRay {
  let color = params.lightColor[i].rgb;
  let lp = params.lightPosition[i];
  let spot = params.lightSpot[i];
  let shadows = spot.z != 0.0;
  if (params.lightType[i] == LIGHT_DIRECTIONAL) {
    let toLight = -params.lightDirection[i].xyz;
    var t = 1.0;
    if (shadows && params.renderShadows != 0u) {
      // Its channel of the transmittance volume (the smoke), and the solids
      if (spot.w == 2.0) { t = textureSampleLevel(lightTex, lightSampler, p * invDomainSize(), 0.0).b; }
      if (spot.w == 3.0) { t = textureSampleLevel(lightTex, lightSampler, p * invDomainSize(), 0.0).a; }
      if (surface) { t *= solidShadow(p, p + toLight * 1e4); }
    }
    return LightRay(color * t, toLight);
  }
  let d = lp.xyz - p;
  let len = length(d);
  let toLight = d / max(len, 1e-6);
  var r = color;
  if (lp.w > 0.0) { r /= 1.0 + (len / lp.w) * (len / lp.w); }
  if (params.lightType[i] == LIGHT_SPOT) { r *= smoothstep(spot.y, spot.x, dot(-toLight, params.lightDirection[i].xyz)); }
  if (shadows && params.renderShadows != 0u && any(r > vec3f(0.0))) {
    r *= smokeTransmittance(p, lp.xyz);
    if (surface) { r *= solidShadow(p, lp.xyz); }
  }
  return LightRay(r, toLight);
}

// Light the extra lights scatter at a smoke sample
fn volumeLights(p: vec3f) -> vec3f {
  var l = vec3f(0.0);
  for (var i = 0u; i < params.lightCount; i++) { l += lightRay(i, p, false).radiance; }
  return l;
}

// Light the extra lights bring onto a surface with normal n
fn surfaceLights(p: vec3f, n: vec3f) -> vec3f {
  var l = vec3f(0.0);
  for (var i = 0u; i < params.lightCount; i++) {
    let r = lightRay(i, p + n * .5, true);
    l += r.radiance * max(0.0, dot(n, r.toLight));
  }
  return l;
}

// The first opaque thing along a ray (dir from safeDir): the debug slice, the floor or a solid, or
// the host's geometry at dHost (kind R_NONE)
struct Surface { d: f32, kind: u32 }

fn findSurface(origin: vec3f, dir: vec3f, dHost: f32) -> Surface {
  var dSolid = dHost;
  var renderable = R_NONE;

  // Debug slice: the plane at slicePosition along sliceAxis, within the domain
  let sliceAxis = params.sliceAxis;
  if (params.renderChannel != CH_FLUID && (params.slicePosition - origin[sliceAxis]) * dir[sliceAxis] > 0.0) {
    let dDebug = (params.slicePosition - origin[sliceAxis]) / dir[sliceAxis];
    let p = origin + dDebug * dir;
    let g = vec3f(f32(params.gx), f32(params.gy), f32(params.gz));
    var inside = true;
    for (var k = 0u; k < 3u; k++) {
      if (k != sliceAxis && (p[k] < 0.0 || p[k] >= g[k])) { inside = false; }
    }
    if (inside && dDebug < dSolid) {
      dSolid = dDebug;
      renderable = R_DEBUG;
    }
  }

  // Floor
  if (params.renderSolids != 0u && params.renderFloor != 0u && (0.0 - origin.y) * dir.y > 0.0) {
    let dFloor = (0.0 - origin.y) / dir.y;
    if (dFloor < dSolid) {
      dSolid = dFloor;
      renderable = R_FLOOR;
    }
  }

  // Scene: solids show within the domain, so the march runs only where the ray crosses it
  let nf = rayDomainIntersections(origin, 1.0 / dir);
  if (params.renderSolids != 0u && hasSolids() && nf.x < nf.y && nf.y > 0.0) {
    var sdf = FLT_MAX;
    var dScene = max(nf.x, 0.0);
    let dLast = min(dSolid, nf.y);
    for (var i = 0; i < 100; i++) {
      sdf = sceneSDF(origin + dir * dScene);
      if (sdf < 1e-1 || dScene >= dLast) { break; }
      dScene += sdf;
    }
    if (sdf < 1e-1 && dScene < dSolid) {
      dSolid = dScene;
      renderable = R_SCENE;
    }
  }
  return Surface(dSolid, renderable);
}

// dHost: where the host's geometry stops the ray (cells along it); hit: set to the distance of the
// first opaque surface or of half opacity in the smoke (FLT_MAX for none)
fn raymarch(origin: vec3f, dirIn: vec3f, sunDir: vec3f, dHost: f32, hit: ptr<function, f32>) -> vec4f {
  let dir = safeDir(dirIn);
  return raymarchSegment(origin, dir, sunDir, findSurface(origin, dir, dHost), 0.0, FLT_MAX, hit);
}

// The part of a ray from dStart to dEnd (cells), unattenuated by what lies before it: the smoke, and
// the surface if it lies in the segment
fn raymarchSegment(origin: vec3f, dir: vec3f, sunDir: vec3f, surface: Surface, dStart: f32, dEnd: f32,
                   hit: ptr<function, f32>) -> vec4f {
  let ambientInv = 1.0 - params.ambient;
  let floorIllumination = max(0.0, sunDir.y);
  let dirInv = 1.0 / dir;
  let sunDirInv = 1.0 / safeDir(sunDir);
  let sliceAxis = params.sliceAxis;

  var color = vec4f(0.0);
  let dSolid = surface.d;
  var renderable = surface.kind;
  if (dSolid < dStart || dSolid >= dEnd) { renderable = R_NONE; }
  *hit = FLT_MAX;
  var illumination = 0.0;

  if (params.renderChannel == CH_FLUID) {
    let nf = rayDomainIntersections(origin, dirInv);
    if (nf.x < nf.y && nf.y > 0.0) {
      var dCurrent = max(max(nf.x, params.zNear), dStart);
      var pos = origin + dir * dCurrent;
      let dMax = min(min(nf.y, dSolid), dEnd);
      // raymarchStep cells per step (half a cell by default), measured in cells of the level sampled
      // last (DCGrid coarse regions get proportionally longer steps)
      var stepLength = params.raymarchStep;
      // Box around the last position found to hold matter; empty space is looked up outside it
      var boxLo = vec3f(1.0);
      var boxHi = vec3f(0.0);
      for (var it = 0; it < 8192 && dCurrent < dMax && color.a <= .99; it++) {
        if (color.a >= .5 && *hit == FLT_MAX) { *hit = dCurrent; }
        if (any(pos < boxLo) || any(pos >= boxHi)) {
          let box = emptySpace(pos);
          if (box.empty && all(pos >= box.lo) && all(pos < box.hi)) {
            // Jump to just past where the ray leaves the box
            let tExit = (select(box.lo, box.hi, dir > vec3f(0.0)) - pos) * dirInv;
            dCurrent = min(dCurrent + max(min(min(tExit.x, tExit.y), tExit.z), 0.0) + 1e-2, dMax);
            pos = origin + dir * dCurrent;
            continue;
          }
          boxLo = box.lo;
          boxHi = box.hi;
        }
        let prevPos = pos;
        dCurrent = min(max(dCurrent * STEP_MULTIPLIER, dCurrent + stepLength), dMax);
        pos = origin + dir * dCurrent;
        let mid = (prevPos + pos) * .5;
        var aux: Aux;
        if (params.sampleLightVolume != 0u && !isWeather()) { aux = lightVolumeSample(mid); } else { aux = renderSample(mid); }
        stepLength = params.raymarchStep * f32(aux.scale);
        if (isWeather()) {
          if (aux.emit > 0.0) {
            mixColor(emissionColorAt(aux.emit), densityToAlpha(params.emissionOpacity * aux.emit, length(pos - prevPos)), &color);
          }
          shadeWeather(aux, mid, dir, sunDir, length(pos - prevPos), &color);
        } else if (aux.density > 1e-6) {
          let sampleAlpha = densityToAlpha(aux.density, length(pos - prevPos));
          illumination = 1.0;
          if (params.smokePhase != 0u) { illumination = phase(dot(dir, sunDir)); }
          if (params.renderShadows != 0u) {
            illumination *= cachedSunLight(mid);
          }
          illumination = params.ambient + illumination * ambientInv;
          let lit = (illumination + volumeLights(mid)) * aux.tint;
          if (params.emissionField == 0u) {
            mixColor(lit, sampleAlpha, &color);
          } else {
            // The glow adds its light to the smoke's; where it is more opaque than the smoke, it shows itself
            let glowAlpha = densityToAlpha(params.emissionOpacity * aux.emit, length(pos - prevPos));
            let alpha = max(sampleAlpha, glowAlpha);
            mixColor((sampleAlpha * lit + glowAlpha * emissionColorAt(aux.emit)) / alpha, alpha, &color);
          }
        } else if (aux.emit > 0.0) {
          // Glow without smoke (a hot field, say)
          mixColor(emissionColorAt(aux.emit), densityToAlpha(params.emissionOpacity * aux.emit, length(pos - prevPos)), &color);
        }
      }
    }
  }

  var pos = origin + dir * dSolid;
  let backgroundAlpha = densityToAlpha(1e-6, dSolid);
  if (color.a >= .5 && *hit == FLT_MAX) { *hit = dSolid; }
  if (renderable != R_NONE) { *hit = min(*hit, dSolid); }

  // Surfaces: the terrain or a solid standing on it (weather, lit by its sun and sky), a solid, or the
  // floor. Shaded in one place: the compiler inlines the shadow and light marches at every call
  if (renderable == R_SCENE || renderable == R_FLOOR) {
    var normal = vec3f(0.0, 1.0, 0.0);
    var albedo: vec3f;
    var sun: vec3f;
    var ambient = vec3f(params.ambient);
    var pattern = 1.0;
    if (renderable == R_FLOOR) {
      pos.y = 0.0;
      albedo = params.floorColor.rgb;
      sun = vec3f(floorIllumination);
      // Checkerboard pattern
      let gx = f32(params.gx);
      if (params.floorPattern == 1u) { pattern = 1.0 + .1 * (abs(floor(pos.x / gx) + floor(pos.z / gx)) % 2.0); }
    } else if (isWeather()) {
      let onSolid = params.solidMask != 0u && solidDistance(pos) < terrainSDF(pos);
      if (onSolid) {
        normal = sceneNormal(pos);
        albedo = solidColorAt(pos);
      } else {
        normal = terrainNormal(pos);
        albedo = terrainColor(pos);
      }
      sun = params.sunColor.rgb * max(0.0, dot(normal, sunDir));
      ambient = params.ambientColor.rgb;
    } else {
      normal = sceneNormal(pos);
      albedo = solidColorAt(pos);
      sun = vec3f(max(0.0, dot(normal, sunDir)));
    }
    if (params.renderShadows != 0u) { sun *= lightmarchSurface(pos, sunDir, sunDirInv); }
    let light = (ambient + sun * ambientInv + surfaceLights(pos, normal)) * pattern;
    mixColor(light * albedo, 1.0 - backgroundAlpha, &color);
  }

  if (renderable == R_DEBUG) {
    pos[sliceAxis] = params.slicePosition;
    let aux = sampleGrid(pos);
    let range = params.sliceRange;

    if (params.renderChannel == CH_DENSITY) {
      mixColor(vec3f((aux.density - range.x) / (range.y - range.x), 0.0, 0.0), 1.0, &color);
    }
    if (params.renderChannel == CH_VELOCITY) {
      // Dark blue to white over the range
      let v = 3.0 * (length(interpVelocity(aux)) - range.x) / (range.y - range.x);
      mixColor(vec3f(v - 2.0, v - 1.0, v), 1.0, &color);
    }
    if (params.renderChannel == CH_RESOLUTION) {
      // Alternating blocks of 4³ cells: a checkerboard on a slice along any axis
      let b = aux.ipos / 4;
      let c = f32((b.x + b.y + b.z) % 2);
      mixColor(vec3f(c), 1.0, &color);
    }
    if (params.renderChannel == CH_FLUIDITY) {
      mixColor(vec3f(interpFluidity(aux)), 1.0, &color);
    }
  }

  return color;
}

// Solid color at the floor, blending to solidColorTop with height
fn solidColorAt(pos: vec3f) -> vec3f {
  if (params.solidColorTop.w <= 0.0) { return params.solidColor.rgb; }
  let t = clamp(pos.y / (params.solidColorTop.w * f32(params.gy)), 0.0, 1.0);
  return mix(params.solidColor.rgb, params.solidColorTop.rgb, t);
}

fn cachedSunLight(pos: vec3f) -> f32 {
  let uvw = pos / vec3f(f32(params.gx), f32(params.gy), f32(params.gz));
  return textureSampleLevel(lightTex, lightSampler, uvw, 0.0).r;
}

// args.a, b, c: volume size, args.d: finest cells per light voxel
@compute @workgroup_size(4, 4, 4)
fn light_density(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= args.a || gid.y >= args.b || gid.z >= args.c) { return; }
  let aux = renderSample((vec3f(gid) + .5) * f32(args.d));
  textureStore(densityOut, gid, vec4f(aux.density, 0.0, 0.0, 1.0));
}

// Sun ray through the domain for the cached shadow marches: start, step and step count as in
// lightmarchChannel (end = 0 if the ray misses the domain)
struct SunRay { pos: vec3f, step: f32, end: f32 }

fn sunRay(origin: vec3f, sunDir: vec3f, sunDirInv: vec3f) -> SunRay {
  let nf = rayDomainIntersections(origin, sunDirInv);
  if (!(nf.x < nf.y && nf.y > 0.0)) { return SunRay(origin, 1.0, 0.0); }
  let dNear = max(nf.x, 0.0);
  let length = nf.y - dNear;
  return SunRay(origin + sunDir * dNear, max(length / f32(params.shadowSamples), 1e-1), length);
}

fn invDomainSize() -> vec3f { return 1.0 / vec3f(f32(params.gx), f32(params.gy), f32(params.gz)); }

// lightmarchChannel with the fluid part read from densityTex (light_volume)
fn lightmarchCached(origin: vec3f, sunDir: vec3f, sunDirInv: vec3f) -> f32 {
  let solid = lightmarchChannel(origin, sunDir, sunDirInv, false);
  if (solid <= 0.0) { return 0.0; }
  let r = sunRay(origin, sunDir, sunDirInv);
  var pos = r.pos;
  var density = 0.0;
  var dCurrent = r.step;
  for (var i = 0u; i < params.shadowSamples && dCurrent < r.end && density < 5.0; i++) {
    pos += sunDir * r.step;
    density += textureSampleLevel(densityTex, densitySampler, pos * invDomainSize(), 0.0).r * params.dx * r.step;
    dCurrent += r.step;
  }
  return solid * exp(-density);
}

// lightmarch for surfaces in render: the solid soft shadow is marched exactly, the fluid part is
// read from the density the light volume keeps in its green channel instead of sampling the grid
fn lightmarchSurface(origin: vec3f, sunDir: vec3f, sunDirInv: vec3f) -> f32 {
  let solid = lightmarchChannel(origin, sunDir, sunDirInv, false);
  if (solid <= 0.0 || params.renderChannel != CH_FLUID) { return solid; }
  let r = sunRay(origin, sunDir, sunDirInv);
  var pos = r.pos;
  var density = 0.0;
  var dCurrent = r.step;
  for (var i = 0u; i < params.shadowSamples && dCurrent < r.end && density < 5.0; i++) {
    pos += sunDir * r.step;
    density += textureSampleLevel(lightTex, lightSampler, pos * invDomainSize(), 0.0).g * params.dx * r.step;
    dCurrent += r.step;
  }
  return solid * exp(-density);
}

// Needs light_density first. Red: sun transmittance; green: the voxel's density, for
// lightmarchSurface.
@compute @workgroup_size(4, 4, 4)
fn light_volume(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= args.a || gid.y >= args.b || gid.z >= args.c) { return; }
  let pos = (vec3f(gid) + .5) * f32(args.d);
  let sunDir = params.sunDir.xyz;
  let t = lightmarchCached(pos, sunDir, 1.0 / safeDir(sunDir));
  // Shadowed directional lights besides the sun in blue and alpha
  var extra = vec2f(0.0, 1.0);
  for (var i = 0u; i < params.lightCount; i++) {
    let channel = params.lightSpot[i].w;
    if (channel < 2.0) { continue; }
    let toLight = -params.lightDirection[i].xyz;
    let tl = lightmarchCached(pos, toLight, 1.0 / safeDir(toLight));
    if (channel == 2.0) { extra.x = tl; } else { extra.y = tl; }
  }
  var foreign = 1.0;
  if (params.foreignCount > 0u) { foreign = textureLoad(foreignTex, gid, 0).r; }
  textureStore(lightOut, gid, vec4f(t * foreign, textureLoad(densityTex, gid, 0).r, extra));
}

fn foreignDensityAt(k: u32, uvw: vec3f) -> f32 {
  switch (k) {
    case 0u: { return textureSampleLevel(foreignDensity0, foreignSampler, uvw, 0.0).r; }
    case 1u: { return textureSampleLevel(foreignDensity1, foreignSampler, uvw, 0.0).r; }
    default: { return textureSampleLevel(foreignDensity2, foreignSampler, uvw, 0.0).r; }
  }
}

// The sun's transmittance at each light voxel through the other domains' smoke (their light_density
// volumes): params.shadowSamples steps through each domain the sun ray crosses
@compute @workgroup_size(4, 4, 4)
fn light_foreign(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= args.a || gid.y >= args.b || gid.z >= args.c) { return; }
  let pos = (vec3f(gid) + .5) * f32(args.d);
  let sunDir = params.sunDir.xyz;
  var depth = 0.0;
  for (var k = 0u; k < params.foreignCount; k++) {
    let r0 = params.foreignXform[3u * k];
    let r1 = params.foreignXform[3u * k + 1u];
    let r2 = params.foreignXform[3u * k + 2u];
    let o = vec3f(dot(r0.xyz, pos) + r0.w, dot(r1.xyz, pos) + r1.w, dot(r2.xyz, pos) + r2.w);
    let d = vec3f(dot(r0.xyz, sunDir), dot(r1.xyz, sunDir), dot(r2.xyz, sunDir));
    let inv = 1.0 / safeDir(d);
    let t0 = -o * inv;
    let t1 = (vec3f(1.0) - o) * inv;
    let tNear = max(max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z)), 0.0);
    let tFar = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
    if (tNear >= tFar) { continue; }
    let n = max(params.shadowSamples, 1u);
    let step = (tFar - tNear) / f32(n);
    for (var i = 0u; i < n; i++) {
      // t is along the sun ray in this domain's cells
      depth += foreignDensityAt(k, o + d * (tNear + (f32(i) + .5) * step)) * params.dx * step;
    }
  }
  textureStore(foreignOut, gid, vec4f(exp(-depth), 0.0, 0.0, 0.0));
}

// A point in clip space to domain meters (matrix camera)
fn unproject(c: vec3f) -> vec3f {
  let m = params.inverseViewProjection;
  let h = m[0] * c.x + m[1] * c.y + m[2] * c.z + m[3];
  return h.xyz / h.w;
}

// The host's depth at a pixel to a distance along the ray (cells), FLT_MAX without a depth input
fn hostDistance(gid: vec2u, near: vec3f, dir: vec3f) -> f32 {
  if (params.hostDepth == 0u) { return FLT_MAX; }
  let size = textureDimensions(hostDepthTex);
  let res = params.resolution;
  let texel = min(vec2u((vec2f(gid) + .5) * vec2f(size) / vec2f(res)), size - 1u);
  let depth = textureLoad(hostDepthTex, texel, 0);
  if (depth >= 1.0) { return FLT_MAX; }
  let ndc = vec2f(2.0 * (f32(gid.x) + .5) / f32(res.x) - 1.0, 1.0 - 2.0 * (f32(gid.y) + .5) / f32(res.y));
  return max(dot(unproject(vec3f(ndc, depth)) * params.rdx - near, dir), 0.0);
}

struct Shaded { color: vec4f, depth: f32 }

fn shadePixel(gid: vec3u) -> Shaded {
  let res = params.resolution;
  let cx = .5 * f32(res.x);
  let cy = .5 * f32(res.y);
  let s = params.fovScale / max(cx, cy);
  let step = 1.0 / params.aaSamples;
  let origin = params.eye.xyz * params.rdx;
  // Texture rows go top to bottom; the CUDA surface went bottom to top.
  let py = f32(res.y - 1u - gid.y);

  var acc = vec4f(0.0);
  var hit = FLT_MAX;
  var ray = vec3f(0.0);
  var rayOrigin = origin;
  // raymarch has a call per camera kind, each inlined by the compiler. One call for both would compile
  // about 0.35 s faster (Apple M1) but rendered 6% slower: the basis camera's copy is specialized
  for (var sx = 0.0; sx < 1.0; sx += step) {
    for (var sy = 0.0; sy < 1.0; sy += step) {
      var h = FLT_MAX;
      if (params.cameraMatrix != 0u) {
        // The subsample's point in clip space (pixel centers; rows top to bottom), unprojected at
        // the near and far planes
        let ndc = vec2f(2.0 * (f32(gid.x) + sx + .5 * step) / f32(res.x) - 1.0,
          1.0 - 2.0 * (f32(gid.y) + sy + .5 * step) / f32(res.y));
        let near = unproject(vec3f(ndc, 0.0)) * params.rdx;
        let far = unproject(vec3f(ndc, 1.0)) * params.rdx;
        let dir = normalize(far - near);
        acc += raymarch(near, dir, params.sunDir.xyz, hostDistance(gid.xy, near, dir), &h);
        if (h < hit) {
          hit = h;
          ray = dir;
          rayOrigin = near;
        }
        continue;
      }
      let view = normalize(vec3f((f32(gid.x) + sx - cx) * s, (py + sy - cy) * s, 1.0));
      let dir = normalize(params.right.xyz * view.x + params.up.xyz * view.y + params.forward.xyz * view.z);
      acc += raymarch(origin, dir, params.sunDir.xyz, FLT_MAX, &h);
      if (h < hit) {
        hit = h;
        ray = dir;
      }
    }
  }
  acc *= step * step;
  var out = vec4f(max(acc.rgb, vec3f(0.0)), clamp(acc.a, 0.0, 1.0));
  if (params.premultiplied != 0u) { out = vec4f(out.rgb * out.a, out.a); }
  // Depth of the first hit: clip depth for a matrix camera, meters for a basis camera
  var depth = select(FLT_MAX, 1.0, params.cameraMatrix != 0u);
  if (hit < FLT_MAX) {
    if (params.cameraMatrix != 0u) {
      let p = (rayOrigin + ray * hit) * params.dx;
      let m = params.viewProjection;
      let c = m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3];
      depth = clamp(c.z / c.w, 0.0, 1.0);
    } else {
      depth = hit * params.dx;
    }
  }
  return Shaded(out, depth);
}

// ---------------------------------------------------------------- several simulations

const MAX_SLABS: u32 = 32u;

// Where a ray runs through any of the domains of a multi render (cells of this domain), or an empty span
fn domainsSpan(origin: vec3f, dir: vec3f) -> vec2f {
  var span = vec2f(FLT_MAX, -FLT_MAX);
  for (var i = 0u; i < params.boxCount; i++) {
    let r0 = params.boxXform[3u * i];
    let r1 = params.boxXform[3u * i + 1u];
    let r2 = params.boxXform[3u * i + 2u];
    let o = vec3f(dot(r0.xyz, origin) + r0.w, dot(r1.xyz, origin) + r1.w, dot(r2.xyz, origin) + r2.w);
    let inv = 1.0 / safeDir(vec3f(dot(r0.xyz, dir), dot(r1.xyz, dir), dot(r2.xyz, dir)));
    let t0 = -o * inv;
    let t1 = (vec3f(1.0) - o) * inv;
    let tNear = max(max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z)), 0.0);
    let tFar = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
    if (tNear < tFar) { span = vec2f(min(span.x, tNear), max(span.y, tFar)); }
  }
  return span;
}

// This domain's part of a multi render: per slab (equal parts of where the pixel's ray runs through
// any domain, measured in meters so that every domain cuts the same slabs), premultiplied color and
// opacity, unattenuated by the slabs before it. The first slab starts at the camera, the last runs on.
@compute @workgroup_size(8, 8)
fn render_slabs(@builtin(global_invocation_id) gid: vec3u) {
  let res = params.resolution;
  if (gid.x >= res.x || gid.y >= res.y) { return; }
  let slabs = clamp(params.slabCount, 1u, MAX_SLABS);
  var acc: array<vec4f, MAX_SLABS>;
  let step = 1.0 / params.aaSamples;
  let cx = .5 * f32(res.x);
  let cy = .5 * f32(res.y);
  let s = params.fovScale / max(cx, cy);
  let py = f32(res.y - 1u - gid.y);
  for (var sx = 0.0; sx < 1.0; sx += step) {
    for (var sy = 0.0; sy < 1.0; sy += step) {
      var origin = params.eye.xyz * params.rdx;
      var dir: vec3f;
      var dHost = FLT_MAX;
      if (params.cameraMatrix != 0u) {
        let ndc = vec2f(2.0 * (f32(gid.x) + sx + .5 * step) / f32(res.x) - 1.0,
          1.0 - 2.0 * (f32(gid.y) + sy + .5 * step) / f32(res.y));
        origin = unproject(vec3f(ndc, 0.0)) * params.rdx;
        dir = normalize(unproject(vec3f(ndc, 1.0)) * params.rdx - origin);
        dHost = hostDistance(gid.xy, origin, dir);
      } else {
        let view = normalize(vec3f((f32(gid.x) + sx - cx) * s, (py + sy - cy) * s, 1.0));
        dir = normalize(params.right.xyz * view.x + params.up.xyz * view.y + params.forward.xyz * view.z);
      }
      dir = safeDir(dir);
      let span = domainsSpan(origin, dir);
      let surface = findSurface(origin, dir, dHost);
      // No domain on this ray, only surfaces (the floor): one segment, behind everything. One call
      // site keeps the shader small (the compiler inlines raymarchSegment at every call)
      let noDomain = span.x >= span.y;
      let length = (span.y - span.x) / f32(slabs);
      for (var k = select(0u, slabs - 1u, noDomain); k < slabs; k++) {
        let dStart = select(span.x + f32(k) * length, 0.0, k == 0u || noDomain);
        let dEnd = select(span.x + f32(k + 1u) * length, FLT_MAX, k == slabs - 1u);
        var h = FLT_MAX;
        let c = raymarchSegment(origin, dir, params.sunDir.xyz, surface, dStart, dEnd, &h);
        acc[k] += vec4f(max(c.rgb, vec3f(0.0)) * c.a, c.a);
      }
    }
  }
  for (var k = 0u; k < slabs; k++) { textureStore(slabsOut, gid.xy, k, acc[k] * step * step); }
}

@compute @workgroup_size(8, 8)
fn render(@builtin(global_invocation_id) gid: vec3u) {
  let res = params.resolution;
  if (gid.x >= res.x || gid.y >= res.y) { return; }
  let r = shadePixel(gid);
  textureStore(outTex, gid.xy, clamp(r.color, vec4f(0.0), vec4f(1.0)));
  if (params.depthOutput != 0u) { textureStore(depthOut, gid.xy, vec4f(r.depth, 0.0, 0.0, 0.0)); }
}

// HDR target: colors above 1 are kept
@compute @workgroup_size(8, 8)
fn render_hdr(@builtin(global_invocation_id) gid: vec3u) {
  let res = params.resolution;
  if (gid.x >= res.x || gid.y >= res.y) { return; }
  let r = shadePixel(gid);
  textureStore(outHdr, gid.xy, r.color);
  if (params.depthOutput != 0u) { textureStore(depthOut, gid.xy, vec4f(r.depth, 0.0, 0.0, 0.0)); }
}
