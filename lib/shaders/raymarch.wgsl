// Port of raymarching.cuh and the k_*_render kernels.
// Requires the grid module to define sampleGrid(pos) -> Aux, densityAt, velocityAt, fluidityAt.

@group(3) @binding(0) var outTex: texture_storage_2d<rgba8unorm, write>;
// Sun transmittance volume, written by light_volume once per simulation step
@group(3) @binding(1) var lightTex: texture_3d<f32>;
@group(3) @binding(2) var lightSampler: sampler;
@group(3) @binding(3) var lightOut: texture_storage_3d<rgba16float, write>;
// Extinction density at light-volume resolution: written by light_density, then marched through by
// light_volume with hardware filtering instead of sampling the grid at every shadow-ray step
@group(3) @binding(4) var densityOut: texture_storage_3d<rgba16float, write>;
@group(3) @binding(5) var densityTex: texture_3d<f32>;
@group(3) @binding(6) var densitySampler: sampler;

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

  if (params.renderSolids != 0u && hasSolids()) {
    var dScene = 0.0;
    // The steps grow with the distance to the solids; far beyond them nothing can shade, and the
    // march would otherwise run on to infinite positions
    for (var i = 0; i < 100 && dScene < 1e12; i++) {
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
  illumination = params.ambientColor.rgb + (1.0 - params.ambient) * illumination;
  mixColor(params.fireColor.rgb, densityToAlpha(d.z, stepSize), color);
  mixColor(illumination * params.cloudColor.rgb, densityToAlpha(d.x, stepSize), color);
  mixColor(illumination * params.ashColor.rgb, densityToAlpha(d.y, stepSize), color);
  mixColor(illumination * params.rainColor.rgb, densityToAlpha(d.w, stepSize), color);
  mixColor(illumination * aux.tint, densityToAlpha(aux.smoke, stepSize), color);
}

fn raymarch(origin: vec3f, dirIn: vec3f, sunDir: vec3f) -> vec4f {
  let dir = safeDir(dirIn);
  let ambientInv = 1.0 - params.ambient;
  let floorIllumination = max(0.0, sunDir.y);
  let sliceZ = f32(params.gz) * .5;
  let dirInv = 1.0 / dir;
  let sunDirInv = 1.0 / safeDir(sunDir);

  var color = vec4f(0.0);
  var dSolid = FLT_MAX;
  var renderable = R_NONE;
  var illumination = 0.0;

  // Debug slice
  if (params.renderChannel != CH_FLUID && (sliceZ - origin.z) * dir.z > 0.0) {
    let dDebug = (sliceZ - origin.z) / dir.z;
    let px = origin.x + dDebug * dir.x;
    let py = origin.y + dDebug * dir.y;
    if (px >= 0.0 && py >= 0.0 && px < f32(params.gx) && py < f32(params.gy) && dDebug < dSolid) {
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

  // Scene
  if (params.renderSolids != 0u && hasSolids()) {
    var sdf = FLT_MAX;
    var dScene = 0.0;
    for (var i = 0; i < 100; i++) {
      sdf = sceneSDF(origin + dir * dScene);
      if (sdf < 1e-1 || dScene >= dSolid) { break; }
      dScene += sdf;
    }
    if (sdf < 1e-1 && dScene < dSolid) {
      dSolid = dScene;
      renderable = R_SCENE;
    }
  }

  if (params.renderChannel == CH_FLUID) {
    let nf = rayDomainIntersections(origin, dirInv);
    if (nf.x < nf.y && nf.y > 0.0) {
      var dCurrent = max(nf.x, params.zNear);
      var pos = origin + dir * dCurrent;
      let dMax = min(nf.y, dSolid);
      // Half a cell per step, measured in cells of the level sampled last (DCGrid coarse regions
      // get proportionally longer steps; the uniform grid always uses .5)
      var stepLength = .5;
      // Box around the last position found to hold matter; empty space is looked up outside it
      var boxLo = vec3f(1.0);
      var boxHi = vec3f(0.0);
      for (var it = 0; it < 8192 && dCurrent < dMax && color.a <= .99; it++) {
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
        let aux = renderSample(mid);
        stepLength = .5 * f32(aux.scale);
        if (isWeather()) {
          shadeWeather(aux, mid, dir, sunDir, length(pos - prevPos), &color);
        } else if (aux.density > 1e-6) {
          let sampleAlpha = densityToAlpha(aux.density, length(pos - prevPos));
          illumination = 1.0;
          if (params.smokePhase != 0u) { illumination = phase(dot(dir, sunDir)); }
          if (params.renderShadows != 0u) {
            illumination *= cachedSunLight(mid);
          }
          illumination = params.ambient + illumination * ambientInv;
          mixColor(illumination * aux.tint, sampleAlpha, &color);
        }
      }
    }
  }

  var pos = origin + dir * dSolid;
  let backgroundAlpha = densityToAlpha(1e-6, dSolid);

  if (renderable == R_SCENE && isWeather()) {
    // Terrain, or a solid standing on it: lit by the weather's sun and sky
    let onSolid = params.solidMask != 0u && solidDistance(pos) < terrainSDF(pos);
    let normal = select(terrainNormal(pos), sceneNormal(pos), onSolid);
    var light = params.sunColor.rgb * max(0.0, dot(normal, sunDir));
    if (params.renderShadows != 0u) { light *= lightmarchSurface(pos, sunDir, sunDirInv); }
    light = params.ambientColor.rgb + (1.0 - params.ambient) * light;
    mixColor(light * select(terrainColor(pos), solidColorAt(pos), onSolid), 1.0 - backgroundAlpha, &color);
    renderable = R_NONE;
  }

  if (renderable == R_SCENE) {
    illumination = max(0.0, dot(sceneNormal(pos), sunDir));
    if (params.renderShadows != 0u) {
      illumination *= lightmarchSurface(pos, sunDir, sunDirInv);
    }
    illumination = params.ambient + illumination * ambientInv;
    mixColor(illumination * solidColorAt(pos), 1.0 - backgroundAlpha, &color);
  }

  if (renderable == R_FLOOR) {
    pos.y = 0.0;
    illumination = floorIllumination;
    if (params.renderShadows != 0u) {
      illumination *= lightmarchSurface(pos, sunDir, sunDirInv);
    }
    illumination = params.ambient + illumination * ambientInv;
    // Checkerboard pattern
    let gx = f32(params.gx);
    if (params.floorPattern == 1u) { illumination *= 1.0 + .1 * (abs(floor(pos.x / gx) + floor(pos.z / gx)) % 2.0); }
    mixColor(illumination * params.floorColor.rgb, 1.0 - backgroundAlpha, &color);
  }

  if (renderable == R_DEBUG) {
    pos.z = sliceZ;
    let aux = sampleGrid(pos);

    if (params.renderChannel == CH_DENSITY) {
      mixColor(vec3f(aux.density * 1e2, 0.0, 0.0), 1.0, &color);
    }
    if (params.renderChannel == CH_VELOCITY) {
      let v = length(interpVelocity(aux)) * 1e-1;
      mixColor(vec3f(v - 2.0, v - 1.0, v), 1.0, &color);
    }
    if (params.renderChannel == CH_RESOLUTION) {
      let c = f32((aux.ipos.x / 4 + aux.ipos.y / 4) % 2);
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
  textureStore(lightOut, gid, vec4f(t, textureLoad(densityTex, gid, 0).r, 0.0, 1.0));
}

// A point in clip space to domain meters (matrix camera)
fn unproject(c: vec3f) -> vec3f {
  let m = params.inverseViewProjection;
  let h = m[0] * c.x + m[1] * c.y + m[2] * c.z + m[3];
  return h.xyz / h.w;
}

@compute @workgroup_size(8, 8)
fn render(@builtin(global_invocation_id) gid: vec3u) {
  let res = params.resolution;
  if (gid.x >= res.x || gid.y >= res.y) { return; }

  let cx = .5 * f32(res.x);
  let cy = .5 * f32(res.y);
  let s = params.fovScale / max(cx, cy);
  let step = 1.0 / params.aaSamples;
  let origin = params.eye.xyz * params.rdx;
  // Texture rows go top to bottom; the CUDA surface went bottom to top.
  let py = f32(res.y - 1u - gid.y);

  var acc = vec4f(0.0);
  for (var sx = 0.0; sx < 1.0; sx += step) {
    for (var sy = 0.0; sy < 1.0; sy += step) {
      if (params.cameraMatrix != 0u) {
        // The subsample's point in clip space (pixel centers; rows top to bottom), unprojected at
        // the near and far planes
        let ndc = vec2f(2.0 * (f32(gid.x) + sx + .5 * step) / f32(res.x) - 1.0,
          1.0 - 2.0 * (f32(gid.y) + sy + .5 * step) / f32(res.y));
        let near = unproject(vec3f(ndc, 0.0));
        let far = unproject(vec3f(ndc, 1.0));
        acc += raymarch(near * params.rdx, normalize(far - near), params.sunDir.xyz);
        continue;
      }
      let view = normalize(vec3f((f32(gid.x) + sx - cx) * s, (py + sy - cy) * s, 1.0));
      let dir = normalize(params.right.xyz * view.x + params.up.xyz * view.y + params.forward.xyz * view.z);
      acc += raymarch(origin, dir, params.sunDir.xyz);
    }
  }
  acc *= step * step;
  textureStore(outTex, gid.xy, clamp(acc, vec4f(0.0), vec4f(1.0)));
}
