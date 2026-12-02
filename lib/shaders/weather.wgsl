// Port of the weather code removed from DCGrid in commit e0fbd1c of the weather repository:
// weather.cu/.cuh, dcgrid_weather.cu, structures/surface_cell.cu and terrain/terrain.cu.
// Snow and graupel are left out: all their rates are zero in the original parameters.

// Physical constants (namespace Weather)
// Gas constant (J/(mol K)); the original code had 8.134
const R_GAS: f32 = 8.314;
const GRAVITY: f32 = 9.81;
const M_W: f32 = 18.02e-3;
const M_AIR: f32 = 28.96e-3;
const RD: f32 = R_GAS / M_AIR;
// Latent heats (J/kg) of vaporization, sublimation and fusion; the original code used 438e3 for all three
const LATENT_VAPORIZATION: f32 = 2.501e6;
const LATENT_SUBLIMATION: f32 = 2.834e6;
const LATENT_FUSION: f32 = 3.34e5;
const GAMMA_L: f32 = 1.4;
const GAMMA_V: f32 = 1.33;

// SimParams::defaultParams values that the scenes do not change
const LAPSE_RATE: f32 = 6.5e-3;
const T0: f32 = 273.15;
const P0: f32 = 101.325e3;
const Z1: f32 = 10000.0;
const Z1_POW: f32 = .5;
const RADIATIVE_COOLING: f32 = 1e-7;
const FIRE_GRADIENT_START: f32 = 323.15;
const FIRE_GRADIENT_END: f32 = 523.15;
const FUEL_MAX_T: f32 = 723.15;
const SURFACE_DIFFUSION_HEIGHT: f32 = 18.0;
const SURFACE_T_ADVECTION: f32 = 5.0;
const SURFACE_WATER_ADVECTION: f32 = -1.0;
const SURFACE_T_DIFFUSION: f32 = 163.062912;
const SURFACE_WATER_DIFFUSION: f32 = 40.0;
const SUBSURFACE_WATER_DIFFUSION: f32 = 40.0;
const BASE_T_DIFFUSION: f32 = 350.0;
const BASE_VAPOR_DIFFUSION: f32 = 1.0;
const SURFACE_FLUID_VAPOR_DIFFUSION: f32 = 1e-3;
const FUEL_MASS_LOSS_RATE: f32 = .019259;
const FUEL_MASS_RATE: f32 = .562963;
const FUEL_CALORIFIC_VALUE: f32 = 18777.775391;
const FUEL_HEAT_TRANSFER_WET: f32 = 3e-4;
const FUEL_HEAT_TRANSFER_DRY: f32 = 1.5e-4;
// Smoke yield: particulate mass per burned fuel mass (measured emission factors for grass and
// savanna fires are about 0.5-1%)
const MASS_TO_ASH_RATE: f32 = .005;
// Bulk transfer velocity (m/s) of heat and vapor between the ground and the air: a flux of
// rho c_p u (T_ground - T_air), about 240 W/m² over ground 4 K warmer than the air
const SURFACE_EXCHANGE_VELOCITY: f32 = .05;
// A fire heats the air by the heat its fuel releases (J/kg; FUEL_CALORIFIC_VALUE is the same in
// kJ/kg), of which about 70% is carried off by the hot gases and the rest radiated: about 250 kW/m²
// where fuel burns at FUEL_MASS_LOSS_RATE
const COMBUSTION_HEAT: f32 = 18.78e6;
const CONVECTIVE_FRACTION: f32 = .7;
// Heat capacity of air at constant pressure, J/(kg K)
const CP_AIR: f32 = 1005.0;
const HEAT_TO_TEMPERATURE: f32 = .888889;
const RAIN_TERMINAL_VELOCITY: f32 = 10.0;
const RAIN_ALPHA_AUTOCONVERSION: f32 = .4;
const RAIN_ALPHA_ACCRETION: f32 = .05;

fn windVelocity() -> vec2f { return params.wind; }
fn emitHeat() -> f32 { return params.emitHeat; }
fn emitRelativeHumidity() -> f32 { return params.emitRelativeHumidity; }

fn calcXi(q: f32) -> f32 { return q / (q + 1.0); }
fn calcXiAbs(q: f32) -> f32 { return q / (abs(q) + 1.0); }

// T: absolute temperature [K], p: [Pa]
fn qvs(T: f32, p: f32) -> f32 { return 380.16 / p * exp(17.67 * (T - 273.15) / (T - 29.65)); }
fn qvi(T: f32, p: f32) -> f32 { return 380.16 / p * exp(24.46 * (T - 273.15) / (T - .53)); }

fn airMass(xv: f32) -> f32 { return xv * M_W + (1.0 - xv) * M_AIR; }

fn ISAp(altitude: f32) -> f32 {
  return P0 * pow(max(1.0 - altitude * LAPSE_RATE / T0, 1e-3), GRAVITY / (LAPSE_RATE * RD));
}

// initial absolute temperature at an altitude [K]
fn ISAT(altitude: f32) -> f32 {
  let gamma1 = -pow(LAPSE_RATE, Z1_POW);
  if (altitude <= Z1) { return T0 - LAPSE_RATE * altitude; }
  return T0 - LAPSE_RATE * Z1 - gamma1 * (altitude - Z1);
}

fn gammaThermal(xv: f32) -> f32 {
  let yv = xv * M_W / airMass(xv);
  return yv * GAMMA_V + max(1.0 - yv, 0.0) * GAMMA_L;
}

fn exner(p: f32, qv: f32) -> f32 {
  let g = gammaThermal(calcXi(qv));
  return pow(p / P0, (g - 1.0) / g);
}

fn absoluteTemperature(potential: f32, altitude: f32, vapor: f32) -> f32 {
  return potential * exner(ISAp(altitude), vapor);
}

fn potentialTemperature(absolute: f32, altitude: f32, vapor: f32) -> f32 {
  return absolute / exner(ISAp(altitude), vapor);
}

fn defaultTemperature(altitude: f32) -> f32 { return potentialTemperature(ISAT(altitude), altitude, 0.0); }

// The ambient air's vapor: relative humidity emitRelativeHumidity up to AMBIENT_HUMIDITY_HEIGHT
// (about the lower troposphere's), falling off over 1.5 km above, at the ambient temperature. The
// air starts with it and brings it in through open faces (it started dry, so clouds formed only
// from vapor the ground had added)
const AMBIENT_HUMIDITY_HEIGHT: f32 = 3000.0;
fn defaultVapor(altitude: f32) -> f32 {
  let rh = emitRelativeHumidity() * exp(-max(0.0, altitude - AMBIENT_HUMIDITY_HEIGHT) / 1500.0);
  return rh * qvs(ISAT(altitude), ISAp(altitude));
}

fn defaultQuantity(field: u32, altitude: f32) -> f32 {
  if (field == W_T) { return defaultTemperature(altitude); }
  if (field == W_VAPOR) { return defaultVapor(altitude); }
  return 0.0;
}

fn calcRadiativeCooling(thermal: f32, ambient: f32) -> f32 {
  let dT = thermal - ambient;
  let dT2 = dT * dT;
  let s = -dT / (abs(dT) + 1e-4);
  return s * min(dT2 * dT2 * RADIATIVE_COOLING, abs(dT));
}

fn calcBuoyancy(temperature: f32, vapor: f32, cloud: f32, altitude: f32) -> f32 {
  let airTemperature = potentialTemperature(ISAT(altitude), altitude, vapor);
  let mTh = airMass(calcXi(vapor));
  return GRAVITY * ((M_AIR / mTh * temperature / airTemperature - 1.0) - cloud);
}

// Timestep independent diffusion
fn calcDiffusionAlpha(strength: f32) -> f32 { return 1.0 - exp(-strength * params.dt); }

// The share of the ground's fluxes a cell receives: its part of a layer that falls off as
// exp(-height / SURFACE_DIFFUSION_HEIGHT) above the ground (the shares of a column add up to 1)
fn surfaceLayerShare(x: i32, y: i32, z: i32, scale: i32) -> f32 {
  let h = sGet(S_HEIGHT, mip2Idx(x, z, scale));
  let dy = f32(y * scale) * params.dx - h;
  return exp(-max(0.0, dy) / SURFACE_DIFFUSION_HEIGHT) - exp(-max(0.0, dy + f32(scale) * params.dx) / SURFACE_DIFFUSION_HEIGHT);
}

fn cellAltitude(c: Cell) -> f32 { return (f32(c.pos.y) + .5) * f32(1 << c.level) * params.dx; }

// ---------------------------------------------------------------- fluid kernels

@compute @workgroup_size(64)
fn apply_emission(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCell(wid, nwg, lid);
  if (!c.valid) { return; }
  let scale = 1 << c.level;
  let p = c.pos;
  if (isOutside(p.x, p.y, p.z, scale)) { return; }

  let m = mip2Idx(p.x, p.z, scale);
  let share = surfaceLayerShare(p.x, p.y, p.z, scale);
  if (share <= 0.0) { return; }
  let altitude = cellAltitude(c);
  let ground = sGet(S_HEIGHT, m);
  let i = c.cellIndex;
  let vapor = wGet(W_VAPOR, i);
  // Fluxes into the cell spread over its height: heat and vapor by the bulk transfer law, which
  // relaxes the cell towards the ground's values at the rate u × share / height (integrated exactly
  // over the step), so a fine and a coarse grid get the same heat per square meter and second
  let height = f32(scale) * params.dx;
  let relax = 1.0 - exp(-SURFACE_EXCHANGE_VELOCITY * share / height * params.dt);
  // The ground's own warmth (not the fire's, which comes from its combustion heat below), as the
  // potential temperature the air holds
  let warmGround = ISAT(ground) + emitHeat() * sGet(S_GHEAT, m);
  var temperature = wGet(W_T, i) + (potentialTemperature(warmGround, ground, vapor) - wGet(W_T, i)) * relax;
  let q_vs = qvs(ISAT(altitude) + emitHeat() * sGet(S_GHEAT, m), ISAp(altitude));
  wSet(W_VAPOR, i, vapor + (sGet(S_HUM, m) * q_vs - vapor) * relax);
  // The fuel this step burned per square meter (S_ASH: its smoke, kg per finest surface cell)
  let burned = sGet(S_ASH, m) / MASS_TO_ASH_RATE / (params.dx * params.dx);
  // Its convective heat, spread over the layer like the other fluxes, in the air's density
  let density = ISAp(altitude) / (RD * ISAT(altitude));
  temperature += CONVECTIVE_FRACTION * COMBUSTION_HEAT * burned * share / (density * CP_AIR * height);
  wSet(W_T, i, temperature);
  // Smoke as a concentration in kg/m³
  wSet(W_ASH, i, wGet(W_ASH, i) + burned * MASS_TO_ASH_RATE * share / height);
}

@compute @workgroup_size(64)
fn apply_buoyancy(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCell(wid, nwg, lid);
  if (!c.valid) { return; }
  let i = c.cellIndex;
  var v = velocityAt(i);
  v.y += params.dt * calcBuoyancy(wGet(W_T, i), wGet(W_VAPOR, i), wGet(W_CLOUD, i), cellAltitude(c));
  setVelocity(i, v);
}

fn quantityBndCond(q: f32, field: u32, p: vec3i, scale: i32) -> f32 {
  if (isOutside(p.x, p.y, p.z, scale)) { return defaultQuantity(field, (f32(p.y) + .5) * f32(scale) * params.dx); }
  return q;
}

// args.a = first field, args.b = number of fields (at most 3); results go to the temporary buffer
@compute @workgroup_size(64)
fn advect_quantities(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCell(wid, nwg, lid);
  if (!c.valid) { return; }
  let first = args.a;
  let count = args.b;
  if (childIndex(c.subblockIndex) != NOT_FOUND) {
    for (var f = 0u; f < count; f++) { cellData[params.TEMP + f * params.NC + c.cellIndex] = 0.0; }
    return;
  }
  let scale = f32(1 << c.level);
  let back = (vec3f(c.pos) + .5) * scale - velocityAt(c.cellIndex) * params.dt * params.rdx;
  let s = initSample(back);
  for (var f = 0u; f < count; f++) {
    let field = first + f;
    var q = 0.0;
    if (s.wAcc < 1e-6) {
      q = defaultQuantity(field, back.y * params.dx);
    } else {
      for (var k = 0u; k < 8u; k++) {
        q += quantityBndCond(wGet(field, s.i[k]), field, s.x0.xyz + cornerOffset(k), s.scale) * s.w[k];
      }
    }
    cellData[params.TEMP + f * params.NC + c.cellIndex] = q;
  }
}

// Rain falls with its terminal velocity
@compute @workgroup_size(64)
fn calc_precipitation_transport(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCell(wid, nwg, lid);
  if (!c.valid) { return; }
  let scale = 1 << c.level;
  let alpha = min(RAIN_TERMINAL_VELOCITY * params.dt * params.rdx / f32(scale), 1.0);
  let rain = wGet(W_RAIN, c.cellIndex);
  var delta = -rain;
  if (c.pos.y * scale < params.gy - 1) { delta = wGet(W_RAIN, neighbor(c, AW)) - rain; }
  cellData[params.TEMP + c.cellIndex] = delta * alpha;
}

@compute @workgroup_size(64)
fn apply_precipitation_transport(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCell(wid, nwg, lid);
  if (!c.valid) { return; }
  wSet(W_RAIN, c.cellIndex, wGet(W_RAIN, c.cellIndex) + cellData[params.TEMP + c.cellIndex]);
}

// applyStateTransitions (warm, ice-only and Bergeron zones, rain autoconversion and accretion)
@compute @workgroup_size(64)
fn apply_state_transitions(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let c = useCell(wid, nwg, lid);
  if (!c.valid) { return; }
  let i = c.cellIndex;
  let altitude = cellAltitude(c);
  var temperature = wGet(W_T, i);
  var vapor = wGet(W_VAPOR, i);
  var cloud = wGet(W_CLOUD, i);
  var ice = wGet(W_ICE, i);
  var rain = wGet(W_RAIN, i);

  let tThermal = absoluteTemperature(temperature, altitude, vapor);
  let tAir = ISAT(altitude);
  let p = ISAp(altitude);
  let q_vi = qvi(tThermal, p);
  let q_vs = qvs(tThermal, p);

  var totalVaporized = 0.0;
  var totalMelted = 0.0;
  var totalSublimated = 0.0;

  if (tThermal >= 273.15) {
    // Warm only: cold cloud melts, vapor condenses into warm cloud
    cloud += ice;
    ice = 0.0;
    let dqv = min(q_vs - vapor, cloud);
    vapor += dqv;
    cloud -= dqv;
    totalVaporized += dqv;
  } else if (tThermal <= 233.15) {
    // Ice only: warm cloud freezes
    ice += cloud;
    cloud = 0.0;
    let dqvI = min(q_vi - vapor, ice);
    vapor += dqvI;
    ice -= dqvI;
    totalSublimated += dqvI;
  } else if (cloud > 0.0) {
    // Bergeron zone with an existing warm cloud
    let dqv = min(q_vs - vapor, cloud);
    vapor += dqv;
    cloud -= dqv;
    totalVaporized += dqv;
    let f = ((tThermal - 273.15) + 40.0) / 40.0;
    let dBerger = cloud * (1.0 - f);
    cloud -= dBerger;
    ice += dBerger;
    totalMelted -= dBerger;
  } else {
    // Vapor deposits into cold cloud
    let dqvI = min(q_vi - vapor, ice);
    vapor += dqvI;
    ice -= dqvI;
    totalSublimated += dqvI;
  }

  // Autoconversion of raindrops from cloud and accretion by falling drops
  let aw = RAIN_ALPHA_AUTOCONVERSION * max(cloud - .001, 0.0);
  let kw = RAIN_ALPHA_ACCRETION * cloud * rain;

  vapor = max(vapor, 0.0);
  cloud = max(cloud - aw - kw, 0.0);
  ice = max(ice, 0.0);
  rain = max(rain + aw + kw, 0.0);

  let xv = calcXi(vapor);
  let gTh = gammaThermal(xv);
  let cpTh = gTh * R_GAS / (airMass(xv) * (gTh - 1.0));
  temperature -= (LATENT_VAPORIZATION * calcXiAbs(totalVaporized) + LATENT_SUBLIMATION * calcXiAbs(totalSublimated) +
                  LATENT_FUSION * calcXiAbs(totalMelted)) / cpTh;
  temperature += calcRadiativeCooling(tThermal, tAir);

  wSet(W_T, i, temperature);
  wSet(W_VAPOR, i, vapor);
  wSet(W_CLOUD, i, cloud);
  wSet(W_ICE, i, ice);
  wSet(W_RAIN, i, rain);
}

// ---------------------------------------------------------------- surface kernels (gx × gz)

fn surfaceCoords(gid: vec3u) -> vec2i { return vec2i(i32(gid.x), i32(gid.y)); }
fn inSurface(p: vec2i) -> bool { return p.x < params.gx && p.y < params.gz; }

// k_dcgrid_map_slice_to_buffer, as a gather: the fluid cells just above the terrain, weighted by
// their overlap with the surface diffusion layer
@compute @workgroup_size(8, 8)
fn gather_slice(@builtin(global_invocation_id) gid: vec3u) {
  let q = surfaceCoords(gid);
  if (!inSurface(q)) { return; }
  let idx = idx2(q.x, q.y);
  let h = sGet(S_HEIGHT, idx);
  var y = clamp(i32(floor(h * params.rdx)), 0, params.gy - 1);
  var acc = array<f32, 5>(0.0, 0.0, 0.0, 0.0, 0.0);
  for (var it = 0; it < 32 && y < params.gy; it++) {
    let r = getBlockIndexDeep(vec3i(q.x, y, q.y), 0u);
    if (r.index == NOT_FOUND) { break; }
    let s = 1 << r.level;
    let cell = BV * r.index + localCellIndex(r.pos % BW);
    let bottom = r.pos.y * s;
    let dy = f32(bottom) * params.dx - h;
    let eBottom = exp(-max(0.0, dy) / SURFACE_DIFFUSION_HEIGHT);
    let w = eBottom - exp(-max(0.0, dy + f32(s) * params.dx) / SURFACE_DIFFUSION_HEIGHT);
    if (w > 1e-4) {
      acc[0] += w * wGet(W_T, cell);
      acc[1] += w * wGet(W_VAPOR, cell);
      acc[2] += w * wGet(W_CLOUD, cell);
      acc[3] += w * wGet(W_ICE, cell);
      acc[4] += w * wGet(W_RAIN, cell);
    }
    if (eBottom < 1e-4) { break; }
    y = bottom + s;
  }
  sSet(SL_T, idx, acc[0]);
  sSet(SL_VAPOR, idx, acc[1]);
  sSet(SL_CLOUD, idx, acc[2]);
  sSet(SL_ICE, idx, acc[3]);
  sSet(SL_RAIN, idx, acc[4]);
}

fn sampleSurface(f: u32, p: vec2f) -> f32 {
  let xl = clamp(i32(p.x), 0, params.gx - 1);
  let xr = min(xl + 1, params.gx - 1);
  let zt = clamp(i32(p.y), 0, params.gz - 1);
  let zb = min(zt + 1, params.gz - 1);
  let dx = clamp(p.x - f32(xl), 0.0, 1.0);
  let dz = clamp(p.y - f32(zt), 0.0, 1.0);
  let c0 = mix(sGet(f, idx2(xl, zt)), sGet(f, idx2(xr, zt)), dx);
  let c1 = mix(sGet(f, idx2(xl, zb)), sGet(f, idx2(xr, zb)), dx);
  return mix(c0, c1, dz);
}

// k_terrain_advect_temperature and k_terrain_advect_water
@compute @workgroup_size(8, 8)
fn surface_advect(@builtin(global_invocation_id) gid: vec3u) {
  let q = surfaceCoords(gid);
  if (!inSurface(q)) { return; }
  let idx = idx2(q.x, q.y);
  let gradient = vec2f(sGet(S_GRADX, idx), sGet(S_GRADZ, idx)) * params.rdx;
  let pos = vec2f(q);
  let tVelocity = SURFACE_T_ADVECTION * gradient + windVelocity();
  sSet(S_TT, idx, sampleSurface(S_T, pos - tVelocity * params.dt * params.rdx));
  let wBack = pos - SURFACE_WATER_ADVECTION * gradient * params.dt * params.rdx;
  sSet(S_TW, idx, sampleSurface(S_WATER, wBack));
  sSet(S_TSW, idx, sampleSurface(S_SUBWATER, wBack));
}

@compute @workgroup_size(8, 8)
fn surface_flush(@builtin(global_invocation_id) gid: vec3u) {
  let q = surfaceCoords(gid);
  if (!inSurface(q)) { return; }
  let idx = idx2(q.x, q.y);
  sSet(S_T, idx, sGet(S_TT, idx));
  sSet(S_WATER, idx, sGet(S_TW, idx));
  sSet(S_SUBWATER, idx, sGet(S_TSW, idx));
}

fn diffusionQuantities(idx: u32) -> vec3f { return vec3f(sGet(S_T, idx), sGet(S_WATER, idx), sGet(S_SUBWATER, idx)); }

// k_terrain_diffuse
@compute @workgroup_size(8, 8)
fn surface_diffuse(@builtin(global_invocation_id) gid: vec3u) {
  let q = surfaceCoords(gid);
  if (!inSurface(q)) { return; }
  let x = q.x;
  let z = q.y;
  let idx = idx2(x, z);
  let base = vec3f(ISAT(sGet(S_HEIGHT, idx)) + sGet(S_GHEAT, idx), 0.0, 0.0);
  let v = diffusionQuantities(idx);
  let vb = select(base, diffusionQuantities(idx2(x, z - 1)), z > 0);
  let vf = select(base, diffusionQuantities(idx2(x, z + 1)), z < params.gz - 1);
  let vl = select(base, diffusionQuantities(idx2(x - 1, z)), x > 0);
  let vr = select(base, diffusionQuantities(idx2(x + 1, z)), x < params.gx - 1);
  let lapl = (vl + vr + vb + vf) / 4.0 - v;
  let r2 = params.rdx * params.rdx;
  let alpha = vec3f(
    calcDiffusionAlpha(SURFACE_T_DIFFUSION * r2),
    calcDiffusionAlpha(SURFACE_WATER_DIFFUSION * r2),
    calcDiffusionAlpha(SUBSURFACE_WATER_DIFFUSION * r2));
  let t = v + lapl * alpha;
  sSet(S_TT, idx, t.x);
  sSet(S_TW, idx, t.y);
  sSet(S_TSW, idx, t.z);
}

// k_terrain_apply_state_transitions: pyrolysis, exchange with the ground and the air, rain
@compute @workgroup_size(8, 8)
fn surface_state(@builtin(global_invocation_id) gid: vec3u) {
  let q = surfaceCoords(gid);
  if (!inSurface(q)) { return; }
  let idx = idx2(q.x, q.y);
  let altitude = sGet(S_HEIGHT, idx);
  var temperature = sGet(S_T, idx);
  var humidity = sGet(S_HUM, idx);
  var fuel = sGet(S_FUEL, idx);
  var ash = 0.0;

  // Pyrolysis
  let area = params.dx * params.dx;
  let maxFuelMass = area * FUEL_MASS_RATE;
  if (temperature >= FUEL_IGNITION_T && fuel > 1e-6) {
    let fuelMass = fuel * maxFuelMass;
    let reactionRate = FUEL_MASS_LOSS_RATE * smoothstep(FUEL_IGNITION_T, FUEL_MAX_T, temperature);
    let massLoss = min(params.dt * reactionRate * area, fuelMass);
    fuel = max(0.0, (fuelMass - massLoss) / maxFuelMass);
    ash += massLoss * MASS_TO_ASH_RATE;
    temperature += HEAT_TO_TEMPERATURE * FUEL_CALORIFIC_VALUE * massLoss / area;
    humidity -= humidity * massLoss / maxFuelMass;
  }

  // Diffuse with the ground
  let heatTransfer = mix(FUEL_HEAT_TRANSFER_DRY, FUEL_HEAT_TRANSFER_WET, humidity);
  let groundTemperature = ISAT(altitude) + emitHeat() * sGet(S_GHEAT, idx);
  let groundHumidity = emitRelativeHumidity() * sGet(S_GHUM, idx);
  temperature += (groundTemperature - temperature) * calcDiffusionAlpha(BASE_T_DIFFUSION * heatTransfer);
  humidity += (groundHumidity - humidity) * calcDiffusionAlpha(BASE_VAPOR_DIFFUSION);

  // Diffuse with the air above
  let vapor = sGet(SL_VAPOR, idx);
  let fluidTemperature = absoluteTemperature(sGet(SL_T, idx), altitude, vapor);
  let fluidHumidity = clamp(vapor / qvs(fluidTemperature, ISAp(altitude)), 0.0, 1.0);
  let fuelHeatTransfer = mix(FUEL_HEAT_TRANSFER_DRY, FUEL_HEAT_TRANSFER_WET, humidity);
  temperature += (fluidTemperature - temperature) * calcDiffusionAlpha(fuelHeatTransfer);
  humidity += (fluidHumidity - humidity) * calcDiffusionAlpha(SURFACE_FLUID_VAPOR_DIFFUSION);

  // Water conservation: rain lands on the surface
  sSet(S_WATER, idx, max(0.0, sGet(S_WATER, idx) + sGet(SL_RAIN, idx)));

  sSet(S_T, idx, temperature);
  sSet(S_HUM, idx, max(0.0, humidity));
  sSet(S_FUEL, idx, fuel);
  sSet(S_ASH, idx, ash);
}

// Average the dynamic surface fields into mip level args.a (MipmappedTex::generateMipmap)
@compute @workgroup_size(8, 8)
fn surface_mip(@builtin(global_invocation_id) gid: vec3u) {
  let level = args.a;
  let scale = 1 << level;
  let x = i32(gid.x);
  let z = i32(gid.y);
  if (x >= params.gx / scale || z >= params.gz / scale) { return; }
  let dst = mip2Idx(x, z, scale);
  let c = scale / 2;
  let i00 = mip2Idx(2 * x, 2 * z, c);
  let i10 = mip2Idx(2 * x + 1, 2 * z, c);
  let i01 = mip2Idx(2 * x, 2 * z + 1, c);
  let i11 = mip2Idx(2 * x + 1, 2 * z + 1, c);
  for (var f = S_T; f <= S_ASH; f++) {
    sSet(f, dst, .25 * (sGet(f, i00) + sGet(f, i10) + sGet(f, i01) + sGet(f, i11)));
  }
}
