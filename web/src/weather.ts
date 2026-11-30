// Port of terrain/terrain.cpp (Terrain::initHeightmap, initGroundmap, initSurfacemap) and
// utils/noise.cpp from the weather repository. Builds the initial surface buffer (see the S_*
// fields in dcgrid_common.wgsl).
import type { WeatherSettings } from "./params";

export const S_FIELDS = 19;
const S_HEIGHT = 0;
const S_GRADX = 1;
const S_GRADZ = 2;
const S_GHEAT = 3;
const S_GHUM = 4;
const S_T = 5;
const S_HUM = 6;
const S_FUEL = 8;

export function mipmapCells2d(w: number, h: number) {
  let n = 0;
  for (let s = 1; w % s === 0 && h % s === 0; s *= 2) n += (w * h) / (s * s);
  return n;
}

/** Value noise with cosine interpolation (utils/noise.cpp), with C integer overflow semantics. */
class Noise {
  constructor(
    private d: number,
    private octaves: number,
    private frequency: number,
    private persistence: number,
  ) {}

  private noise1d(xIn: number) {
    let x = xIn | 0;
    x = (x << 13) ^ x;
    let t = Math.imul(x, x);
    t = (Math.imul(t, 15731) + 789221) | 0;
    t = (Math.imul(x, t) + 1376312589) | 0;
    return 1 - (t & 0x7fffffff) / 1073741824;
  }

  private noise2d(x: number, y: number) {
    return this.noise1d(x + Math.imul(y, this.d));
  }

  private smoothed2d(x: number, y: number) {
    const corners = (this.noise2d(x - 1, y - 1) + this.noise2d(x + 1, y - 1) + this.noise2d(x - 1, y + 1) + this.noise2d(x + 1, y + 1)) / 16;
    const sides = (this.noise2d(x - 1, y) + this.noise2d(x + 1, y) + this.noise2d(x, y - 1) + this.noise2d(x, y + 1)) / 8;
    return corners + sides + this.noise2d(x, y) / 4;
  }

  private cosine(a: number, b: number, x: number) {
    const f = (1 - Math.cos(x * Math.PI)) / 2;
    return a * (1 - f) + b * f;
  }

  private interpolate2d(x: number, y: number) {
    const ix = Math.trunc(x);
    const iy = Math.trunc(y);
    const fx = x - ix;
    const fy = y - iy;
    const i1 = this.cosine(this.smoothed2d(ix, iy), this.smoothed2d(ix + 1, iy), fx);
    const i2 = this.cosine(this.smoothed2d(ix, iy + 1), this.smoothed2d(ix + 1, iy + 1), fx);
    return this.cosine(i1, i2, fy);
  }

  perlin2d(x: number, y: number) {
    let total = 0;
    for (let i = 0; i < this.octaves; i++) {
      const frequency = 2 ** i * this.frequency;
      total += this.interpolate2d(x * frequency, y * frequency) * this.persistence ** i;
    }
    return total;
  }
}

/**
 * Initial surface buffer for a weather scene on a gx × gz grid with base resolution d (cells per
 * 10 km). The original scenes were defined at d = 128; positions are mapped to that resolution so
 * the terrain looks the same at every resolution.
 */
export function buildSurface(w: WeatherSettings, gx: number, gz: number, d: number): Float32Array<ArrayBuffer> {
  const mip = mipmapCells2d(gx, gz);
  const data = new Float32Array(S_FIELDS * mip);
  const field = (f: number) => data.subarray(f * mip, f * mip + gx * gz);
  const f128 = 128 / d; // cells at d = 128 per cell
  const rdx128 = 128 / 10000;

  // Height map [m]
  const height = field(S_HEIGHT);
  if (w.terrain === "hill") {
    for (let z = 0; z < gz; z++) for (let x = 0; x < gx; x++) height[z * gx + x] = 1000 * (1 - Math.cos((x * 3.14) / gx));
  } else {
    const w128 = gx * f128;
    const h128 = gz * f128;
    const noise = new Noise(Math.trunc(w128 * 0.5), 8, 0.5 * rdx128, 0.5);
    for (let z = 0; z < gz; z++)
      for (let x = 0; x < gx; x++) {
        const n = noise.perlin2d(x * f128 + 7 * w128, z * f128 + h128);
        height[z * gx + x] = 32000 * n ** 4;
      }
  }

  // Gradient [m / cell]
  const gradX = field(S_GRADX);
  const gradZ = field(S_GRADZ);
  for (let z = 0; z < gz; z++)
    for (let x = 0; x < gx; x++) {
      const xl = Math.max(0, x - 1);
      const xr = Math.min(x + 1, gx - 1);
      const zb = Math.max(0, z - 1);
      const zt = Math.min(z + 1, gz - 1);
      gradX[z * gx + x] = (height[z * gx + xr] - height[z * gx + xl]) / (xr - xl);
      gradZ[z * gx + x] = (height[zt * gx + x] - height[zb * gx + x]) / (zt - zb);
    }

  // Ground map
  const groundHeat = field(S_GHEAT);
  const groundHumidity = field(S_GHUM);
  const fuel = field(S_FUEL);
  for (let i = 0; i < gx * gz; i++) {
    groundHeat[i] = w.emitHeat;
    groundHumidity[i] = w.emitRelativeHumidity;
    fuel[i] = 1;
    if (w.terrain === "mountain") {
      // Less humidity and vegetation on steep slopes and high up (gradient per d = 128 cell)
      const g = (Math.abs(gradX[i]) + Math.abs(gradZ[i])) / f128;
      const k = Math.max(0, 1 - 0.636 * Math.atan(2e-2 * g) - 5e-8 * height[i] * height[i]);
      groundHumidity[i] *= k;
      fuel[i] *= k;
    }
  }

  // Surface map
  const temperature = field(S_T);
  const humidity = field(S_HUM);
  for (let z = 0; z < gz; z++)
    for (let x = 0; x < gx; x++) {
      const i = z * gx + x;
      temperature[i] = 273.15 - 0.0065 * height[i] + w.emitHeat * groundHeat[i];
      humidity[i] = w.emitRelativeHumidity * groundHumidity[i];
      if (w.ignite) {
        // Ignition on the lower slope of the hill
        const dx = ((x + 0.5) * f128 - 0.25 * gx * f128) * 4;
        const dz = (z + 0.5) * f128 - 0.5 * gz * f128;
        if (dx * dx + dz * dz <= 64) temperature[i] = 273.15 + 200;
      }
    }

  // Mip levels for the fields that are looked up per grid level
  for (const f of [S_HEIGHT, S_GHEAT, S_T, S_HUM]) {
    let src = f * mip;
    let dst = src + gx * gz;
    for (let s = 2; gx % s === 0 && gz % s === 0; s *= 2) {
      const w2 = gx / s;
      const h2 = gz / s;
      const wSrc = 2 * w2;
      for (let z = 0; z < h2; z++)
        for (let x = 0; x < w2; x++) {
          const a = src + 2 * z * wSrc + 2 * x;
          data[dst + z * w2 + x] = 0.25 * (data[a] + data[a + 1] + data[a + wSrc] + data[a + wSrc + 1]);
        }
      src += wSrc * 2 * h2;
      dst += w2 * h2;
    }
  }
  return data;
}
