// Port of terrain/terrain.cpp (Terrain::initHeightmap, initGroundmap, initSurfacemap) and
// utils/noise.cpp from the weather repository, via web/src/weather.ts. See the S_* fields in
// dcgrid_common.wgsl.
#include "weather.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
// M_PI is not standard (MSVC leaves it out)
constexpr double PI = 3.14159265358979323846;
constexpr int S_HEIGHT = 0;
constexpr int S_GRADX = 1;
constexpr int S_GRADZ = 2;
constexpr int S_GHEAT = 3;
constexpr int S_GHUM = 4;
constexpr int S_T = 5;
constexpr int S_HUM = 6;
constexpr int S_FUEL = 8;

/** Value noise with cosine interpolation (utils/noise.cpp), with wrapping integer arithmetic. */
class Noise {
 public:
  Noise(int d, int octaves, double frequency, double persistence)
      : d_(d), octaves_(octaves), frequency_(frequency), persistence_(persistence) {}

  double perlin2d(double x, double y) const {
    double total = 0;
    for (int i = 0; i < octaves_; i++) {
      double frequency = std::pow(2.0, i) * frequency_;
      total += interpolate2d(x * frequency, y * frequency) * std::pow(persistence_, i);
    }
    return total;
  }

 private:
  static double noise1d(int32_t xIn) {
    uint32_t x = uint32_t(xIn);
    x = (x << 13) ^ x;
    uint32_t t = x * x;
    t = t * 15731u + 789221u;
    t = x * t + 1376312589u;
    return 1 - double(t & 0x7fffffffu) / 1073741824.0;
  }
  double noise2d(int32_t x, int32_t y) const { return noise1d(int32_t(uint32_t(x) + uint32_t(y) * uint32_t(d_))); }
  double smoothed2d(int32_t x, int32_t y) const {
    double corners = (noise2d(x - 1, y - 1) + noise2d(x + 1, y - 1) + noise2d(x - 1, y + 1) + noise2d(x + 1, y + 1)) / 16;
    double sides = (noise2d(x - 1, y) + noise2d(x + 1, y) + noise2d(x, y - 1) + noise2d(x, y + 1)) / 8;
    return corners + sides + noise2d(x, y) / 4;
  }
  static double cosine(double a, double b, double x) {
    double f = (1 - std::cos(x * PI)) / 2;
    return a * (1 - f) + b * f;
  }
  double interpolate2d(double x, double y) const {
    int32_t ix = int32_t(std::trunc(x));
    int32_t iy = int32_t(std::trunc(y));
    double fx = x - ix;
    double fy = y - iy;
    double i1 = cosine(smoothed2d(ix, iy), smoothed2d(ix + 1, iy), fx);
    double i2 = cosine(smoothed2d(ix, iy + 1), smoothed2d(ix + 1, iy + 1), fx);
    return cosine(i1, i2, fy);
  }

  int d_;
  int octaves_;
  double frequency_;
  double persistence_;
};
}  // namespace

int mipmapCells2d(int w, int h) {
  int n = 0;
  for (int s = 1; w % s == 0 && h % s == 0; s *= 2) n += (w * h) / (s * s);
  return n;
}

TerrainMaps resampleTerrain(const DCGridTerrainMap& map, int gx, int gz) {
  const uint32_t nx = map.size[0], nz = map.size[1];
  // Bilinear at the column centers; sample 0 at the footprint's edge, n - 1 at the far edge
  auto resample = [&](const float* src) {
    std::vector<float> out;
    if (!src) return out;
    out.resize(size_t(gx) * gz);
    for (int z = 0; z < gz; z++)
      for (int x = 0; x < gx; x++) {
        const double u = (x + .5) / gx * (nx - 1), v = (z + .5) / gz * (nz - 1);
        const uint32_t x0 = std::min(uint32_t(u), nx - 2), z0 = std::min(uint32_t(v), nz - 2);
        const double fu = u - x0, fv = v - z0;
        auto at = [&](uint32_t i, uint32_t k) { return double(src[size_t(k) * nx + i]); };
        const double a = at(x0, z0) * (1 - fu) + at(x0 + 1, z0) * fu;
        const double b = at(x0, z0 + 1) * (1 - fu) + at(x0 + 1, z0 + 1) * fu;
        out[size_t(z) * gx + x] = float(a * (1 - fv) + b * fv);
      }
    return out;
  };
  return {resample(map.height), resample(map.fuel), resample(map.humidity), resample(map.heat)};
}

std::vector<float> buildSurface(const DCGridWeatherDesc& w, int gx, int gz, float cellSize, const TerrainMaps* custom) {
  // The mountains' noise is laid out in cells of a 128-cell 10 km grid (78 m): fixed in meters
  const int d = int(std::lround(10000 / cellSize));
  const int mip = mipmapCells2d(gx, gz);
  std::vector<float> data(size_t(S_FIELDS) * mip);
  auto field = [&](int f) { return data.data() + size_t(f) * mip; };
  const double f128 = 128.0 / d;  // cells at d = 128 per cell
  const double rdx128 = 128.0 / 10000;
  const bool mountain = w.terrain == DCGRID_TERRAIN_MOUNTAIN;

  // Height map [m]
  float* height = field(S_HEIGHT);
  if (custom) {
    std::copy(custom->height.begin(), custom->height.end(), height);
  } else if (!mountain) {
    for (int z = 0; z < gz; z++)
      // Rising by a fifth of the domain's width (2 km over 10 km)
      for (int x = 0; x < gx; x++) height[z * gx + x] = float(0.1 * gx * cellSize * (1 - std::cos((x * 3.14) / gx)));
  } else {
    const double w128 = gx * f128;
    const double h128 = gz * f128;
    Noise noise(int(std::trunc(w128 * 0.5)), 8, 0.5 * rdx128, 0.5);
    for (int z = 0; z < gz; z++)
      for (int x = 0; x < gx; x++) {
        double n = noise.perlin2d(x * f128 + 7 * w128, z * f128 + h128);
        height[z * gx + x] = float(32000 * std::pow(n, 4));
      }
  }

  // Gradient [m / cell]
  float* gradX = field(S_GRADX);
  float* gradZ = field(S_GRADZ);
  for (int z = 0; z < gz; z++)
    for (int x = 0; x < gx; x++) {
      int xl = std::max(0, x - 1), xr = std::min(x + 1, gx - 1);
      int zb = std::max(0, z - 1), zt = std::min(z + 1, gz - 1);
      gradX[z * gx + x] = (height[z * gx + xr] - height[z * gx + xl]) / float(xr - xl);
      gradZ[z * gx + x] = (height[zt * gx + x] - height[zb * gx + x]) / float(zt - zb);
    }

  // Ground map
  float* groundHeat = field(S_GHEAT);
  float* groundHumidity = field(S_GHUM);
  float* fuel = field(S_FUEL);
  for (int i = 0; i < gx * gz; i++) {
    groundHeat[i] = w.emitHeat;
    groundHumidity[i] = w.emitRelativeHumidity;
    fuel[i] = 1;
    if (custom) {
      if (!custom->heat.empty()) groundHeat[i] *= custom->heat[i];
      if (!custom->humidity.empty()) groundHumidity[i] *= custom->humidity[i];
      if (!custom->fuel.empty()) fuel[i] *= custom->fuel[i];
    } else if (mountain) {
      // Less humidity and vegetation on steep slopes and high up (gradient per d = 128 cell)
      double g = (std::abs(gradX[i]) + std::abs(gradZ[i])) / f128;
      double k = std::max(0.0, 1 - 0.636 * std::atan(2e-2 * g) - 5e-8 * double(height[i]) * height[i]);
      groundHumidity[i] *= float(k);
      fuel[i] *= float(k);
    }
  }

  // Surface map
  float* temperature = field(S_T);
  float* humidity = field(S_HUM);
  for (int z = 0; z < gz; z++)
    for (int x = 0; x < gx; x++) {
      int i = z * gx + x;
      temperature[i] = 273.15f - 0.0065f * height[i] + w.emitHeat * groundHeat[i];
      humidity[i] = w.emitRelativeHumidity * groundHumidity[i];
      if (w.ignite) {
        // Ignition on the lower slope of the hill, an ellipse of a fixed share of the domain
        const double r128 = 128.0 / gx;
        double dx = ((x + 0.5) * r128 - 0.25 * gx * r128) * 2;
        double dz = (z + 0.5) * r128 - 0.5 * gz * r128;
        if (dx * dx + dz * dz <= 64) temperature[i] = 273.15f + 200;
      }
    }

  // Mip levels for the fields that are looked up per grid level
  for (int f : {S_HEIGHT, S_GHEAT, S_T, S_HUM}) {
    size_t src = size_t(f) * mip;
    size_t dst = src + size_t(gx) * gz;
    for (int s = 2; gx % s == 0 && gz % s == 0; s *= 2) {
      int w2 = gx / s, h2 = gz / s, wSrc = 2 * w2;
      for (int z = 0; z < h2; z++)
        for (int x = 0; x < w2; x++) {
          size_t a = src + size_t(2 * z) * wSrc + 2 * x;
          data[dst + z * w2 + x] = 0.25f * (data[a] + data[a + 1] + data[a + wSrc] + data[a + wSrc + 1]);
        }
      src += size_t(wSrc) * 2 * h2;
      dst += size_t(w2) * h2;
    }
  }
  return data;
}
