#include "params.h"

#include <cstring>

namespace {
Vec3 rgb(float r, float g, float b, float d = 255) { return {r / d, g / d, b / d}; }
}  // namespace

const std::vector<Scene> SCENES = {
    {0, "Sphere obstacle", [](int d) { return std::array<int, 3>{d, 2 * d, d}; }, true, 150, {0.5f, 0.45f, 0.5f, 0.2f},
     {0, 0, 1}, std::nullopt},
    {1, "Open plume", [](int d) { return std::array<int, 3>{d, d, d}; }, false, 150, {0.5f, 0.3f, 0.5f, 0},
     {0.5f, 0.25f, 1.1f}, std::nullopt},
    {2, "Wind over hills", [](int d) { return std::array<int, 3>{2 * d, d / 2, d}; }, true, 40, {0.35f, 0.15f, 0.5f, 0},
     {0.75f, 0.45f, 0.85f}, std::nullopt},
    // Scenes::Wildfire in the weather repository
    {3, "Wildfire", [](int d) { return std::array<int, 3>{d, d, d}; }, false, 0, {0.25f, 0.15f, 0.5f, 0},
     {0.6f, 0.35f, 0.9f},
     WeatherSettings{WeatherSettings::Terrain::Hill, true, 1, {2, 0}, 10, 2, 0.1f, rgb(239, 164, 59),
                     rgb(115, 115, 118)}},
    // Scenes::Mountain in the weather repository: moist air lifted over mountains forms clouds and rain
    {4, "Clouds over mountains", [](int d) { return std::array<int, 3>{4 * d, d, d}; }, false, 0,
     {0.5f, 0.2f, 0.5f, 0}, {0.55f, 0.4f, 0.6f},
     WeatherSettings{WeatherSettings::Terrain::Mountain, false, 10, {5, 0}, 2, 4, 0.7f, rgb(255, 217, 162, 180),
                     rgb(65, 76, 100)}},
};

void setDomain(SimParams& params, const Scene& scene, int d) {
  auto [gx, gy, gz] = scene.shape(d);
  params.gx = gx;
  params.gy = gy;
  params.gz = gz;
  params.scene = scene.id;
  if (const auto& w = scene.weather) {
    params.dt = w->dt;
    params.windX = w->wind[0];
    params.windZ = w->wind[1];
    params.vortConfinement = w->vortConfinement;
    params.emitHeat = w->emitHeat;
    params.emitRelativeHumidity = w->emitRelativeHumidity;
    params.sunColor = w->sunColor;
    params.ambientColor = w->ambientColor;
  }
  params.dx = 10000.f / d;
  params.rdx = 1 / params.dx;
}

std::array<uint8_t, PARAMS_SIZE> packParams(const SimParams& p, const CameraState& cam, const GridTables* tables) {
  std::array<uint8_t, PARAMS_SIZE> buf{};
  auto put = [&](size_t o, auto x) { memcpy(buf.data() + o, &x, 4); };
  auto i32 = [&](size_t o, int32_t x) { put(o, x); };
  auto u32 = [&](size_t o, uint32_t x) { put(o, x); };
  auto f32 = [&](size_t o, float x) { put(o, x); };
  auto vec = [&](size_t o, const Vec3& v) {
    for (int i = 0; i < 3; i++) f32(o + 4 * i, v[i]);
  };

  i32(0, p.gx);
  i32(4, p.gy);
  i32(8, p.gz);
  f32(12, p.dt);
  f32(16, p.dx);
  f32(20, p.rdx);
  f32(24, p.velocityEmissionRate);
  f32(28, p.densityEmissionRate);
  f32(32, p.emissionRadius);
  u32(36, p.enableAdditionalSolids);
  u32(40, p.renderSolids);
  u32(44, p.renderShadows);
  u32(48, p.renderPrecise);
  u32(52, uint32_t(p.renderChannel));
  f32(56, float(p.aaSamples));
  f32(60, p.ambient);
  vec(64, p.backgroundColor);
  vec(80, p.floorColor);
  vec(96, p.smokeColor);
  vec(112, p.sceneColor);
  vec(128, cam.eye);
  vec(144, cam.right);
  vec(160, cam.up);
  vec(176, cam.forward);
  vec(192, cam.sunDir);
  u32(208, cam.resolution[0]);
  u32(212, cam.resolution[1]);
  f32(216, cam.fovScale);
  u32(220, uint32_t(p.shadowSamples));
  u32(236, p.scene);
  for (int i = 0; i < 4; i++) f32(400 + 4 * i, SCENES[p.scene].focus[i]);
  u32(416, uint32_t(p.criterion));
  f32(432, p.windX);
  f32(436, p.windZ);
  f32(440, p.vortConfinement);
  f32(444, p.emitHeat);
  f32(448, p.emitRelativeHumidity);
  vec(464, p.sunColor);
  vec(480, p.ambientColor);
  if (tables) {
    u32(224, tables->maxNumBlocks);
    u32(228, tables->levels);
    u32(232, tables->sparseLevels);
    auto tbl = [&](size_t o, const std::array<uint32_t, MAX_LEVELS>& values) {
      for (int i = 0; i < MAX_LEVELS; i++) u32(o + 4 * i, values[i]);
    };
    tbl(240, tables->levelOffsets);
    tbl(272, tables->maxNumBlocksLevel);
    tbl(304, tables->fullBlocksLevel);
    tbl(336, tables->hashTableSize);
    tbl(368, tables->hashTableOffset);
  }
  return buf;
}
