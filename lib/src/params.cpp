// Port of web/src/params.ts
#include "params.h"

#include <cmath>
#include <stdexcept>

#include "gpu.h"
#include "layout.h"

namespace {
std::vector<Scene> loadScenes() {
  using nlohmann::json;
  const std::string& common = embeddedFile("common.wgsl");
  const auto geometries = wgslEnum(common, "GEOMETRY");
  const auto boundaries = wgslEnum(common, "BOUNDARY");
  std::vector<Scene> scenes;
  for (const json& s : json::parse(embeddedFile("scenes.json"))) {
    Scene scene{};
    scene.id = uint32_t(scenes.size());
    scene.name = s.at("name");
    auto lookup = [&](const std::unordered_map<std::string, uint32_t>& table, const char* kind) {
      const std::string name = s.at(kind);
      auto it = table.find(name);
      if (it == table.end())
        throw std::runtime_error("Scene \"" + scene.name + "\": unknown " + kind + " \"" + name + "\" (see common.wgsl)");
      return it->second;
    };
    scene.shape = s.at("shape");
    scene.geometry = lookup(geometries, "geometry");
    scene.boundary = lookup(boundaries, "boundary");
    scene.solids = s.at("solids");
    scene.emissionVelocity = s.at("emissionVelocity");
    scene.focus = s.at("focus");
    const json& camera = s.at("camera");
    scene.camera = {camera.at("yaw"), camera.at("pitch"), camera.at("zoom")};
    if (s.contains("weather")) {
      const json& w = s["weather"];
      const std::string terrain = w.at("terrain");
      if (terrain != "hill" && terrain != "mountain")
        throw std::runtime_error("Scene \"" + scene.name + "\": unknown terrain \"" + terrain + "\"");
      scene.weather = WeatherSettings{terrain == "hill" ? WeatherSettings::Terrain::Hill : WeatherSettings::Terrain::Mountain,
                                      w.at("ignite"),
                                      w.at("dt"),
                                      w.at("wind"),
                                      w.at("vortConfinement"),
                                      w.at("emitHeat"),
                                      w.at("emitRelativeHumidity"),
                                      w.at("sunColor"),
                                      w.at("ambientColor")};
    }
    // The terrain and its boundary conditions live in the weather state
    if ((scene.geometry == geometries.at("terrain") || scene.boundary == boundaries.at("atmosphere")) !=
        scene.weather.has_value())
      throw std::runtime_error("Scene \"" + scene.name +
                               "\": terrain geometry and atmosphere boundary go with weather settings");
    scenes.push_back(scene);
  }
  return scenes;
}

/** Layout of the WGSL `Params` uniform, read from common.wgsl. */
const StructLayout& paramsLayout() {
  static const StructLayout layout = structLayout(embeddedFile("common.wgsl"), "Params");
  return layout;
}
}  // namespace

const std::vector<Scene> SCENES = loadScenes();

std::array<int, 3> sceneGrid(const Scene& scene, int d) {
  return {int(std::lround(scene.shape[0] * d)), int(std::lround(scene.shape[1] * d)), int(std::lround(scene.shape[2] * d))};
}

void setDomain(SimParams& params, const Scene& scene, int d) {
  auto [gx, gy, gz] = sceneGrid(scene, d);
  params.gx = gx;
  params.gy = gy;
  params.gz = gz;
  params.scene = scene.id;
  params.d = d;
  params.dx = 10000.f / d;
  params.rdx = 1 / params.dx;
}

void applySceneDefaults(SimParams& params, const Scene& scene) {
  const SimParams base;
  params.enableAdditionalSolids = scene.solids;
  params.velocityEmissionRate = scene.emissionVelocity;
  const auto& w = scene.weather;
  params.dt = w ? w->dt : base.dt;
  params.windX = w ? w->wind[0] : base.windX;
  params.windZ = w ? w->wind[1] : base.windZ;
  params.vortConfinement = w ? w->vortConfinement : base.vortConfinement;
  params.emitHeat = w ? w->emitHeat : base.emitHeat;
  params.emitRelativeHumidity = w ? w->emitRelativeHumidity : base.emitRelativeHumidity;
  params.sunColor = w ? w->sunColor : base.sunColor;
  params.ambientColor = w ? w->ambientColor : base.ambientColor;
}

size_t paramsSize() { return paramsLayout().size; }

std::vector<uint8_t> packParams(const SimParams& p, const CameraState& cam, const GridTables* tables) {
  const Scene& scene = SCENES[p.scene];
  std::unordered_map<std::string, StructValue> values = {
      {"gx", p.gx},
      {"gy", p.gy},
      {"gz", p.gz},
      {"dt", p.dt},
      {"dx", p.dx},
      {"rdx", p.rdx},
      {"velocityEmission", p.velocityEmissionRate},
      {"densityEmission", p.densityEmissionRate},
      {"emissionRadius", p.emissionRadius},
      {"additionalSolids", p.enableAdditionalSolids},
      {"renderSolids", p.renderSolids},
      {"renderShadows", p.renderShadows},
      {"renderPrecise", p.renderPrecise},
      {"renderChannel", uint32_t(p.renderChannel)},
      {"aaSamples", p.aaSamples},
      {"ambient", p.ambient},
      {"backgroundColor", p.backgroundColor},
      {"floorColor", p.floorColor},
      {"smokeColor", p.smokeColor},
      {"sceneColor", p.sceneColor},
      {"eye", cam.eye},
      {"right", cam.right},
      {"up", cam.up},
      {"forward", cam.forward},
      {"sunDir", cam.sunDir},
      {"resolution", cam.resolution},
      {"fovScale", cam.fovScale},
      {"shadowSamples", p.shadowSamples},
      {"geometry", scene.geometry},
      {"boundary", scene.boundary},
      {"weather", scene.weather.has_value()},
      {"criterion", uint32_t(p.criterion)},
      {"focus", scene.focus},
      {"wind", std::array<float, 2>{p.windX, p.windZ}},
      {"vortConfinement", p.vortConfinement},
      {"emitHeat", p.emitHeat},
      {"emitRelativeHumidity", p.emitRelativeHumidity},
      {"sunColor", p.sunColor},
      {"ambientColor", p.ambientColor},
  };
  if (tables) {
    values.insert({{"maxNumBlocks", tables->maxNumBlocks},
                   {"levels", tables->levels},
                   {"sparseLevels", tables->sparseLevels},
                   {"levelOffsets", tables->levelOffsets},
                   {"maxNumBlocksLevel", tables->maxNumBlocksLevel},
                   {"fullBlocksLevel", tables->fullBlocksLevel},
                   {"hashTableSize", tables->hashTableSize},
                   {"hashTableOffset", tables->hashTableOffset}});
  }
  static const std::vector<std::string> tableFields = {"maxNumBlocks",      "levels",          "sparseLevels",
                                                       "levelOffsets",      "maxNumBlocksLevel", "fullBlocksLevel",
                                                       "hashTableSize",     "hashTableOffset"};
  return packStruct(paramsLayout(), values, tableFields);
}

void checkParamsLayout(const GpuContext& ctx) {
  checkStructLayout(ctx, paramsLayout(), embeddedFile("common.wgsl"), "Params");
}
