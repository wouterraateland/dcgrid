#include "params.h"

#include <cmath>
#include <stdexcept>
#include <string>

#include "gpu.h"
#include "layout.h"

namespace {
/** Layout of the WGSL `Params` uniform, read from common.wgsl. */
const StructLayout& paramsLayout() {
  static const StructLayout layout = structLayout(embeddedFile("common.wgsl"), "Params");
  return layout;
}

Vec3 vec3(const float* v) { return {v[0], v[1], v[2]}; }
}  // namespace

size_t paramsSize() { return paramsLayout().size; }

void validateDesc(const DCGridDesc& d) {
  auto fail = [](const std::string& message) { throw std::invalid_argument(message); };
  for (uint32_t s : d.size)
    if (s < 8 || s > 4096) fail("Each grid dimension needs 8 to 4096 cells");
  if (!(d.cellSize > 0)) fail("The cell size must be positive");
  if (!(d.dt > 0)) fail("The time step must be positive");
  if (d.grid != DCGRID_GRID_ADAPTIVE && d.grid != DCGRID_GRID_UNIFORM) fail("Unknown grid type");
  if (d.criterion > DCGRID_CRITERION_DENSITY) fail("Unknown criterion");
  for (const DCGridFace& f : d.faces)
    if (f.type > DCGRID_FACE_OUTFLOW) fail("Unknown face type");
  if (d.extensions & ~uint32_t(DCGRID_EXTENSION_WEATHER)) fail("Unknown extension");
  if ((d.extensions & DCGRID_EXTENSION_WEATHER) && d.grid != DCGRID_GRID_ADAPTIVE)
    fail("The weather extension needs the adaptive grid");
}

std::vector<uint8_t> packParams(const DCGridDesc& d, const ViewState& view, const GridTables* tables,
                                const SceneFlags& scene) {
  const DCGridRenderSettings& r = view.settings;
  const DCGridCamera& c = view.camera;
  std::array<uint32_t, 8> faceType{};
  std::array<float, 24> faceValue{};
  for (int f = 0; f < 6; f++) {
    faceType[f] = d.faces[f].type;
    for (int i = 0; i < 3; i++) faceValue[4 * f + i] = d.faces[f].velocity[i];
    faceValue[4 * f + 3] = d.faces[f].density;
  }
  const bool weather = d.extensions & DCGRID_EXTENSION_WEATHER;
  std::unordered_map<std::string, StructValue> values = {
      {"gx", d.size[0]},
      {"gy", d.size[1]},
      {"gz", d.size[2]},
      {"dt", d.dt},
      {"dx", d.cellSize},
      {"rdx", 1 / d.cellSize},
      {"densityScale", d.densityScale},
      {"solids", scene.solids && !weather},
      {"sources", scene.sources && !weather},
      {"renderSolids", r.solids != 0},
      {"renderShadows", r.shadows != 0},
      {"renderPrecise", r.precise != 0},
      {"renderChannel", uint32_t(r.channel)},
      {"aaSamples", float(std::max(1u, r.antialiasing))},
      {"ambient", r.ambient},
      {"shadowSamples", std::max(1u, r.shadowSamples)},
      {"backgroundColor", vec3(r.backgroundColor)},
      {"floorColor", vec3(r.floorColor)},
      {"smokeColor", vec3(r.smokeColor)},
      {"solidColor", vec3(r.solidColor)},
      {"solidColorTop", std::array<float, 4>{r.solidColorTop[0], r.solidColorTop[1], r.solidColorTop[2], r.solidColorHeight}},
      {"eye", vec3(c.eye)},
      {"right", vec3(c.right)},
      {"up", vec3(c.up)},
      {"forward", vec3(c.forward)},
      {"sunDir", vec3(c.sunDirection)},
      {"resolution", view.resolution},
      {"fovScale", c.fovScale},
      {"faceType", faceType},
      {"faceValue", faceValue},
      {"faceMapped", weather ? 0u : scene.faceMapped},
      {"weather", weather},
      {"criterion", uint32_t(d.criterion)},
      {"focus", std::array<float, 4>{d.focus[0], d.focus[1], d.focus[2], d.focus[3]}},
      {"wind", std::array<float, 2>{d.weather.wind[0], d.weather.wind[1]}},
      {"vortConfinement", d.weather.vorticityConfinement},
      {"emitHeat", d.weather.emitHeat},
      {"emitRelativeHumidity", d.weather.emitRelativeHumidity},
      {"sunColor", vec3(r.sunColor)},
      {"ambientColor", vec3(r.ambientColor)},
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
