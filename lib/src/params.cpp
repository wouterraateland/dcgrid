#include "params.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <string>

#include "api.h"
#include "gpu.h"
#include "layout.h"

namespace {
/** Layout of the WGSL `Params` uniform, read from common.wgsl. */
const StructLayout& paramsLayout() {
  static const StructLayout layout = structLayout(embeddedFile("common.wgsl"), "Params");
  return layout;
}

Vec3 vec3(const float* v) { return {v[0], v[1], v[2]}; }

/** Projection × view of a matrix camera (the inverse of its matrix), column-major; zero otherwise. */
/** The debug slice's value range; an empty one gives the channel's default. */
std::array<float, 2> sliceRange(const DCGridRenderSettings& r) {
  if (r.sliceRange[1] > r.sliceRange[0]) return {r.sliceRange[0], r.sliceRange[1]};
  return {0.f, r.channel == DCGRID_RENDER_VELOCITY ? 30.f : .01f};
}

std::array<float, 16> viewProjection(const DCGridCamera& c) {
  std::array<float, 16> out{};
  if (!c.useMatrix) return out;
  // Gauss-Jordan on the row-major form [M | I]
  double a[4][8];
  for (int r = 0; r < 4; r++)
    for (int k = 0; k < 8; k++) a[r][k] = k < 4 ? c.inverseViewProjection[4 * k + r] : (k - 4 == r);
  for (int i = 0; i < 4; i++) {
    int p = i;
    for (int r = i + 1; r < 4; r++)
      if (std::abs(a[r][i]) > std::abs(a[p][i])) p = r;
    std::swap(a[i], a[p]);
    if (a[i][i] == 0) return out;
    const double d = a[i][i];
    for (double& x : a[i]) x /= d;
    for (int r = 0; r < 4; r++) {
      if (r == i) continue;
      const double f = a[r][i];
      for (int k = 0; k < 8; k++) a[r][k] -= f * a[i][k];
    }
  }
  for (int r = 0; r < 4; r++)
    for (int k = 0; k < 4; k++) out[4 * k + r] = float(a[r][k + 4]);
  return out;
}
}  // namespace

size_t paramsSize() { return paramsLayout().size; }

void validateDesc(const DCGridDesc& d) {
  auto fail = [](const std::string& message) { throw std::invalid_argument(message); };
  findChained(d.nextInChain, DCGRID_STYPE_WEATHER_DESC, {DCGRID_STYPE_WEATHER_DESC}, "DCGridDesc");
  for (uint32_t s : d.size)
    if (s < 8 || s > 4096) fail("Each grid dimension needs 8 to 4096 cells");
  if (!(d.cellSize > 0)) fail("The cell size must be positive");
  if (!(d.dt > 0)) fail("The time step must be positive");
  if (d.grid != DCGRID_GRID_ADAPTIVE && d.grid != DCGRID_GRID_UNIFORM) fail("Unknown grid type");
  if (d.criterion > DCGRID_CRITERION_USER) fail("Unknown criterion");
  for (float x : d.userParams)
    if (!std::isfinite(x)) fail("User parameters need finite numbers");
  if (d.advection > DCGRID_ADVECTION_MACCORMACK) fail("Unknown advection scheme");
  if (d.focusCount > DCGRID_MAX_FOCUS_POINTS) fail("At most " + std::to_string(DCGRID_MAX_FOCUS_POINTS) + " focus points");
  for (int i = 0; i < 4 * DCGRID_MAX_FOCUS_POINTS; i++)
    if (!std::isfinite(d.focusPoints[i / 4][i % 4])) fail("Focus points need finite numbers");
  for (float w : d.criterionWeights)
    if (!std::isfinite(w)) fail("Criterion weights need finite numbers");
  for (const DCGridFace& f : d.faces) {
    if (f.type > DCGRID_FACE_WIND) fail("Unknown face type");
    if (f.type == DCGRID_FACE_WIND && !hasWeather(d))
      fail("Wind faces need the weather extension");
  }
  if (!(d.densityDissipation >= 0) || !std::isfinite(d.densityDissipation)) fail("Dissipation is zero or positive");
  if (!(d.vorticityConfinement >= 0) || !std::isfinite(d.vorticityConfinement))
    fail("Vorticity confinement is zero or positive");
  if (d.scalarCount > DCGRID_MAX_SCALARS) fail("At most " + std::to_string(DCGRID_MAX_SCALARS) + " extra scalar fields");
  for (const DCGridScalar& s : d.scalars) {
    if (!(s.dissipation >= 0) || !std::isfinite(s.dissipation)) fail("Dissipation is zero or positive");
    if (!std::isfinite(s.buoyancy)) fail("Buoyancy needs a finite number");
  }
  if (!std::isfinite(d.densityBuoyancy)) fail("Buoyancy needs a finite number");
  if (d.pressureSmoothing > 100 || d.pressureCoarseSmoothing > 100) fail("At most 100 pressure iterations per level");
  if (hasWeather(d) && weatherOf(d).terrain > DCGRID_TERRAIN_MOUNTAIN) fail("Unknown terrain");
  if (hasWeather(d) && d.grid != DCGRID_GRID_ADAPTIVE)
    fail("The weather extension needs the adaptive grid");
}

std::vector<uint8_t> packParams(const DCGridDesc& d, const ViewState& view, const GridTables* tables,
                                const SceneFlags& scene) {
  const DCGridRenderSettings& r = view.settings;
  const DCGridCamera& c = view.camera;
  std::array<uint32_t, 8> faceType{};
  std::array<float, 24> faceValue{}, faceScalars{};
  for (int f = 0; f < 6; f++) {
    faceType[f] = d.faces[f].type;
    for (int i = 0; i < 3; i++) faceValue[4 * f + i] = d.faces[f].velocity[i];
    faceValue[4 * f + 3] = d.faces[f].density;
    for (int i = 0; i < DCGRID_MAX_SCALARS; i++) faceScalars[4 * f + i] = d.faces[f].scalars[i];
  }
  std::array<float, 4> scalarDecay{}, scalarBuoyancy{};
  std::array<float, 16> smokeRamp{}, emissionRamp{}, lightColor{}, lightPosition{}, lightDirection{}, lightSpot{};
  std::array<uint32_t, 4> lightType{};
  for (int i = 0; i < 16; i++) emissionRamp[i] = r.emissionRamp[i / 4][i % 4];
  const uint32_t lightCount = std::min(r.lightCount, uint32_t(DCGRID_MAX_LIGHTS));
  uint32_t channel = 2;
  for (uint32_t i = 0; i < lightCount; i++) {
    // Positions and ranges in cells (the renderer has moved the lights into domain coordinates)
    const DCGridLight& l = r.lights[i];
    lightType[i] = l.type;
    for (int c = 0; c < 3; c++) {
      lightColor[4 * i + c] = l.color[c] * l.intensity;
      lightPosition[4 * i + c] = l.position[c] / d.cellSize;
      lightDirection[4 * i + c] = l.direction[c];
    }
    const double n = std::hypot(l.direction[0], l.direction[1], l.direction[2]);
    for (int c = 0; c < 3 && n > 0; c++) lightDirection[4 * i + c] = float(l.direction[c] / n);
    lightPosition[4 * i + 3] = l.range / d.cellSize;
    lightSpot[4 * i] = std::cos(l.spotAngles[0]);
    lightSpot[4 * i + 1] = std::cos(l.spotAngles[1]);
    lightSpot[4 * i + 2] = l.shadows ? 1.f : 0.f;
    if (l.shadows && l.type == DCGRID_LIGHT_DIRECTIONAL && channel <= 3) lightSpot[4 * i + 3] = float(channel++);
  }
  for (int i = 0; i < 16; i++) smokeRamp[i] = r.smokeRamp[i / 4][i % 4];
  std::array<float, 4 * DCGRID_MAX_SCALARS> scalarColors{};
  uint32_t renderScalars = 0, scoreSourceMask = 0;
  for (uint32_t i = 0; i < DCGRID_MAX_SOURCES; i++)
    if ((scene.sourceMask >> i) & 1 && scene.sourceField[i] == DCGRID_SOURCE_FIELD_SCORE) scoreSourceMask |= 1u << i;
  std::array<float, 4 * DCGRID_MAX_FOCUS_POINTS> focusPoints{};
  for (int i = 0; i < 4 * DCGRID_MAX_FOCUS_POINTS; i++) focusPoints[i] = d.focusPoints[i / 4][i % 4];
  for (uint32_t i = 0; i < DCGRID_MAX_SCALARS; i++) {
    scalarDecay[i] = float(std::exp(-double(d.scalars[i].dissipation) * d.dt));
    if (i < d.scalarCount) scalarBuoyancy[i] = d.scalars[i].buoyancy;
    for (int c = 0; c < 4; c++) scalarColors[4 * i + c] = r.scalarColors[i][c];
    if (i < d.scalarCount && r.scalarColors[i][3] > 0) renderScalars |= 1u << i;
  }
  const bool weather = hasWeather(d);
  const DCGridWeatherDesc& w = weatherOf(d);
  std::unordered_map<std::string, StructValue> values = {
      {"gx", d.size[0]},
      {"gy", d.size[1]},
      {"gz", d.size[2]},
      {"dt", d.dt},
      {"dx", d.cellSize},
      {"rdx", 1 / d.cellSize},
      {"densityScale", d.densityScale},
      {"densityDecay", std::exp(-double(d.densityDissipation) * d.dt)},
      {"renderSolids", r.solids != 0},
      {"renderShadows", r.shadows != 0},
      {"renderPrecise", r.precise != 0},
      {"renderChannel", uint32_t(r.channel)},
      {"aaSamples", float(std::max(1u, r.antialiasing))},
      {"ambient", r.ambient},
      {"shadowSamples", std::max(1u, r.shadowSamples)},
      {"raymarchStep", r.raymarchStep > 0 ? r.raymarchStep : .5f},
      {"sampleLightVolume", r.sampleLightVolume != 0},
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
      {"inverseViewProjection", std::array<float, 16>{c.inverseViewProjection[0], c.inverseViewProjection[1],
                                                      c.inverseViewProjection[2], c.inverseViewProjection[3],
                                                      c.inverseViewProjection[4], c.inverseViewProjection[5],
                                                      c.inverseViewProjection[6], c.inverseViewProjection[7],
                                                      c.inverseViewProjection[8], c.inverseViewProjection[9],
                                                      c.inverseViewProjection[10], c.inverseViewProjection[11],
                                                      c.inverseViewProjection[12], c.inverseViewProjection[13],
                                                      c.inverseViewProjection[14], c.inverseViewProjection[15]}},
      {"cameraMatrix", c.useMatrix != 0},
      // The basis camera's rays start 10 cells out by default (as in the CUDA version); a matrix's at its near plane
      {"zNear", c.useMatrix ? 0.f : c.nearDistance > 0 ? c.nearDistance / d.cellSize : 10.f},
      {"hostDepth", view.hostDepth},
      {"depthOutput", view.depthOutput},
      {"premultiplied", r.premultiplied != 0},
      {"viewProjection", viewProjection(c)},
      {"sliceAxis", std::min(r.sliceAxis, 2u)},
      {"slicePosition", std::clamp(r.slicePosition, 0.f, 1.f) * float(d.size[std::min(r.sliceAxis, 2u)])},
      {"sliceRange", sliceRange(r)},
      {"slabCount", view.slabCount},
      {"boxCount", view.boxCount},
      {"boxXform", view.boxXform},
      {"foreignCount", view.foreignCount},
      {"foreignXform", view.foreignXform},
      {"faceType", faceType},
      {"faceValue", faceValue},
      {"faceMapped", scene.faceMapped},
      {"faceScalars", faceScalars},
      {"scalarCount", d.scalarCount},
      {"scalarDecay", scalarDecay},
      {"scalarBuoyancy", scalarBuoyancy},
      {"densityBuoyancy", d.densityBuoyancy},
      {"user", std::array<float, 16>{d.userParams[0], d.userParams[1], d.userParams[2], d.userParams[3], d.userParams[4],
                                     d.userParams[5], d.userParams[6], d.userParams[7], d.userParams[8], d.userParams[9],
                                     d.userParams[10], d.userParams[11], d.userParams[12], d.userParams[13],
                                     d.userParams[14], d.userParams[15]}},
      {"scalarColors", scalarColors},
      {"renderScalars", renderScalars},
      {"sourceField", scene.sourceField},
      {"weather", weather},
      {"criterion", uint32_t(d.criterion)},
      {"focus", std::array<float, 4>{d.focus[0], d.focus[1], d.focus[2], d.focus[3]}},
      {"focusCount", d.focusCount},
      {"focusPoints", focusPoints},
      {"criterionWeights", std::array<float, 4>{d.criterionWeights[0], d.criterionWeights[1], d.criterionWeights[2],
                                                d.criterionWeights[3]}},
      {"scoreSourceMask", scoreSourceMask},
      {"wind", std::array<float, 2>{w.wind[0], w.wind[1]}},
      {"vortConfinement", d.vorticityConfinement},
      {"emitHeat", w.emitHeat},
      {"emitRelativeHumidity", w.emitRelativeHumidity},
      {"sunColor", vec3(r.sunColor)},
      {"phase", std::array<float, 4>{r.phaseAnisotropy[0], r.phaseAnisotropy[1], r.phaseBlend, r.phaseStrength}},
      {"phaseBase", r.phaseBase},
      {"smokePhase", r.smokePhase != 0},
      {"renderFloor", r.floor != 0},
      {"floorPattern", r.floorPattern},
      {"smokeRampCount", std::min(r.smokeRampCount, 4u)},
      {"smokeRamp", smokeRamp},
      {"lightCount", lightCount},
      {"lightType", lightType},
      {"lightColor", lightColor},
      {"lightPosition", lightPosition},
      {"lightDirection", lightDirection},
      {"lightSpot", lightSpot},
      {"emissionField", r.emissionField},
      {"emissionOpacity", r.emissionOpacity},
      {"emissionRampCount", std::min(r.emissionRampCount, 4u)},
      {"emissionRamp", emissionRamp},
      {"fireColor", vec3(r.fireColor)},
      {"ashColor", vec3(r.ashColor)},
      {"rainColor", vec3(r.rainColor)},
      {"cloudColor", vec3(r.cloudColor)},
      {"ambientColor", vec3(r.ambientColor)},
      {"solidMask", scene.solidMask},
      {"sourceMask", scene.sourceMask},
      {"sourceVelocityMask", scene.sourceVelocityMask},
      {"solidXform", scene.solidXform},
      {"solidExtent", scene.solidExtent},
      {"movingSolidMask", scene.movingSolidMask},
      {"solidMotion", scene.solidMotion},
      {"sourceXform", scene.sourceXform},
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
  if (tables)
    for (const auto& [name, value] : tables->constants) values.insert({name, value});
  // The grid tables, and the grid sizes (upper-case fields), are set by the grid that has them
  static const std::vector<std::string> gridFields = [] {
    std::vector<std::string> fields = {"maxNumBlocks",      "levels",          "sparseLevels",
                                       "levelOffsets",      "maxNumBlocksLevel", "fullBlocksLevel",
                                       "hashTableSize",     "hashTableOffset"};
    auto upper = [](const std::string& name) {
      return std::none_of(name.begin(), name.end(), [](char ch) { return std::islower((unsigned char)ch); });
    };
    for (const auto& f : paramsLayout().fields)
      if (upper(f.name)) fields.push_back(f.name);
    return fields;
  }();
  return packStruct(paramsLayout(), values, gridFields);
}

void placementRows(const DCGridPlacement& p, const DCGridDesc& d, float rows[12], float extent[4]) {
  double center[3], size[3];
  const bool whole = p.size[0] == 0 && p.size[1] == 0 && p.size[2] == 0;
  for (int i = 0; i < 3; i++) {
    size[i] = whole ? double(d.size[i]) : double(p.size[i]) / d.cellSize;
    center[i] = whole ? .5 * d.size[i] : double(p.center[i]) / d.cellSize;
  }
  // Rotation matrix of the unit quaternion (identity for all zeros); its columns are the box axes
  double q[4] = {p.rotation[0], p.rotation[1], p.rotation[2], p.rotation[3]};
  const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (whole || n == 0) {
    q[0] = q[1] = q[2] = 0;
    q[3] = 1;
  } else {
    for (double& c : q) c /= n;
  }
  const double x = q[0], y = q[1], z = q[2], w = q[3];
  const double R[3][3] = {{1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)},
                          {2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)},
                          {2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)}};
  // local = Rᵀ (p - center) / size + 1/2
  for (int k = 0; k < 3; k++) {
    double offset = .5;
    for (int i = 0; i < 3; i++) {
      const double r = R[i][k] / size[k];
      rows[4 * k + i] = float(r);
      offset -= r * center[i];
    }
    rows[4 * k + 3] = float(offset);
    extent[k] = float(size[k]);
  }
  extent[3] = 0;
}

void checkParamsLayout(const GpuContext& ctx) {
  checkStructLayout(ctx, paramsLayout(), embeddedFile("common.wgsl"), "Params");
}
