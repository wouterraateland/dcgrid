// WebAssembly shim for the TypeScript wrapper (index.ts): descriptions and settings cross as JSON
// (so the wrapper never mirrors C struct layouts), handles as pointers. Strings returned to JS are
// malloc'd; the wrapper frees them.
#include <dcgrid/render.h>
#include <dcgrid/webgpu.h>
#include <emscripten/emscripten.h>

#include <cstdlib>
#include <cstring>
#include <nlohmann/json.hpp>

#include "vdb.h"
#include <string>
#include <unordered_map>
#include <vector>

using nlohmann::json;

namespace {
const char* FACE_TYPES[] = {"no_slip", "free_slip", "inflow", "outflow", "wind"};
const char* FACE_NAMES[] = {"-x", "+x", "-y", "+y", "-z", "+z"};
const char* CRITERIA[] = {"static", "vorticity", "density", "user"};
const char* ADVECTION[] = {"semi_lagrangian", "maccormack"};
const char* LIGHT_TYPES[] = {"directional", "point", "spot"};
const char* EMISSION_FIELDS[] = {"none", "density", "scalar0", "scalar1", "scalar2", "scalar3"};
const char* CHANNELS[] = {"fluid", "density", "velocity", "fluidity", "cell_size"};
const char* AXES[] = {"x", "y", "z"};

template <size_t N>
uint32_t lookup(const char* (&names)[N], const std::string& name, const char* what) {
  for (size_t i = 0; i < N; i++)
    if (name == names[i]) return uint32_t(i);
  throw std::invalid_argument(std::string("Unknown ") + what + " \"" + name + "\"");
}

template <size_t N>
void readArray(const json& a, float (&out)[N]) {
  for (size_t i = 0; i < N && i < a.size(); i++) out[i] = a[i];
}

template <size_t N>
void readArray(const json& j, const char* key, float (&out)[N]) {
  if (j.contains(key)) readArray(j[key], out);
}

template <size_t N>
json array(const float (&a)[N]) {
  return std::vector<float>(a, a + N);
}

json facesToJson(const DCGridFace* faces) {
  json out = json::object();
  for (int f = 0; f < 6; f++)
    out[FACE_NAMES[f]] = {{"type", FACE_TYPES[faces[f].type]},
                          {"velocity", array(faces[f].velocity)},
                          {"density", faces[f].density},
                          {"scalars", array(faces[f].scalars)}};
  return out;
}

void facesFromJson(const json& j, DCGridFace* faces) {
  if (!j.is_object()) return;
  for (int f = 0; f < 6; f++) {
    if (!j.contains(FACE_NAMES[f])) continue;
    const json& face = j[FACE_NAMES[f]];
    if (face.contains("type")) faces[f].type = DCGridFaceType(lookup(FACE_TYPES, face["type"], "face type"));
    readArray(face, "velocity", faces[f].velocity);
    if (face.contains("density")) faces[f].density = face["density"];
    readArray(face, "scalars", faces[f].scalars);
  }
}

json weightsToJson(const float* w) {
  json out = json::object();
  for (int c = 0; c < DCGRID_CRITERION_COUNT; c++) out[CRITERIA[c]] = w[c];
  return out;
}

void weightsFromJson(const json& j, float* w) {
  for (int c = 0; c < DCGRID_CRITERION_COUNT; c++) w[c] = j.is_object() && j.contains(CRITERIA[c]) ? float(j[CRITERIA[c]]) : 0.f;
}

json focusToJson(uint32_t count, const float (*points)[4]) {
  json out = json::array();
  for (uint32_t i = 0; i < count; i++) out.push_back(array(points[i]));
  return out;
}

void focusFromJson(const json& j, uint32_t& count, float (*points)[4]) {
  if (j.size() > DCGRID_MAX_FOCUS_POINTS) throw std::invalid_argument("At most 8 focus points");
  count = uint32_t(j.size());
  for (uint32_t i = 0; i < DCGRID_MAX_FOCUS_POINTS; i++)
    for (int c = 0; c < 4; c++) points[i][c] = i < count && size_t(c) < j[i].size() ? float(j[i][c]) : 0.f;
}

json scalarsToJson(const DCGridScalar* scalars) {
  json out = json::array();
  for (int i = 0; i < DCGRID_MAX_SCALARS; i++)
    out.push_back({{"dissipation", scalars[i].dissipation}, {"buoyancy", scalars[i].buoyancy}});
  return out;
}

void scalarsFromJson(const json& j, DCGridScalar* scalars) {
  for (size_t i = 0; i < DCGRID_MAX_SCALARS && i < j.size(); i++) {
    if (j[i].contains("dissipation")) scalars[i].dissipation = j[i]["dissipation"];
    if (j[i].contains("buoyancy")) scalars[i].buoyancy = j[i]["buoyancy"];
  }
}

json descToJson(const DCGridDesc& d) {
  json j = {{"size", std::vector<uint32_t>(d.size, d.size + 3)},
            {"cellSize", d.cellSize},
            {"grid", d.grid == DCGRID_GRID_ADAPTIVE ? "adaptive" : "uniform"},
            {"maxBlocks", d.maxBlocks},
            {"criterion", CRITERIA[d.criterion]},
            {"focus", array(d.focus)},
            {"focusPoints", focusToJson(d.focusCount, d.focusPoints)},
            {"criterionWeights", weightsToJson(d.criterionWeights)},
            {"densityScale", d.densityScale},
            {"dt", d.dt},
            {"faces", facesToJson(d.faces)},
            {"pressureSmoothing", d.pressureSmoothing},
            {"pressureCoarseSmoothing", d.pressureCoarseSmoothing},
            {"densityDissipation", d.densityDissipation},
            {"vorticityConfinement", d.vorticityConfinement},
            {"densityBuoyancy", d.densityBuoyancy},
            {"advection", ADVECTION[d.advection]},
            {"userParams", array(d.userParams)},
            {"scalarCount", d.scalarCount},
            {"scalars", scalarsToJson(d.scalars)}};
  for (const DCGridChainedStruct* c = d.nextInChain; c; c = c->next) {
    if (c->sType != DCGRID_STYPE_WEATHER_DESC) continue;
    const auto& w = *reinterpret_cast<const DCGridWeatherDesc*>(c);
    j["weather"] = {{"terrain", w.terrain == DCGRID_TERRAIN_HILL ? "hill" : "mountain"},
                    {"ignite", w.ignite != 0},
                    {"wind", array(w.wind)},
                    {"emitHeat", w.emitHeat},
                    {"emitRelativeHumidity", w.emitRelativeHumidity}};
  }
  return j;
}

/** A description from JSON; with "weather", d chains `weather` (which must outlive it). */
DCGridDesc descFromJson(const json& j, DCGridWeatherDesc& weather) {
  DCGridDesc d;
  dcgridDescDefaults(&d);
  dcgridWeatherDescDefaults(&weather);
  if (j.contains("size"))
    for (int i = 0; i < 3; i++) d.size[i] = j["size"][i];
  if (j.contains("cellSize")) d.cellSize = j["cellSize"];
  if (j.contains("grid")) d.grid = j["grid"] == "uniform" ? DCGRID_GRID_UNIFORM : DCGRID_GRID_ADAPTIVE;
  if (j.contains("maxBlocks")) d.maxBlocks = j["maxBlocks"];
  if (j.contains("criterion")) d.criterion = DCGridCriterion(lookup(CRITERIA, j["criterion"], "criterion"));
  readArray(j, "focus", d.focus);
  if (j.contains("focusPoints")) focusFromJson(j["focusPoints"], d.focusCount, d.focusPoints);
  if (j.contains("criterionWeights")) weightsFromJson(j["criterionWeights"], d.criterionWeights);
  if (j.contains("densityScale")) d.densityScale = j["densityScale"];
  if (j.contains("dt")) d.dt = j["dt"];
  if (j.contains("faces")) facesFromJson(j["faces"], d.faces);
  if (j.contains("pressureSmoothing")) d.pressureSmoothing = j["pressureSmoothing"];
  if (j.contains("pressureCoarseSmoothing")) d.pressureCoarseSmoothing = j["pressureCoarseSmoothing"];
  if (j.contains("densityDissipation")) d.densityDissipation = j["densityDissipation"];
  if (j.contains("vorticityConfinement")) d.vorticityConfinement = j["vorticityConfinement"];
  if (j.contains("densityBuoyancy")) d.densityBuoyancy = j["densityBuoyancy"];
  if (j.contains("advection")) d.advection = DCGridAdvection(lookup(ADVECTION, j["advection"], "advection scheme"));
  readArray(j, "userParams", d.userParams);
  if (j.contains("scalarCount")) d.scalarCount = j["scalarCount"];
  if (j.contains("scalars")) scalarsFromJson(j["scalars"], d.scalars);
  if (j.contains("weather") && !j["weather"].is_null()) {
    const json& w = j["weather"];
    d.nextInChain = &weather.chain;
    if (w.contains("terrain")) weather.terrain = w["terrain"] == "mountain" ? DCGRID_TERRAIN_MOUNTAIN : DCGRID_TERRAIN_HILL;
    if (w.contains("ignite")) weather.ignite = w["ignite"].get<bool>() ? 1 : 0;
    readArray(w, "wind", weather.wind);
    if (w.contains("emitHeat")) weather.emitHeat = w["emitHeat"];
    if (w.contains("emitRelativeHumidity")) weather.emitRelativeHumidity = w["emitRelativeHumidity"];
  }
  return d;
}

json settingsToJson(const DCGridRenderSettings& s) {
  return {{"channel", CHANNELS[s.channel]},
          {"solids", s.solids != 0},
          {"shadows", s.shadows != 0},
          {"precise", s.precise != 0},
          {"antialiasing", s.antialiasing},
          {"shadowSamples", s.shadowSamples},
          {"raymarchStep", s.raymarchStep},
          {"sampleLightVolume", s.sampleLightVolume != 0},
          {"ambient", s.ambient},
          {"backgroundColor", array(s.backgroundColor)},
          {"floorColor", array(s.floorColor)},
          {"smokeColor", array(s.smokeColor)},
          {"solidColor", array(s.solidColor)},
          {"solidColorTop", array(s.solidColorTop)},
          {"solidColorHeight", s.solidColorHeight},
          {"sunColor", array(s.sunColor)},
          {"ambientColor", array(s.ambientColor)},
          {"domainPosition", array(s.domainPosition)},
          {"domainRotation", array(s.domainRotation)},
          {"scalarColors", {array(s.scalarColors[0]), array(s.scalarColors[1]), array(s.scalarColors[2]),
                            array(s.scalarColors[3])}},
          {"lightResolution", s.lightResolution},
          {"phaseAnisotropy", array(s.phaseAnisotropy)},
          {"phaseBlend", s.phaseBlend},
          {"phaseStrength", s.phaseStrength},
          {"phaseBase", s.phaseBase},
          {"smokePhase", s.smokePhase != 0},
          {"smokeRamp", [&] {
             json r = json::array();
             for (uint32_t i = 0; i < s.smokeRampCount && i < 4; i++) r.push_back(array(s.smokeRamp[i]));
             return r;
           }()},
          {"floor", s.floor != 0},
          {"floorPattern", s.floorPattern ? "checkerboard" : "plain"},
          {"fireColor", array(s.fireColor)},
          {"ashColor", array(s.ashColor)},
          {"rainColor", array(s.rainColor)},
          {"cloudColor", array(s.cloudColor)},
          {"lights", [&] {
             json out = json::array();
             for (uint32_t i = 0; i < s.lightCount && i < DCGRID_MAX_LIGHTS; i++) {
               const DCGridLight& l = s.lights[i];
               out.push_back({{"type", LIGHT_TYPES[l.type]}, {"color", array(l.color)}, {"intensity", l.intensity},
                              {"position", array(l.position)}, {"direction", array(l.direction)}, {"range", l.range},
                              {"spotAngles", array(l.spotAngles)}, {"shadows", l.shadows != 0}});
             }
             return out;
           }()},
          {"premultiplied", s.premultiplied != 0},
          {"sliceAxis", AXES[std::min(s.sliceAxis, 2u)]},
          {"slicePosition", s.slicePosition},
          {"sliceRange", array(s.sliceRange)},
          {"emissionField", EMISSION_FIELDS[std::min(s.emissionField, 5u)]},
          {"emissionOpacity", s.emissionOpacity},
          {"emissionRamp", [&] {
             json r = json::array();
             for (uint32_t i = 0; i < s.emissionRampCount && i < 4; i++) r.push_back(array(s.emissionRamp[i]));
             return r;
           }()}};
}

DCGridRenderSettings settingsFromJson(const json& j) {
  DCGridRenderSettings s;
  dcgridRenderSettingsDefaults(&s);
  if (j.contains("channel")) s.channel = DCGridRenderChannel(lookup(CHANNELS, j["channel"], "render channel"));
  if (j.contains("solids")) s.solids = j["solids"].get<bool>();
  if (j.contains("shadows")) s.shadows = j["shadows"].get<bool>();
  if (j.contains("precise")) s.precise = j["precise"].get<bool>();
  if (j.contains("antialiasing")) s.antialiasing = j["antialiasing"];
  if (j.contains("shadowSamples")) s.shadowSamples = j["shadowSamples"];
  if (j.contains("raymarchStep")) s.raymarchStep = j["raymarchStep"];
  if (j.contains("sampleLightVolume")) s.sampleLightVolume = j["sampleLightVolume"].get<bool>();
  if (j.contains("ambient")) s.ambient = j["ambient"];
  readArray(j, "backgroundColor", s.backgroundColor);
  readArray(j, "floorColor", s.floorColor);
  readArray(j, "smokeColor", s.smokeColor);
  readArray(j, "solidColor", s.solidColor);
  readArray(j, "solidColorTop", s.solidColorTop);
  if (j.contains("solidColorHeight")) s.solidColorHeight = j["solidColorHeight"];
  readArray(j, "sunColor", s.sunColor);
  readArray(j, "ambientColor", s.ambientColor);
  readArray(j, "domainPosition", s.domainPosition);
  readArray(j, "domainRotation", s.domainRotation);
  if (j.contains("lightResolution")) s.lightResolution = j["lightResolution"];
  readArray(j, "phaseAnisotropy", s.phaseAnisotropy);
  if (j.contains("phaseBlend")) s.phaseBlend = j["phaseBlend"];
  if (j.contains("phaseStrength")) s.phaseStrength = j["phaseStrength"];
  if (j.contains("phaseBase")) s.phaseBase = j["phaseBase"];
  if (j.contains("smokePhase")) s.smokePhase = j["smokePhase"].get<bool>();
  if (j.contains("smokeRamp")) {
    const json& r = j["smokeRamp"];
    if (r.size() > 4) throw std::invalid_argument("A smoke ramp has at most 4 stops");
    s.smokeRampCount = uint32_t(r.size());
    for (size_t i = 0; i < r.size(); i++) readArray(r[i], s.smokeRamp[i]);
  }
  if (j.contains("floor")) s.floor = j["floor"].get<bool>();
  if (j.contains("floorPattern")) s.floorPattern = j["floorPattern"] == "checkerboard" ? 1 : 0;
  readArray(j, "fireColor", s.fireColor);
  readArray(j, "ashColor", s.ashColor);
  readArray(j, "rainColor", s.rainColor);
  readArray(j, "cloudColor", s.cloudColor);
  if (j.contains("lights")) {
    const json& ls = j["lights"];
    if (ls.size() > DCGRID_MAX_LIGHTS) throw std::invalid_argument("At most 4 lights besides the sun");
    s.lightCount = uint32_t(ls.size());
    for (size_t i = 0; i < ls.size(); i++) {
      const json& l = ls[i];
      DCGridLight& o = s.lights[i];
      o = DCGridLight{};
      o.type = DCGridLightType(lookup(LIGHT_TYPES, l.value("type", "point"), "light type"));
      o.color[0] = o.color[1] = o.color[2] = 1;
      readArray(l, "color", o.color);
      o.intensity = l.value("intensity", 1.f);
      readArray(l, "position", o.position);
      readArray(l, "direction", o.direction);
      o.range = l.value("range", 0.f);
      readArray(l, "spotAngles", o.spotAngles);
      o.shadows = l.value("shadows", false) ? 1 : 0;
    }
  }
  if (j.contains("premultiplied")) s.premultiplied = j["premultiplied"].get<bool>();
  if (j.contains("sliceAxis")) s.sliceAxis = lookup(AXES, j["sliceAxis"], "slice axis");
  if (j.contains("slicePosition")) s.slicePosition = j["slicePosition"];
  readArray(j, "sliceRange", s.sliceRange);
  if (j.contains("emissionField")) s.emissionField = lookup(EMISSION_FIELDS, j["emissionField"], "emission field");
  if (j.contains("emissionOpacity")) s.emissionOpacity = j["emissionOpacity"];
  if (j.contains("emissionRamp")) {
    const json& r = j["emissionRamp"];
    if (r.size() > 4) throw std::invalid_argument("An emission ramp has at most 4 stops");
    s.emissionRampCount = uint32_t(r.size());
    for (size_t i = 0; i < r.size(); i++) readArray(r[i], s.emissionRamp[i]);
  }
  if (j.contains("scalarColors"))
    for (size_t i = 0; i < DCGRID_MAX_SCALARS && i < j["scalarColors"].size(); i++)
      readArray(j["scalarColors"][i], s.scalarColors[i]);
  return s;
}

/** A placement from JSON ({center, size, rotation}; missing fields are zero: the whole domain). */
DCGridPlacement placementFromJson(const json& j) {
  DCGridPlacement p{};
  if (j.is_null()) return p;
  readArray(j, "center", p.center);
  readArray(j, "size", p.size);
  readArray(j, "rotation", p.rotation);
  return p;
}

/** A solid from JSON: a placement plus velocity and angularVelocity. */
DCGridSolid solidFromJson(const json& j) {
  DCGridSolid s{placementFromJson(j)};
  if (j.is_null()) return s;
  readArray(j, "velocity", s.velocity);
  readArray(j, "angularVelocity", s.angularVelocity);
  return s;
}

char* toJs(const json& j) {
  const std::string s = j.dump();
  char* out = static_cast<char*>(std::malloc(s.size() + 1));
  std::memcpy(out, s.c_str(), s.size() + 1);
  return out;
}

/** Runs f, turning exceptions (bad JSON) into DCGRID_ERROR_INVALID_ARGUMENT. */
thread_local std::string shimError;
template <typename F>
DCGridResult guarded(F&& f) {
  try {
    shimError.clear();
    return f();
  } catch (const std::exception& e) {
    shimError = e.what();
    return DCGRID_ERROR_INVALID_ARGUMENT;
  }
}

WGPUInstance instance() {
  static WGPUInstance i = wgpuCreateInstance(nullptr);
  return i;
}
}  // namespace

extern "C" {

/** The instance imported devices hang off (it processes their callbacks). */
EMSCRIPTEN_KEEPALIVE WGPUInstance dcgridJsInstance() { return instance(); }

EMSCRIPTEN_KEEPALIVE const char* dcgridJsLastError() {
  return shimError.empty() ? dcgridGetLastError() : shimError.c_str();
}

/** Returns the simulation, or null (see dcgridJsLastError). */
EMSCRIPTEN_KEEPALIVE DCGridSimulation* dcgridJsCreate(WGPUDevice device, const char* desc) {
  DCGridSimulation* sim = nullptr;
  guarded([&] {
    const json j = json::parse(desc);
    DCGridWeatherDesc weather;
    DCGridDesc d = descFromJson(j, weather);
    // Alive until the simulation has copied it
    const std::string userCode = j.contains("userCode") && j["userCode"].is_string() ? j["userCode"].get<std::string>() : "";
    if (!userCode.empty()) d.userCode = userCode.c_str();
    return dcgridCreateWebGPU(instance(), device, &d, &sim);
  });
  return sim;
}

/** dcgridQueryLimitsWebGPU as JSON (null on failure; the last error says why). */
EMSCRIPTEN_KEEPALIVE char* dcgridJsQueryLimits(WGPUDevice device, const char* desc) {
  char* out = nullptr;
  guarded([&] {
    DCGridWeatherDesc weather;
    const DCGridDesc d = descFromJson(json::parse(desc), weather);
    DCGridLimits l;
    const DCGridResult r = dcgridQueryLimitsWebGPU(device, &d, &l);
    if (r == DCGRID_SUCCESS)
      out = toJs({{"levels", l.levels},
                  {"maxLevels", l.maxLevels},
                  {"paddedSize", std::vector<uint32_t>(l.paddedSize, l.paddedSize + 3)},
                  {"minBlocks", l.minBlocks},
                  {"maxBlocks", l.maxBlocks},
                  {"maxCells", l.maxCells},
                  {"storageBuffers", l.storageBuffers},
                  {"deviceStorageBuffers", l.deviceStorageBuffers}});
    return r;
  });
  return out;
}

EMSCRIPTEN_KEEPALIVE char* dcgridJsDefaults() {
  DCGridDesc d;
  dcgridDescDefaults(&d);
  DCGridRenderSettings s;
  dcgridRenderSettingsDefaults(&s);
  return toJs({{"desc", descToJson(d)}, {"render", settingsToJson(s)}});
}

/**
 * {desc, view, render} of a preset scene, or null. Every field of `base` overrides the scene's
 * (objects such as faces and weather merge field by field, as a JSON merge patch).
 */
EMSCRIPTEN_KEEPALIVE char* dcgridJsDescribeScene(uint32_t scene, uint32_t resolution, const char* base) {
  char* out = nullptr;
  guarded([&] {
    const json overrides = json::parse(base);
    // Without "weather" in base, weather scenes chain the library's struct
    DCGridWeatherDesc weather;
    DCGridDesc d = descFromJson(overrides, weather);
    DCGridSceneView view;
    const DCGridResult r = dcgridSceneDescribe(scene, resolution, &d, &view);
    if (r != DCGRID_SUCCESS) return r;
    DCGridRenderSettings s;
    dcgridRenderSettingsDefaults(&s);
    dcgridSceneRenderSettings(scene, &s);
    json desc = descToJson(d);
    desc.merge_patch(overrides);
    out = toJs({{"desc", desc},
                {"view", {{"shape", array(view.shape)}, {"extent", view.extent}, {"yaw", view.yaw}, {"pitch", view.pitch}, {"zoom", view.zoom}}},
                {"render", settingsToJson(s)}});
    return DCGRID_SUCCESS;
  });
  return out;
}

EMSCRIPTEN_KEEPALIVE char* dcgridJsDesc(DCGridSimulation* sim) {
  DCGridWeatherStepParams w{};
  w.chain.sType = DCGRID_STYPE_WEATHER_STEP_PARAMS;
  DCGridStepParams p{};
  p.nextInChain = &w.chain;
  dcgridGetStepParams(sim, &p);
  return toJs({{"dt", p.dt},
               {"criterion", CRITERIA[p.criterion]},
               {"focus", array(p.focus)},
               {"focusPoints", focusToJson(p.focusCount, p.focusPoints)},
               {"criterionWeights", weightsToJson(p.criterionWeights)},
               {"densityScale", p.densityScale},
               {"faces", facesToJson(p.faces)},
               {"wind", array(w.wind)},
               {"vorticityConfinement", p.vorticityConfinement},
               {"emitHeat", w.emitHeat},
               {"emitRelativeHumidity", w.emitRelativeHumidity},
               {"pressureSmoothing", p.pressureSmoothing},
               {"pressureCoarseSmoothing", p.pressureCoarseSmoothing},
               {"densityDissipation", p.densityDissipation},
               {"densityBuoyancy", p.densityBuoyancy},
               {"advection", ADVECTION[p.advection]},
               {"userParams", array(p.userParams)},
               {"scalars", scalarsToJson(p.scalars)}});
}

EMSCRIPTEN_KEEPALIVE DCGridResult dcgridJsSetStepParams(DCGridSimulation* sim, const char* params) {
  return guarded([&] {
    DCGridWeatherStepParams w{};
    w.chain.sType = DCGRID_STYPE_WEATHER_STEP_PARAMS;
    DCGridStepParams p{};
    p.nextInChain = &w.chain;
    dcgridGetStepParams(sim, &p);
    const json j = json::parse(params);
    if (j.contains("dt")) p.dt = j["dt"];
    if (j.contains("criterion")) p.criterion = DCGridCriterion(lookup(CRITERIA, j["criterion"], "criterion"));
    readArray(j, "focus", p.focus);
    if (j.contains("focusPoints")) focusFromJson(j["focusPoints"], p.focusCount, p.focusPoints);
    if (j.contains("criterionWeights")) weightsFromJson(j["criterionWeights"], p.criterionWeights);
    if (j.contains("densityScale")) p.densityScale = j["densityScale"];
    if (j.contains("faces")) facesFromJson(j["faces"], p.faces);
    readArray(j, "wind", w.wind);
    if (j.contains("vorticityConfinement")) p.vorticityConfinement = j["vorticityConfinement"];
    if (j.contains("emitHeat")) w.emitHeat = j["emitHeat"];
    if (j.contains("emitRelativeHumidity")) w.emitRelativeHumidity = j["emitRelativeHumidity"];
    if (j.contains("pressureSmoothing")) p.pressureSmoothing = j["pressureSmoothing"];
    if (j.contains("pressureCoarseSmoothing")) p.pressureCoarseSmoothing = j["pressureCoarseSmoothing"];
    if (j.contains("densityDissipation")) p.densityDissipation = j["densityDissipation"];
    if (j.contains("scalars")) scalarsFromJson(j["scalars"], p.scalars);
    if (j.contains("densityBuoyancy")) p.densityBuoyancy = j["densityBuoyancy"];
    if (j.contains("advection")) p.advection = DCGridAdvection(lookup(ADVECTION, j["advection"], "advection scheme"));
    readArray(j, "userParams", p.userParams);
    return dcgridSetStepParams(sim, &p);
  });
}

EMSCRIPTEN_KEEPALIVE char* dcgridJsStats(DCGridSimulation* sim) {
  DCGridStats s;
  dcgridGetStats(sim, &s);
  return toJs({{"grid", s.grid == DCGRID_GRID_ADAPTIVE ? "adaptive" : "uniform"},
               {"size", std::vector<uint32_t>(s.size, s.size + 3)},
               {"blocks", s.blocks},
               {"cells", s.cells},
               {"levels", s.levels},
               {"levelBlocks", std::vector<uint32_t>(s.levelBlocks, s.levelBlocks + s.levels)},
               {"levelMaxBlocks", std::vector<uint32_t>(s.levelMaxBlocks, s.levelMaxBlocks + s.levels)},
               {"moved", s.moved},
               {"refined", s.refined},
               {"steps", s.steps}});
}

/** kind 0: solids (sdf); 1: density source; 2: velocity source. data null removes it. */
EMSCRIPTEN_KEEPALIVE DCGridResult dcgridJsSetVolume(DCGridSimulation* sim, int kind, uint32_t nx, uint32_t ny,
                                                    uint32_t nz, uint32_t channels, const float* data,
                                                    const float* otherData, uint32_t ox, uint32_t oy, uint32_t oz) {
  DCGridHostVolume v{{nx, ny, nz}, channels, data};
  const DCGridHostVolume* vp = data ? &v : nullptr;
  if (kind == 0) return dcgridSetSolids(sim, vp);
  // Sources are set together: `other` is the source of the other kind (kept as it was)
  DCGridHostVolume o{{ox, oy, oz}, kind == 1 ? 4u : 1u, otherData};
  const DCGridHostVolume* op = otherData ? &o : nullptr;
  return kind == 1 ? dcgridSetSources(sim, vp, op) : dcgridSetSources(sim, op, vp);
}

/** A solid or source slot from a host volume (data null removes it) and a placement (JSON or null). */
EMSCRIPTEN_KEEPALIVE DCGridResult dcgridJsSetSlot(DCGridSimulation* sim, int solid, uint32_t index, uint32_t nx,
                                                  uint32_t ny, uint32_t nz, uint32_t channels, const float* data,
                                                  const char* placement) {
  return guarded([&] {
    DCGridHostVolume v{{nx, ny, nz}, channels, data};
    const json j = json::parse(placement);
    DCGridSolid s = solidFromJson(j);
    if (solid) return dcgridSetSolid(sim, index, data ? &v : nullptr, j.is_null() ? nullptr : &s);
    return dcgridSetSource(sim, index, data ? &v : nullptr, j.is_null() ? nullptr : &s.placement);
  });
}

/** A solid or source slot from a texture of the caller's and a placement (JSON or null). */
EMSCRIPTEN_KEEPALIVE DCGridResult dcgridJsSetSlotTexture(DCGridSimulation* sim, int solid, uint32_t index,
                                                         WGPUTexture texture, const char* placement) {
  return guarded([&] {
    const json j = json::parse(placement);
    DCGridSolid s = solidFromJson(j);
    if (solid) return dcgridSetSolidTextureWebGPU(sim, index, texture, j.is_null() ? nullptr : &s);
    return dcgridSetSourceTextureWebGPU(sim, index, texture, j.is_null() ? nullptr : &s.placement);
  });
}

/** Overwrites part of a solid or source slot set from host memory. */
EMSCRIPTEN_KEEPALIVE DCGridResult dcgridJsUpdateSlot(DCGridSimulation* sim, int solid, uint32_t index, uint32_t ox,
                                                     uint32_t oy, uint32_t oz, uint32_t nx, uint32_t ny, uint32_t nz,
                                                     uint32_t channels, const float* data) {
  const uint32_t offset[3] = {ox, oy, oz};
  DCGridHostVolume v{{nx, ny, nz}, channels, data};
  return solid ? dcgridUpdateSolid(sim, index, offset, &v) : dcgridUpdateSource(sim, index, offset, &v);
}

/** A weather terrain (height null: the description's procedural terrain). */
EMSCRIPTEN_KEEPALIVE DCGridResult dcgridJsSetTerrain(DCGridSimulation* sim, uint32_t nx, uint32_t nz, const float* height,
                                                     const float* fuel, const float* humidity, const float* heat) {
  DCGridTerrainMap t{{nx, nz}, height, fuel, humidity, heat};
  return dcgridSetTerrain(sim, height ? &t : nullptr);
}

EMSCRIPTEN_KEEPALIVE DCGridResult dcgridJsPlaceSlot(DCGridSimulation* sim, int solid, uint32_t index, const char* placement) {
  return guarded([&] {
    const json j = json::parse(placement);
    DCGridSolid s = solidFromJson(j);
    return solid ? dcgridPlaceSolid(sim, index, &s) : dcgridPlaceSource(sim, index, &s.placement);
  });
}

EMSCRIPTEN_KEEPALIVE DCGridRenderer* dcgridJsCreateRenderer(DCGridSimulation* sim) {
  DCGridRenderer* r = nullptr;
  dcgridRendererCreate(sim, &r);
  return r;
}

/** A camera from the 34 floats of Renderer.render. */
DCGridCamera cameraFromFloats(const float* camera) {
  DCGridCamera c{};
  std::memcpy(c.eye, camera, 12);
  std::memcpy(c.right, camera + 3, 12);
  std::memcpy(c.up, camera + 6, 12);
  std::memcpy(c.forward, camera + 9, 12);
  c.fovScale = camera[12];
  std::memcpy(c.sunDirection, camera + 13, 12);
  std::memcpy(c.inverseViewProjection, camera + 16, 64);
  c.useMatrix = camera[32] != 0;
  c.nearDistance = camera[33];
  return c;
}

/** Several simulations into one image: renderer pointers, a JSON array of their settings. */
EMSCRIPTEN_KEEPALIVE DCGridResult dcgridJsRenderMulti(DCGridRenderer* const* renderers, uint32_t count, const char* settings,
                                                      const float* camera, WGPUTexture target, WGPUTexture depth,
                                                      uint32_t slabs) {
  return guarded([&] {
    const json list = json::parse(settings);
    if (!list.is_array() || list.size() != count) throw std::invalid_argument("One settings object per renderer");
    std::vector<DCGridRenderSettings> s;
    for (const json& j : list) s.push_back(settingsFromJson(j));
    std::vector<DCGridRenderLayer> layers;
    for (uint32_t i = 0; i < count; i++) layers.push_back({renderers[i], &s[i]});
    const DCGridCamera c = cameraFromFloats(camera);
    const DCGridRenderTargets targets{target, depth, nullptr};
    return dcgridRenderMulti(layers.data(), count, &c, &targets, slabs);
  });
}

EMSCRIPTEN_KEEPALIVE DCGridResult dcgridJsRender(DCGridRenderer* renderer, const float* camera, const char* settings,
                                                 WGPUTexture target, WGPUTexture depth, WGPUTexture depthOut) {
  return guarded([&] {
    const DCGridCamera c = cameraFromFloats(camera);
    const DCGridRenderSettings s = settingsFromJson(json::parse(settings));
    const DCGridRenderTargets targets{target, depth, depthOut};
    return dcgridRenderTargets(renderer, &c, &s, &targets);
  });
}

// Field readbacks (dcgridReadField) by id, until JS takes them
struct JsRead {
  int status = -1;
  uint32_t channels = 1;
  std::vector<float> data;
};
std::unordered_map<uint32_t, JsRead> reads;
uint32_t nextRead = 1;

/** Starts a readback; returns its id, or 0 on error. */
EMSCRIPTEN_KEEPALIVE uint32_t dcgridJsReadField(DCGridSimulation* sim, uint32_t field, uint32_t nx, uint32_t ny, uint32_t nz) {
  const uint32_t id = nextRead++;
  reads[id];
  const uint32_t size[3] = {nx, ny, nz};
  const DCGridResult r = dcgridReadField(
      sim, DCGridField(field), size,
      [](DCGridResult status, const DCGridHostVolume* volume, void* userdata) {
        auto it = reads.find(uint32_t(uintptr_t(userdata)));
        if (it == reads.end()) return;
        it->second.status = int(status);
        if (!volume) return;
        it->second.channels = volume->channels;
        it->second.data.assign(volume->data,
                               volume->data + size_t(volume->channels) * volume->size[0] * volume->size[1] * volume->size[2]);
      },
      reinterpret_cast<void*>(uintptr_t(id)));
  if (r != DCGRID_SUCCESS) {
    reads.erase(id);
    return 0;
  }
  return id;
}

EMSCRIPTEN_KEEPALIVE DCGridResult dcgridJsSetFields(DCGridSimulation* sim, uint32_t dx, uint32_t dy, uint32_t dz,
                                                    const float* density, uint32_t vx, uint32_t vy, uint32_t vz,
                                                    uint32_t vc, const float* velocity) {
  const DCGridHostVolume d{{dx, dy, dz}, 1, density}, v{{vx, vy, vz}, vc, velocity};
  return dcgridSetFields(sim, density ? &d : nullptr, velocity ? &v : nullptr);
}

// Saved states by id (as the reads, in bytes)
struct JsSave {
  int status = -1;
  std::vector<uint8_t> bytes;
};
std::unordered_map<uint32_t, JsSave> saves;

EMSCRIPTEN_KEEPALIVE uint32_t dcgridJsSaveState(DCGridSimulation* sim) {
  const uint32_t id = nextRead++;
  saves[id];
  const DCGridResult r = dcgridSaveState(
      sim,
      [](DCGridResult status, const void* data, uint64_t size, void* userdata) {
        auto it = saves.find(uint32_t(uintptr_t(userdata)));
        if (it == saves.end()) return;
        it->second.status = int(status);
        if (data) it->second.bytes.assign(static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + size);
      },
      reinterpret_cast<void*>(uintptr_t(id)));
  if (r != DCGRID_SUCCESS) {
    saves.erase(id);
    return 0;
  }
  return id;
}
EMSCRIPTEN_KEEPALIVE int dcgridJsSaveStatus(uint32_t id) { return saves.count(id) ? saves[id].status : int(DCGRID_ERROR_INVALID_ARGUMENT); }
EMSCRIPTEN_KEEPALIVE const uint8_t* dcgridJsSaveData(uint32_t id) { return saves[id].bytes.data(); }
EMSCRIPTEN_KEEPALIVE uint32_t dcgridJsSaveLength(uint32_t id) { return uint32_t(saves[id].bytes.size()); }
EMSCRIPTEN_KEEPALIVE void dcgridJsSaveFree(uint32_t id) { saves.erase(id); }
EMSCRIPTEN_KEEPALIVE DCGridResult dcgridJsLoadState(DCGridSimulation* sim, const uint8_t* data, uint32_t size) {
  return dcgridLoadState(sim, data, size);
}

/**
 * Fields read back with dcgridJsReadField as an OpenVDB file (vdb::fieldGrid): `fields` is JSON, per
 * field {name, size, stride}, and `data` one pointer per field. Returns the bytes (malloc'd; the
 * caller frees them) and their count in `length`, or null (see dcgridJsLastError).
 */
EMSCRIPTEN_KEEPALIVE uint8_t* dcgridJsEncodeVdb(DCGridSimulation* sim, double cellSize, const char* fields,
                                                const float* const* data, uint32_t* length) {
  uint8_t* out = nullptr;
  guarded([&] {
    DCGridStats stats{};
    dcgridGetStats(sim, &stats);
    std::vector<vdb::Grid> grids;
    const json j = json::parse(fields);
    for (size_t i = 0; i < j.size(); i++)
      grids.push_back(vdb::fieldGrid(j[i].at("name"), j[i].at("size"), j[i].at("stride"), data[i],
                                     {stats.size[0], stats.size[1], stats.size[2]}, cellSize));
    const std::vector<char> bytes = vdb::serialize(grids, vdb::ACTIVE_MASK);
    out = static_cast<uint8_t*>(std::malloc(bytes.size()));
    if (!out) throw std::runtime_error("Out of memory for the OpenVDB file");
    std::memcpy(out, bytes.data(), bytes.size());
    *length = uint32_t(bytes.size());
    return DCGRID_SUCCESS;
  });
  return out;
}

/** dcgridMeshToSdf with the mesh and size as arguments; placement: center xyz then size xyz. */
EMSCRIPTEN_KEEPALIVE int dcgridJsMeshToSdf(const float* positions, uint32_t vertexCount, const uint32_t* indices,
                                           uint32_t triangleCount, uint32_t sx, uint32_t sy, uint32_t sz, float padding, float thickness,
                                           float* sdf, float* placement) {
  const DCGridMesh mesh{positions, vertexCount, indices, triangleCount};
  const uint32_t size[3] = {sx, sy, sz};
  DCGridPlacement p{};
  const DCGridResult r = dcgridMeshToSdf(&mesh, size, padding, thickness, sdf, &p);
  for (int k = 0; k < 3; k++) {
    placement[k] = p.center[k];
    placement[3 + k] = p.size[k];
  }
  return int(r);
}

/** -1 while pending, then the result. */
EMSCRIPTEN_KEEPALIVE int dcgridJsReadStatus(uint32_t id) { return reads.count(id) ? reads[id].status : int(DCGRID_ERROR_INVALID_ARGUMENT); }
EMSCRIPTEN_KEEPALIVE const float* dcgridJsReadData(uint32_t id) { return reads[id].data.data(); }
EMSCRIPTEN_KEEPALIVE uint32_t dcgridJsReadLength(uint32_t id) { return uint32_t(reads[id].data.size()); }
EMSCRIPTEN_KEEPALIVE void dcgridJsReadFree(uint32_t id) { reads.erase(id); }

}  // extern "C"
