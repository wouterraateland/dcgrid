// Preset scenes (scenes.json) as helpers over the volume API: descriptions, solid distance volumes,
// inflow maps and render colors.
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "api.h"
#include "layout.h"

const std::vector<nlohmann::json>& scenes() {
  static const std::vector<nlohmann::json> list =
      nlohmann::json::parse(embeddedFile("scenes.json")).get<std::vector<nlohmann::json>>();
  return list;
}

namespace {
using nlohmann::json;



const json& sceneAt(uint32_t scene) {
  if (scene >= scenes().size()) throw std::invalid_argument("Unknown scene " + std::to_string(scene));
  return scenes()[scene];
}

DCGridFaceType faceType(const std::string& name) {
  if (name == "no_slip") return DCGRID_FACE_NO_SLIP;
  if (name == "free_slip") return DCGRID_FACE_FREE_SLIP;
  if (name == "inflow") return DCGRID_FACE_INFLOW;
  if (name == "outflow") return DCGRID_FACE_OUTFLOW;
  if (name == "wind") return DCGRID_FACE_WIND;
  throw std::invalid_argument("Unknown face type \"" + name + "\" in scenes.json");
}

const char* FACE_NAMES[6] = {"-x", "+x", "-y", "+y", "-z", "+z"};

float bump(float ux, float uz, float cx, float cz, float width) {
  const float dx = ux - cx, dz = uz - cz;
  return std::exp(-(dx * dx + dz * dz) / width);
}

/** Terrain height in cells for the hills scene. */
float hillHeight(float x, float z, const uint32_t* g) {
  const float ux = x / float(g[0]), uz = z / float(g[2]);
  // Gentle ripples that fade out towards the domain edges
  const float t = std::clamp(std::min(std::min(ux, 1 - ux), std::min(uz, 1 - uz)) / .1f, 0.f, 1.f);
  const float edge = t * t * (3 - 2 * t);
  const float h = .55f * bump(ux, uz, .32f, .5f, .012f) + .4f * bump(ux, uz, .55f, .28f, .008f) +
                  .5f * bump(ux, uz, .62f, .72f, .01f) + .3f * bump(ux, uz, .82f, .45f, .015f) +
                  edge * .03f * (1 + std::sin(ux * 31) * std::sin(uz * 23 + 1));
  return float(g[1]) * std::max(h, 0.f);
}

/** Signed distance volume (meters) of a scene's solid, at up to 257 voxels along the longest axis. */
std::vector<float> solidVolume(const json& solid, const DCGridDesc& d, uint32_t size[3]) {
  const uint32_t* g = d.size;
  const uint32_t factor = std::max(1u, (*std::max_element(g, g + 3) + 255) / 256);
  // Voxels on the domain's corners, at most `factor` cells apart
  for (int i = 0; i < 3; i++) size[i] = (g[i] + factor - 1) / factor + 1;
  const std::string type = solid.at("type");
  std::vector<float> sdf(size_t(size[0]) * size[1] * size[2]);
  for (uint32_t k = 0; k < size[2]; k++)
    for (uint32_t j = 0; j < size[1]; j++)
      for (uint32_t i = 0; i < size[0]; i++) {
        // Voxel position in finest cells
        const float p[3] = {float(i) / (size[0] - 1) * g[0], float(j) / (size[1] - 1) * g[1],
                            float(k) / (size[2] - 1) * g[2]};
        float cells;
        if (type == "sphere") {
          float r2 = 0;
          for (int a = 0; a < 3; a++) {
            const float c = float(solid.at("center")[a]) * float(g[a]);
            r2 += (p[a] - c) * (p[a] - c);
          }
          cells = std::sqrt(r2) - float(solid.at("radius")) / d.cellSize;
        } else if (type == "hills") {
          // A conservative distance bound for the height field
          cells = (p[1] - hillHeight(p[0], p[2], g)) * .6f;
        } else {
          throw std::invalid_argument("Unknown solid \"" + type + "\" in scenes.json");
        }
        sdf[(size_t(k) * size[1] + j) * size[0] + i] = cells * d.cellSize;
      }
  return sdf;
}

/** Inflow map of a face: 4 floats (velocity, density) per finest cell of the face. */
std::vector<float> inflowMap(const json& face, uint32_t f, const DCGridDesc& d) {
  const json& map = face.at("map");
  const std::string type = map.at("type");
  const uint32_t* g = d.size;
  const uint32_t u = f / 2 == 0 ? g[1] : g[0], v = f / 2 == 2 ? g[1] : g[2];
  const DCGridFace& value = d.faces[f];
  std::vector<float> out(size_t(4) * u * v, 0.f);
  for (uint32_t b = 0; b < v; b++)
    for (uint32_t a = 0; a < u; a++) {
      float* t = &out[4 * (size_t(b) * u + a)];
      bool velocity, density;
      if (type == "disk") {
        // A disk at the center of the face
        const float du = float(a) - .5f * u, dv = float(b) - .5f * v;
        velocity = density = std::sqrt(du * du + dv * dv) < float(map.at("radius")) / d.cellSize;
      } else if (type == "smoke_band") {
        // Wind over the whole face; smoke through stripes low on it (x faces: a is y, b is z)
        const float fy = (a + .5f) / u, fz = (b + .5f) / v;
        velocity = true;
        density = fy < .35f && std::abs(fz - .5f) < .3f && (fz * 5 - std::floor(fz * 5)) < .5f;
      } else {
        throw std::invalid_argument("Unknown inflow map \"" + type + "\" in scenes.json");
      }
      if (velocity)
        for (int c = 0; c < 3; c++) t[c] = value.velocity[c];
      if (density) t[3] = value.density;
    }
  return out;
}
}  // namespace

extern "C" {

uint32_t dcgridSceneCount(void) { return uint32_t(scenes().size()); }

const char* dcgridSceneName(uint32_t scene) {
  if (scene >= scenes().size()) return nullptr;
  static std::vector<std::string> names;
  if (names.empty())
    for (const json& s : scenes()) names.push_back(s.at("name"));
  return names[scene].c_str();
}

DCGridResult dcgridSceneDescribe(uint32_t scene, uint32_t resolution, DCGridDesc* desc, DCGridSceneView* view) {
  return guard([&] {
    if (!desc || resolution < 8) throw std::invalid_argument("dcgridSceneDescribe needs a description and a resolution of 8 or more");
    const json& s = sceneAt(scene);
    DCGridDesc d;
    dcgridDescDefaults(&d);
    d.grid = desc->grid;
    d.maxBlocks = desc->maxBlocks;
    d.criterion = desc->criterion;
    d.densityScale = desc->densityScale;
    for (int i = 0; i < 3; i++) d.size[i] = uint32_t(std::lround(float(s.at("shape")[i]) * float(resolution)));
    // The scene's length per unit of its shape: 10 km unless it says otherwise
    const float extent = s.value("extent", 10000.f);
    d.cellSize = extent / float(resolution);
    if (s.contains("dt")) d.dt = s["dt"];
    for (int i = 0; i < 4; i++) d.focus[i] = s.at("focus")[i];
    if (s.contains("faces"))
      for (int f = 0; f < 6; f++) {
        if (!s["faces"].contains(FACE_NAMES[f])) continue;
        const json& face = s["faces"][FACE_NAMES[f]];
        d.faces[f].type = faceType(face.at("type"));
        if (face.contains("velocity"))
          for (int i = 0; i < 3; i++) d.faces[f].velocity[i] = face["velocity"][i];
        if (face.contains("density")) d.faces[f].density = face["density"];
      }
    d.vorticityConfinement = s.value("vorticityConfinement", 0.f);
    if (s.contains("weather")) {
      // The caller's weather struct, or the library's (constant per scene)
      static const std::vector<DCGridWeatherDesc> presets = [] {
        std::vector<DCGridWeatherDesc> out(scenes().size());
        for (size_t i = 0; i < out.size(); i++) {
          dcgridWeatherDescDefaults(&out[i]);
          if (!scenes()[i].contains("weather")) continue;
          const json& w = scenes()[i]["weather"];
          const std::string terrain = w.at("terrain");
          if (terrain != "hill" && terrain != "mountain") throw std::invalid_argument("Unknown terrain \"" + terrain + "\"");
          out[i].terrain = terrain == "hill" ? DCGRID_TERRAIN_HILL : DCGRID_TERRAIN_MOUNTAIN;
          out[i].ignite = w.at("ignite") ? 1 : 0;
          out[i].wind[0] = w.at("wind")[0];
          out[i].wind[1] = w.at("wind")[1];
          out[i].emitHeat = w.at("emitHeat");
          out[i].emitRelativeHumidity = w.at("emitRelativeHumidity");
        }
        return out;
      }();
      if (const DCGridWeatherDesc* own = weatherDesc(*desc)) {
        auto* target = const_cast<DCGridWeatherDesc*>(own);
        DCGridChainedStruct* next = target->chain.next;
        *target = presets[scene];
        target->chain.next = next;
        d.nextInChain = desc->nextInChain;
      } else {
        d.nextInChain = &presets[scene].chain;
      }
    }
    *desc = d;
    if (view) {
      for (int i = 0; i < 3; i++) view->shape[i] = s.at("shape")[i];
      view->extent = extent;
      const json& c = s.at("camera");
      view->yaw = c.at("yaw");
      view->pitch = c.at("pitch");
      view->zoom = c.at("zoom");
    }
  });
}

DCGridResult dcgridSceneApply(DCGridSimulation* sim, uint32_t scene) {
  return guard([&] {
    if (!sim) throw std::invalid_argument("No simulation");
    const json& s = sceneAt(scene);
    const DCGridDesc& d = sim->desc();
    if (s.contains("solid")) {
      DCGridHostVolume v{};
      std::vector<float> sdf = solidVolume(s["solid"], d, v.size);
      v.channels = 1;
      v.data = sdf.data();
      checked(dcgridSetSolids(sim, &v));
    } else {
      checked(dcgridSetSolids(sim, nullptr));
    }
    checked(dcgridSetSources(sim, nullptr, nullptr));
    for (uint32_t f = 0; f < 6; f++) {
      const json* face = s.contains("faces") && s["faces"].contains(FACE_NAMES[f]) ? &s["faces"][FACE_NAMES[f]] : nullptr;
      if (face && face->contains("map")) {
        std::vector<float> map = inflowMap(*face, f, d);
        checked(dcgridSetInflowMap(sim, f, map.data()));
        sim->sceneInflowMap[f] = int(scene);
      } else {
        checked(dcgridSetInflowMap(sim, f, nullptr));
      }
    }
  });
}

}  // extern "C"

void refreshSceneInflowMap(DCGridSimulation* sim, uint32_t face) {
  const json& s = sceneAt(uint32_t(sim->sceneInflowMap[face]));
  std::vector<float> map = inflowMap(s["faces"][FACE_NAMES[face]], face, sim->desc());
  sim->setInflowMap(face, map.data());
}
