#include "api.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace {
thread_local std::string lastError;

struct ApiError : std::runtime_error {
  DCGridResult result;
  ApiError(DCGridResult r, const std::string& message) : std::runtime_error(message), result(r) {}
};
bool finite(const float* v, int n) {
  for (int i = 0; i < n; i++)
    if (!std::isfinite(v[i])) return false;
  return true;
}
}  // namespace

void validatePlacement(const DCGridPlacement& p) {
  if (!finite(p.center, 3) || !finite(p.size, 3) || !finite(p.rotation, 4))
    throw std::invalid_argument("Placements need finite numbers");
  const bool whole = p.size[0] == 0 && p.size[1] == 0 && p.size[2] == 0;
  if (!whole && !(p.size[0] > 0 && p.size[1] > 0 && p.size[2] > 0))
    throw std::invalid_argument("A placement's size is positive along every axis, or zero for the whole domain");
}

void validateSolid(const DCGridSolid& s) {
  validatePlacement(s.placement);
  if (!finite(s.velocity, 3) || !finite(s.angularVelocity, 3)) throw std::invalid_argument("Solid velocities need finite numbers");
}

const DCGridChainedStruct* findChained(const DCGridChainedStruct* chain, DCGridSType type,
                                       std::initializer_list<DCGridSType> allowed, const char* what) {
  const DCGridChainedStruct* found = nullptr;
  int length = 0;
  for (const DCGridChainedStruct* c = chain; c; c = c->next) {
    if (++length > 64) throw std::invalid_argument(std::string("The chain of ") + what + " is too long (a loop?)");
    if (std::find(allowed.begin(), allowed.end(), c->sType) == allowed.end())
      throw std::invalid_argument(std::string(what) + " cannot chain a struct of sType " + std::to_string(uint32_t(c->sType)));
    if (c->sType != type) continue;
    if (found) throw std::invalid_argument(std::string(what) + " chains sType " + std::to_string(uint32_t(type)) + " twice");
    found = c;
  }
  return found;
}

const DCGridWeatherDesc* weatherDesc(const DCGridDesc& d) {
  for (const DCGridChainedStruct* c = d.nextInChain; c; c = c->next)
    if (c->sType == DCGRID_STYPE_WEATHER_DESC) return reinterpret_cast<const DCGridWeatherDesc*>(c);
  return nullptr;
}

const DCGridWeatherDesc& weatherOf(const DCGridDesc& d) {
  static const DCGridWeatherDesc defaults = [] {
    DCGridWeatherDesc w;
    dcgridWeatherDescDefaults(&w);
    return w;
  }();
  const DCGridWeatherDesc* w = weatherDesc(d);
  return w ? *w : defaults;
}

void validateField(const DCGridDesc& desc, DCGridField field) {
  if (field < DCGRID_FIELD_SCALAR_0) return;
  if (field < DCGRID_FIELD_SCALAR_0 + DCGRID_MAX_SCALARS) {
    if (field - DCGRID_FIELD_SCALAR_0 >= desc.scalarCount)
      throw std::invalid_argument("The simulation has " + std::to_string(desc.scalarCount) + " extra scalar fields");
    return;
  }
  if (field >= DCGRID_FIELD_TEMPERATURE && field <= DCGRID_FIELD_RAIN) {
    if (!hasWeather(desc)) throw std::invalid_argument("Weather fields need the weather extension");
    return;
  }
  throw std::invalid_argument("Unknown field " + std::to_string(uint32_t(field)));
}

void setLastError(const std::string& message) { lastError = message; }

void checked(DCGridResult result) {
  if (result == DCGRID_SUCCESS) return;
  const std::string message = lastError;
  switch (result) {
    case DCGRID_ERROR_INVALID_ARGUMENT: throw std::invalid_argument(message);
    case DCGRID_ERROR_UNSUPPORTED: throw Unsupported(message);
    case DCGRID_ERROR_NOT_READY: throw NotReady(message);
    default: throw std::runtime_error(message);
  }
}

extern "C" {

void dcgridWeatherDescDefaults(DCGridWeatherDesc* w) {
  if (!w) return;
  *w = DCGridWeatherDesc{};
  w->chain.sType = DCGRID_STYPE_WEATHER_DESC;
  w->terrain = DCGRID_TERRAIN_HILL;
  w->emitHeat = 2;
  w->emitRelativeHumidity = 1;
}

void dcgridDescDefaults(DCGridDesc* d) {
  if (!d) return;
  *d = DCGridDesc{};
  d->size[0] = d->size[1] = d->size[2] = 128;
  d->cellSize = 10000.f / 128;
  d->grid = DCGRID_GRID_ADAPTIVE;
  d->maxBlocks = 40000;
  d->criterion = DCGRID_CRITERION_VORTICITY;
  const float focus[4] = {.5f, .5f, .5f, 0};
  std::copy(focus, focus + 4, d->focus);
  d->densityScale = .002f;
  d->dt = 3;
  for (DCGridFace& f : d->faces) f = {DCGRID_FACE_NO_SLIP, {0, 0, 0}, 0};
}

const char* dcgridGetLastError(void) { return lastError.c_str(); }

void dcgridDestroy(DCGridSimulation* sim) { delete sim; }

void dcgridPoll(DCGridSimulation* sim) {
  if (!sim) return;
  guard([&] { sim->poll(); });
}

int dcgridIsReady(const DCGridSimulation* sim) { return sim && sim->ready() ? 1 : 0; }

DCGridResult dcgridGetStatus(const DCGridSimulation* sim) {
  if (!sim) return DCGRID_ERROR_INVALID_ARGUMENT;
  const std::string error = sim->error();
  if (!error.empty()) {
    setLastError(error);
    return DCGRID_ERROR_DEVICE;
  }
  return sim->ready() ? DCGRID_SUCCESS : DCGRID_ERROR_NOT_READY;
}

DCGridResult dcgridReset(DCGridSimulation* sim) {
  return guard([&] {
    if (!sim) throw std::invalid_argument("No simulation");
    sim->reset();
  });
}

DCGridResult dcgridStep(DCGridSimulation* sim) {
  return guard([&] {
    if (!sim) throw std::invalid_argument("No simulation");
    if (!sim->error().empty()) throw std::runtime_error(sim->error());
    if (!sim->step()) throw NotReady("The simulation is building or resetting");
  });
}

uint32_t dcgridStepsInFlight(DCGridSimulation* sim) { return sim ? sim->stepsInFlight() : 0; }

void dcgridGetStepParams(const DCGridSimulation* sim, DCGridStepParams* p) {
  if (!sim || !p) return;
  const DCGridDesc& d = sim->desc();
  DCGridChainedStruct* chain = p->nextInChain;
  *p = DCGridStepParams{};
  p->nextInChain = chain;
  // Fills the chained structs it knows
  for (DCGridChainedStruct* c = chain; c; c = c->next) {
    if (c->sType != DCGRID_STYPE_WEATHER_STEP_PARAMS) continue;
    auto* w = reinterpret_cast<DCGridWeatherStepParams*>(c);
    const DCGridWeatherDesc& weather = weatherOf(d);
    std::copy(weather.wind, weather.wind + 2, w->wind);
    w->emitHeat = weather.emitHeat;
    w->emitRelativeHumidity = weather.emitRelativeHumidity;
  }
  p->dt = d.dt;
  p->criterion = d.criterion;
  std::copy(d.focus, d.focus + 4, p->focus);
  p->focusCount = d.focusCount;
  std::copy(&d.focusPoints[0][0], &d.focusPoints[0][0] + 4 * DCGRID_MAX_FOCUS_POINTS, &p->focusPoints[0][0]);
  std::copy(d.criterionWeights, d.criterionWeights + DCGRID_CRITERION_COUNT, p->criterionWeights);
  p->densityScale = d.densityScale;
  std::copy(d.faces, d.faces + 6, p->faces);
  p->vorticityConfinement = d.vorticityConfinement;
  std::copy(d.scalars, d.scalars + DCGRID_MAX_SCALARS, p->scalars);
  p->densityBuoyancy = d.densityBuoyancy;
  p->advection = d.advection;
  std::copy(d.userParams, d.userParams + 16, p->userParams);
  p->pressureSmoothing = d.pressureSmoothing;
  p->pressureCoarseSmoothing = d.pressureCoarseSmoothing;
  p->densityDissipation = d.densityDissipation;
}

DCGridResult dcgridSetStepParams(DCGridSimulation* sim, const DCGridStepParams* p) {
  return guard([&] {
    if (!sim || !p) throw std::invalid_argument("dcgridSetStepParams needs a simulation and parameters");
    DCGridFace before[6];
    std::copy(sim->desc().faces, sim->desc().faces + 6, before);
    sim->setStepParams(*p);
    for (uint32_t f = 0; f < 6; f++) {
      if (sim->sceneInflowMap[f] < 0) continue;
      const DCGridFace& now = sim->desc().faces[f];
      if (now.type != DCGRID_FACE_INFLOW) {
        sim->setInflowMap(f, nullptr);
        sim->sceneInflowMap[f] = -1;
      } else if (std::memcmp(&now, &before[f], sizeof now) != 0) {
        refreshSceneInflowMap(sim, f);
      }
    }
  });
}

DCGridResult dcgridSetSolid(DCGridSimulation* sim, uint32_t index, const DCGridHostVolume* sdf, const DCGridSolid* solid) {
  return guard([&] {
    if (!sim) throw std::invalid_argument("No simulation");
    if (index >= DCGRID_MAX_SOLIDS) throw std::invalid_argument("Solids are numbered 0 to " + std::to_string(DCGRID_MAX_SOLIDS - 1));
    if (solid) validateSolid(*solid);
    sim->setSolid(index, sdf, solid);
  });
}

DCGridResult dcgridPlaceSolid(DCGridSimulation* sim, uint32_t index, const DCGridSolid* solid) {
  return guard([&] {
    if (!sim || !solid) throw std::invalid_argument("dcgridPlaceSolid needs a simulation and a solid");
    if (index >= DCGRID_MAX_SOLIDS) throw std::invalid_argument("Solids are numbered 0 to " + std::to_string(DCGRID_MAX_SOLIDS - 1));
    validateSolid(*solid);
    sim->placeSolid(index, *solid);
  });
}

DCGridResult dcgridSetSource(DCGridSimulation* sim, uint32_t index, const DCGridHostVolume* volume,
                             const DCGridPlacement* placement) {
  return guard([&] {
    if (!sim) throw std::invalid_argument("No simulation");
    if (index >= DCGRID_MAX_SOURCES) throw std::invalid_argument("Sources are numbered 0 to " + std::to_string(DCGRID_MAX_SOURCES - 1));
    if (placement) validatePlacement(*placement);
    sim->setSource(index, volume, placement);
  });
}

DCGridResult dcgridSetSourceField(DCGridSimulation* sim, uint32_t index, uint32_t field) {
  return guard([&] {
    if (!sim) throw std::invalid_argument("No simulation");
    if (index >= DCGRID_MAX_SOURCES) throw std::invalid_argument("Sources are numbered 0 to " + std::to_string(DCGRID_MAX_SOURCES - 1));
    if (field > sim->desc().scalarCount && field != DCGRID_SOURCE_FIELD_SCORE)
      throw std::invalid_argument("Source fields are 0 (density) to " + std::to_string(sim->desc().scalarCount) +
                                  " (the extra scalar fields), or DCGRID_SOURCE_FIELD_SCORE");
    sim->setSourceField(index, field);
  });
}

DCGridResult dcgridPlaceSource(DCGridSimulation* sim, uint32_t index, const DCGridPlacement* placement) {
  return guard([&] {
    if (!sim || !placement) throw std::invalid_argument("dcgridPlaceSource needs a simulation and a placement");
    if (index >= DCGRID_MAX_SOURCES) throw std::invalid_argument("Sources are numbered 0 to " + std::to_string(DCGRID_MAX_SOURCES - 1));
    validatePlacement(*placement);
    sim->placeSource(index, *placement);
  });
}

DCGridResult dcgridUpdateSolid(DCGridSimulation* sim, uint32_t index, const uint32_t offset[3],
                               const DCGridHostVolume* region) {
  return guard([&] {
    if (!sim || !offset || !region) throw std::invalid_argument("dcgridUpdateSolid needs a simulation, an offset and a region");
    if (index >= DCGRID_MAX_SOLIDS) throw std::invalid_argument("Solids are numbered 0 to " + std::to_string(DCGRID_MAX_SOLIDS - 1));
    sim->updateSolid(index, offset, *region);
  });
}

DCGridResult dcgridUpdateSource(DCGridSimulation* sim, uint32_t index, const uint32_t offset[3],
                                const DCGridHostVolume* region) {
  return guard([&] {
    if (!sim || !offset || !region) throw std::invalid_argument("dcgridUpdateSource needs a simulation, an offset and a region");
    if (index >= DCGRID_MAX_SOURCES) throw std::invalid_argument("Sources are numbered 0 to " + std::to_string(DCGRID_MAX_SOURCES - 1));
    sim->updateSource(index, offset, *region);
  });
}

DCGridResult dcgridSetTerrain(DCGridSimulation* sim, const DCGridTerrainMap* t) {
  return guard([&] {
    if (!sim) throw std::invalid_argument("No simulation");
    if (!hasWeather(sim->desc())) throw std::invalid_argument("Terrains need the weather extension");
    if (t) {
      if (!t->height) throw std::invalid_argument("A terrain needs heights");
      if (t->size[0] < 2 || t->size[1] < 2 || t->size[0] > 8192 || t->size[1] > 8192)
        throw std::invalid_argument("A terrain has 2 to 8192 samples along x and z");
      const size_t n = size_t(t->size[0]) * t->size[1];
      for (const float* map : {t->height, t->fuel, t->humidity, t->heat})
        if (map && !finite(map, int(n))) throw std::invalid_argument("Terrain maps need finite numbers");
    }
    sim->setTerrain(t);
  });
}

DCGridResult dcgridSetSolids(DCGridSimulation* sim, const DCGridHostVolume* sdf) {
  return guard([&] {
    if (!sim) throw std::invalid_argument("No simulation");
    sim->setSolids(sdf);
  });
}

DCGridResult dcgridSetSources(DCGridSimulation* sim, const DCGridHostVolume* density, const DCGridHostVolume* velocity) {
  return guard([&] {
    if (!sim) throw std::invalid_argument("No simulation");
    sim->setSources(density, velocity);
  });
}

DCGridResult dcgridSetInflowMap(DCGridSimulation* sim, uint32_t face, const float* values) {
  return guard([&] {
    if (!sim) throw std::invalid_argument("No simulation");
    if (face >= 6) throw std::invalid_argument("Faces are numbered 0 to 5");
    if (values && sim->desc().faces[face].type != DCGRID_FACE_INFLOW)
      throw std::invalid_argument("Inflow maps are for inflow faces");
    sim->setInflowMap(face, values);
    sim->sceneInflowMap[face] = -1;
  });
}

DCGridResult dcgridReadField(DCGridSimulation* sim, DCGridField field, const uint32_t size[3],
                             DCGridFieldCallback callback, void* userdata) {
  return guard([&] {
    if (!sim || !size || !callback) throw std::invalid_argument("dcgridReadField needs a simulation, a size and a callback");
    for (int i = 0; i < 3; i++)
      if (size[i] < 1 || size[i] > 2048) throw std::invalid_argument("A read field needs 1 to 2048 texels per axis");
    validateField(sim->desc(), field);
    sim->readField(field, size, callback, userdata);
  });
}

DCGridResult dcgridSetFields(DCGridSimulation* sim, const DCGridHostVolume* density, const DCGridHostVolume* velocity) {
  return guard([&] {
    if (!sim) throw std::invalid_argument("No simulation");
    sim->setFields(density, velocity);
  });
}

DCGridResult dcgridSaveState(DCGridSimulation* sim, DCGridStateCallback callback, void* userdata) {
  return guard([&] {
    if (!sim || !callback) throw std::invalid_argument("dcgridSaveState needs a simulation and a callback");
    sim->saveState(callback, userdata);
  });
}

DCGridResult dcgridLoadState(DCGridSimulation* sim, const void* data, uint64_t size) {
  return guard([&] {
    if (!sim || !data) throw std::invalid_argument("dcgridLoadState needs a simulation and a state");
    sim->loadState(data, size);
  });
}

void dcgridGetStats(const DCGridSimulation* sim, DCGridStats* stats) {
  if (!sim || !stats) return;
  *stats = DCGridStats{};
  sim->stats(*stats);
}

}  // extern "C"
