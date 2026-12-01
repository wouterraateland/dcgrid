// Shared implementation of the C API (include/dcgrid/dcgrid.h): the backend interface behind the
// opaque DCGridSimulation, and error handling.
#pragma once

// By path: in the CUDA build, dcgrid/dcgrid.h also names the CUDA grid (cuda/src/dcgrid/dcgrid.h)
#include "../include/dcgrid/dcgrid.h"

#include <nlohmann/json.hpp>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

/** The backend does not implement a feature (DCGRID_ERROR_UNSUPPORTED). */
struct Unsupported : std::runtime_error {
  using std::runtime_error::runtime_error;
};

/** Not ready yet (DCGRID_ERROR_NOT_READY). */
struct NotReady : std::runtime_error {
  using std::runtime_error::runtime_error;
};

/** A simulation backend (WebGPU or CUDA). */
struct DCGridSimulation {
  virtual ~DCGridSimulation() = default;
  virtual void poll() = 0;
  virtual bool ready() const = 0;
  /** The error that stopped the simulation, or empty. */
  virtual std::string error() const = 0;
  virtual void reset() = 0;
  /** Records and submits a step; false if not ready. */
  virtual bool step() = 0;
  virtual uint32_t stepsInFlight() = 0;
  virtual const DCGridDesc& desc() const = 0;
  virtual void setStepParams(const DCGridStepParams& params) = 0;
  virtual void setSolids(const DCGridHostVolume* sdf) = 0;
  virtual void setSources(const DCGridHostVolume* density, const DCGridHostVolume* velocity) = 0;
  /** Solid and source slots with placements (validated by the API layer). */
  virtual void setSolid(uint32_t, const DCGridHostVolume*, const DCGridSolid*) {
    throw Unsupported("This backend has a single solid volume (dcgridSetSolids)");
  }
  virtual void placeSolid(uint32_t, const DCGridSolid&) {
    throw Unsupported("This backend has a single solid volume (dcgridSetSolids)");
  }
  virtual void setSource(uint32_t, const DCGridHostVolume*, const DCGridPlacement*) {
    throw Unsupported("This backend has whole-domain sources only (dcgridSetSources)");
  }
  virtual void placeSource(uint32_t, const DCGridPlacement&) {
    throw Unsupported("This backend has whole-domain sources only (dcgridSetSources)");
  }
  virtual void setSourceField(uint32_t, uint32_t field) {
    if (field != 0) throw Unsupported("This backend has no extra scalar fields");
  }
  virtual void updateSolid(uint32_t, const uint32_t*, const DCGridHostVolume&) {
    throw Unsupported("This backend cannot update part of a solid");
  }
  virtual void updateSource(uint32_t, const uint32_t*, const DCGridHostVolume&) {
    throw Unsupported("This backend cannot update part of a source");
  }
  virtual void setTerrain(const DCGridTerrainMap*) { throw Unsupported("This backend has no weather terrain"); }
  virtual void setInflowMap(uint32_t face, const float* values) = 0;
  virtual void setFields(const DCGridHostVolume*, const DCGridHostVolume*) {
    throw Unsupported("This backend cannot set fields");
  }
  virtual void saveState(DCGridStateCallback, void*) { throw Unsupported("This backend cannot save its state"); }
  virtual void loadState(const void*, uint64_t) { throw Unsupported("This backend cannot load a state"); }
  /** Reads a field back (validated by the API layer); calls `callback` now or from poll(). */
  virtual void readField(DCGridField, const uint32_t*, DCGridFieldCallback, void*) {
    throw Unsupported("This backend cannot read fields back");
  }
  virtual void stats(DCGridStats& stats) const = 0;

  /**
   * Per face, the preset scene whose inflow map it uses (dcgridSceneApply), or -1. Such maps follow
   * the face's velocity and density when dcgridSetStepParams changes them; maps set by the caller
   * (dcgridSetInflowMap) are kept as given.
   */
  int sceneInflowMap[6] = {-1, -1, -1, -1, -1, -1};
};

void setLastError(const std::string& message);

/** Runs f, turning exceptions into a result and the last error. */
template <typename F>
DCGridResult guard(F&& f) {
  try {
    f();
    return DCGRID_SUCCESS;
  } catch (const std::invalid_argument& e) {
    setLastError(e.what());
    return DCGRID_ERROR_INVALID_ARGUMENT;
  } catch (const Unsupported& e) {
    setLastError(e.what());
    return DCGRID_ERROR_UNSUPPORTED;
  } catch (const NotReady& e) {
    setLastError(e.what());
    return DCGRID_ERROR_NOT_READY;
  } catch (const std::exception& e) {
    setLastError(e.what());
    return DCGRID_ERROR_DEVICE;
  }
}

/**
 * The struct of `type` in an extension chain, or null. Throws std::invalid_argument for a type not
 * in `allowed` or twice (`what` names the struct the chain belongs to).
 */
const DCGridChainedStruct* findChained(const DCGridChainedStruct* chain, DCGridSType type,
                                       std::initializer_list<DCGridSType> allowed, const char* what);
/** The weather extension's description (a validated chain), or null. */
const DCGridWeatherDesc* weatherDesc(const DCGridDesc& d);
inline bool hasWeather(const DCGridDesc& d) { return weatherDesc(d) != nullptr; }
/** Its settings, or the defaults without the extension. */
const DCGridWeatherDesc& weatherOf(const DCGridDesc& d);

/** Throws std::invalid_argument for a field the simulation does not have. */
void validateField(const DCGridDesc& desc, DCGridField field);

/** Throw std::invalid_argument for placements and solids the backends cannot use. */
void validatePlacement(const DCGridPlacement& placement);
void validateSolid(const DCGridSolid& solid);

/** Throws if a nested API call failed (keeping its message). */
void checked(DCGridResult result);

/** The preset scenes (scenes.json). */
const std::vector<nlohmann::json>& scenes();

/** Uploads a face's preset-scene inflow map again from its current velocity and density. */
void refreshSceneInflowMap(DCGridSimulation* sim, uint32_t face);
