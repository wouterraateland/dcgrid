// Builds the initial terrain surface buffer for the weather scenes.
#pragma once

#include <vector>

#include "params.h"

constexpr int S_FIELDS = 19;

int mipmapCells2d(int w, int h);

/** A terrain of the caller's, resampled to one value per finest column (gx × gz, x fastest). */
struct TerrainMaps {
  std::vector<float> height;
  /** Factors on the default fuel, ground humidity and ground heat; empty for the defaults. */
  std::vector<float> fuel, humidity, heat;
};

/** Resamples a terrain map (samples on the footprint's corners) to the finest columns. */
TerrainMaps resampleTerrain(const DCGridTerrainMap& map, int gx, int gz);

/**
 * Initial surface buffer for a weather scene on a gx × gz grid with base resolution d: the terrain
 * of `custom`, or the procedural one of `w.terrain`.
 */
std::vector<float> buildSurface(const DCGridWeatherDesc& w, int gx, int gz, float cellSize, const TerrainMaps* custom = nullptr);
