// Port of web/src/weather.ts: builds the initial terrain surface buffer for the weather scenes.
#pragma once

#include <vector>

#include "params.h"

constexpr int S_FIELDS = 19;

int mipmapCells2d(int w, int h);

/** Initial surface buffer for a weather scene on a gx × gz grid with base resolution d. */
std::vector<float> buildSurface(const WeatherSettings& w, int gx, int gz, int d);
