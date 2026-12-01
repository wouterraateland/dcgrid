#pragma once
#include "data/sim_params.h"
#include <cuda_runtime.h>

extern __constant__ SimParams params;
void copySimParamsToDevice(SimParams &h_params);

/** Distance to solids in finest cells (a lower bound outside the domain). */
__device__ float solidDistance(const float3 &p);

/** Source rates at the center of a cell. */
__device__ float sourceDensityAt(const int &x, const int &y, const int &z,
                                 const int &scale = 1);
__device__ float3 sourceVelocityAt(const int &x, const int &y, const int &z,
                                   const int &scale = 1);

__device__ float getCellFluidity(const int &x, const int &y, const int &z,
                                 const int &scale = 1);

__device__ float3 velocityBndCond(const float3 &velocity, const int &x,
                                  const int &y, const int &z,
                                  const int &scale = 1);

__device__ float densityBndCond(const float &density, const int &x,
                                const int &y, const int &z,
                                const int &scale = 1);
