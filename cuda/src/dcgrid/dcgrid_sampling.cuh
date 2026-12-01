// Grid sampling for the raymarcher and field output: sampleCoarse (the cell containing pos) and
// samplePrecise (trilinear), filling a MarchAux.
#pragma once
#include "dcgrid.h"
#include "dcgrid_utils.cuh"
#include "raymarching.cuh"
#include "utils/grid_math.cuh"

inline __device__ void sampleCoarse(DCGrid *grid, const float3 &pos,
                                    MarchAux &aux) {
  aux.ipos = clampPos(make_int3(floorf(pos)));
  uint8_t level = 0;
  const size_t blockIndex = getBlockIndexDeep(grid, aux.ipos, level);
  aux.cellIndices[0] = DCGrid::blockV * blockIndex +
                       SPREAD(aux.ipos.x % DCGrid::blockW, 2) +
                       SPREAD(aux.ipos.y % DCGrid::blockW, 1) +
                       SPREAD(aux.ipos.z % DCGrid::blockW, 0);
  aux.cellIndices[1] = aux.cellIndices[0];
  aux.cellIndices[2] = aux.cellIndices[0];
  aux.cellIndices[3] = aux.cellIndices[0];
  aux.cellIndices[4] = aux.cellIndices[0];
  aux.cellIndices[5] = aux.cellIndices[0];
  aux.cellIndices[6] = aux.cellIndices[0];
  aux.cellIndices[7] = aux.cellIndices[0];
  aux.scale = 1 << level;
  aux.density = grid->density[aux.cellIndices[0]];
}

inline __device__ void samplePrecise(DCGrid *grid, const float3 &pos,
                                     MarchAux &aux) {
  aux.ipos = clampPos(make_int3(floorf(pos)));
  uint8_t level = 0;
  const size_t blockIndex = getBlockIndexDeep(grid, aux.ipos, level);
  aux.scale = 1 << level;

  const float scaleInv = 1.f / aux.scale;
  const float x = pos.x * scaleInv - .5f;
  const float y = pos.y * scaleInv - .5f;
  const float z = pos.z * scaleInv - .5f;
  const float xf = floorf(x), yf = floorf(y), zf = floorf(z);

  aux.fraction.x = x - xf;
  aux.fraction.y = y - yf;
  aux.fraction.z = z - zf;

  const int3 &bpos = grid->blockPositions[blockIndex];
  const size_t d = DCGrid::apronA * (xf + 1 - bpos.x) +
                   DCGrid::apronW * (yf + 1 - bpos.y) + (zf + 1 - bpos.z);
  const size_t *apronIndices =
      grid->cellIndices + DCGrid::apronV * blockIndex + d;

  aux.cellIndices[0] = apronIndices[0];
  aux.cellIndices[1] = apronIndices[1];
  aux.cellIndices[2] = apronIndices[DCGrid::apronW];
  aux.cellIndices[3] = apronIndices[DCGrid::apronW + 1];
  aux.cellIndices[4] = apronIndices[DCGrid::apronA];
  aux.cellIndices[5] = apronIndices[DCGrid::apronA + 1];
  aux.cellIndices[6] = apronIndices[DCGrid::apronA + DCGrid::apronW];
  aux.cellIndices[7] = apronIndices[DCGrid::apronA + DCGrid::apronW + 1];
  aux.density = aux.interpolate(grid->density);
}
