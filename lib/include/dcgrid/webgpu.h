/* WebGPU backend of DCGrid (native through Dawn or wgpu-native, and in the browser through
 * emdawnwebgpu). */
#ifndef DCGRID_WEBGPU_H_
#define DCGRID_WEBGPU_H_

#include <webgpu/webgpu.h>

#include "dcgrid.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Creates a simulation on a device the caller owns. The instance is used to process callbacks
 * (wgpuInstanceProcessEvents; wgpuDevicePoll on wgpu-native). WebGPU's default limits suffice (the
 * adaptive grid binds 8 storage buffers per shader stage, the uniform grid 6); large grids need the
 * adapter's storage buffer sizes (dcgridQueryLimitsWebGPU). Returns at once: pipelines
 * compile in the background; dcgridPoll until dcgridIsReady.
 */
DCGridResult dcgridCreateWebGPU(WGPUInstance instance, WGPUDevice device, const DCGridDesc* desc,
                                DCGridSimulation** sim);

/** What a device and a domain size allow (dcgridQueryLimitsWebGPU). */
typedef struct DCGridLimits {
  /**
   * Levels the adaptive grid gets for desc->size: each level halves the cells, needs a whole number
   * of cells along every axis and a block of 4³ cells along the smallest; at most 8.
   */
  uint32_t levels;
  /** Levels the smallest size would allow, and the smallest sizes at or above desc->size that get them. */
  uint32_t maxLevels;
  uint32_t paddedSize[3];
  /**
   * Adaptive grid: the blocks that cover the coarsest level (the least maxBlocks), and the most the
   * device's largest storage buffer holds (maxStorageBufferBindingSize and maxBufferSize).
   */
  uint32_t minBlocks, maxBlocks;
  /** Uniform grid: the most cells the device's largest storage buffer holds. */
  uint64_t maxCells;
  /** Storage buffers per shader stage the grid binds, and what the device allows. */
  uint32_t storageBuffers, deviceStorageBuffers;
} DCGridLimits;

/**
 * The levels a description's size gets and the largest grid the device allows, for its grid type
 * (fields of both grids are filled). Use it before creating a simulation to pick sizes and maxBlocks.
 */
DCGridResult dcgridQueryLimitsWebGPU(WGPUDevice device, const DCGridDesc* desc, DCGridLimits* limits);

/**
 * Records a resample of a field into a 3D texture the caller owns (r32float, rgba16float or
 * rgba32float, with the storage binding usage), texel centers spanning the domain. Submitted with
 * the next step, or by dcgridFlush.
 */
DCGridResult dcgridSampleFieldWebGPU(DCGridSimulation* sim, DCGridField field, WGPUTexture target);

/**
 * Solid `index` from a 3D texture the caller owns (r16float, or r32float on a device with the
 * float32-filterable feature; texture binding usage), filling `solid`'s placement (NULL: the whole
 * domain). The simulation keeps a reference and samples the texture when it steps and renders, so a
 * compute pass of the caller's can write it. After writing new distances, call dcgridPlaceSolid
 * (or this again) so the cells' fluidity follows. Do not destroy the texture while it is set.
 */
DCGridResult dcgridSetSolidTextureWebGPU(DCGridSimulation* sim, uint32_t index, WGPUTexture sdf,
                                         const DCGridSolid* solid);
/**
 * Source `index` from a 3D texture the caller owns: density per second (r16float or r32float) or
 * velocity in m/s² (xyz of rgba16float or rgba32float), filling `placement` (NULL: the whole
 * domain). 32-bit formats need the float32-filterable feature. Read at every step.
 */
DCGridResult dcgridSetSourceTextureWebGPU(DCGridSimulation* sim, uint32_t index, WGPUTexture volume,
                                          const DCGridPlacement* placement);

/** Submits recorded work (field samples) now. */
void dcgridFlush(DCGridSimulation* sim);

#ifdef __cplusplus
}
#endif

#endif  // DCGRID_WEBGPU_H_
