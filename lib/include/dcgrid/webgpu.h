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
 * (wgpuInstanceProcessEvents; wgpuDevicePoll on wgpu-native). The device needs the adapter's
 * storage buffer limit (10 per shader stage for the adaptive grid). Returns at once: pipelines
 * compile in the background; dcgridPoll until dcgridIsReady.
 */
DCGridResult dcgridCreateWebGPU(WGPUInstance instance, WGPUDevice device, const DCGridDesc* desc,
                                DCGridSimulation** sim);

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
