/* CUDA backend of DCGrid (cuda/, built with CMake where the CUDA toolkit is available): the core
 * smoke solver behind the same API. The weather extension and the render module are WebGPU only
 * (DCGRID_ERROR_UNSUPPORTED). Simulations are ready as soon as they are created; steps launch on the
 * default stream. All simulations share one constant parameter block on the device, so do not
 * record into two CUDA simulations from different threads at once. */
#ifndef DCGRID_CUDA_H_
#define DCGRID_CUDA_H_

#include "dcgrid.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Creates a simulation on a CUDA device (cudaSetDevice ordinal). */
DCGridResult dcgridCreateCUDA(int deviceOrdinal, const DCGridDesc* desc, DCGridSimulation** sim);

/**
 * Resamples a field into a dense array in device memory: size[0] × size[1] × size[2] texels (x
 * fastest) of `channels` floats (1, or 4 for xyz plus zero), texel centers spanning the domain.
 * Launched on the default stream.
 */
DCGridResult dcgridSampleFieldCUDA(DCGridSimulation* sim, DCGridField field, float* deviceData, const uint32_t size[3],
                                   uint32_t channels);

#ifdef __cplusplus
}
#endif

#endif  // DCGRID_CUDA_H_
