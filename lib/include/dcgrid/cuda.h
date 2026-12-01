/* CUDA backend of DCGrid (cuda/, built with CMake where the CUDA toolkit is available): the core
 * smoke solver behind the same API. Simulations are ready as soon as they are created; the
 * adaptation is synchronous, and steps launch on the legacy default stream.
 *
 * Support (what is not listed reports DCGRID_ERROR_UNSUPPORTED):
 *   - both grids; the static, vorticity and density criteria (one at a time, a single focus point);
 *   - a single solid volume and density and velocity sources over the whole domain (dcgridSetSolids,
 *     dcgridSetSources); per-face boundaries with inflow maps;
 *   - the pressure solver's iteration counts and density dissipation;
 *   - field output: dcgridSampleFieldCUDA into device memory, dcgridReadField to the host
 *     (synchronous: the callback runs before it returns); density, velocity, fluidity, cell size.
 * WebGPU only: extensions (the weather), the render module, placed solid and source slots and GPU
 * texture inputs, extra scalar fields, focus points, criterion weights, score sources, buoyancy,
 * vorticity confinement, MacCormack advection, WGSL hooks, initial fields and checkpoints.
 *
 * Threads: all simulations share one constant parameter block per device. Each call takes a
 * process-wide lock while it selects its simulation's device, copies its parameters and launches its
 * kernels, and the next call's copy waits for them on the default stream. So simulations may be used
 * from different threads (each simulation from one thread at a time); their calls do not run
 * concurrently on the host. */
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
