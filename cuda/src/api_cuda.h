// Access to the CUDA backend's internals for the CUDA app (rendering is not part of the C API on
// CUDA).
#pragma once

#include <dcgrid/cuda.h>

#include "data/sim_params.h"
#include "fluid_simulation.h"

/** The simulation behind a CUDA DCGridSimulation, or null for another backend. */
FluidSimulation* cudaSimulation(DCGridSimulation* sim);

/**
 * The device parameters of a CUDA simulation. Render settings may be changed here; they are copied
 * to the device before the next operation (cudaSyncParams before calling FluidSimulation::render).
 */
SimParams* cudaParams(DCGridSimulation* sim);
void cudaSyncParams(DCGridSimulation* sim);
