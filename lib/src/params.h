// The WGSL `Params` uniform (common.wgsl), packed from the public descriptions by field name.
#pragma once

#include <dcgrid/dcgrid.h>
#include <dcgrid/render.h>

#include <array>
#include <cstdint>
#include <vector>

using Vec3 = std::array<float, 3>;

constexpr int MAX_LEVELS = 8;

/** DCGrid level tables written into the uniform. */
struct GridTables {
  uint32_t maxNumBlocks = 0, levels = 0, sparseLevels = 0;
  std::array<uint32_t, MAX_LEVELS> levelOffsets{}, maxNumBlocksLevel{}, fullBlocksLevel{}, hashTableSize{},
      hashTableOffset{};
};

/** Camera, render settings and target size (render module). */
struct ViewState {
  DCGridCamera camera{};
  DCGridRenderSettings settings{};
  std::array<uint32_t, 2> resolution{1, 1};
};

/** Which scene inputs are set. */
struct SceneFlags {
  bool solids = false, sources = false;
  /** Bit per face with an inflow map. */
  uint32_t faceMapped = 0;
};

/**
 * Checks on the device that packParams writes every field where the shader compiler reads it (see
 * checkStructLayout in gpu.h); throws on a mismatch. Blocks (native tools only).
 */
struct GpuContext;
void checkParamsLayout(const GpuContext& ctx);

/** Size of the WGSL `Params` uniform. */
size_t paramsSize();

/** Packs the `Params` uniform. `desc` carries the current step parameters. */
std::vector<uint8_t> packParams(const DCGridDesc& desc, const ViewState& view, const GridTables* tables,
                                const SceneFlags& scene);

/** Throws std::invalid_argument if a description cannot be simulated. */
void validateDesc(const DCGridDesc& desc);
