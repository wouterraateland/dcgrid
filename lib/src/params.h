// The WGSL `Params` uniform (common.wgsl), packed from the public descriptions by field name.
#pragma once

#include <dcgrid/dcgrid.h>
#include <dcgrid/render.h>

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using Vec3 = std::array<float, 3>;

constexpr int MAX_LEVELS = 8;

/** DCGrid level tables written into the uniform. */
struct GridTables {
  uint32_t maxNumBlocks = 0, levels = 0, sparseLevels = 0;
  std::array<uint32_t, MAX_LEVELS> levelOffsets{}, maxNumBlocksLevel{}, fullBlocksLevel{}, hashTableSize{},
      hashTableOffset{};
  /** Values of the upper-case Params fields (sizes and buffer offsets) this grid uses; the others stay zero. */
  std::vector<std::pair<std::string, uint32_t>> constants;
};

/** Camera, render settings and target size (render module). */
struct ViewState {
  DCGridCamera camera{};
  DCGridRenderSettings settings{};
  std::array<uint32_t, 2> resolution{1, 1};
  /** The render has a depth input and output (DCGridRenderTargets). */
  bool hostDepth = false, depthOutput = false;
  /**
   * Several simulations in one image: depth slabs, and per domain (this one too) rows mapping this
   * domain's cells to its unit cube; the other domains (rows to their density volumes) for the sun.
   */
  uint32_t slabCount = 0, boxCount = 0, foreignCount = 0;
  std::array<float, 48> boxXform{};
  std::array<float, 36> foreignXform{};
};

/** Scene inputs as the uniform sees them (Params.solidMask and the fields after it). */
struct SceneFlags {
  /** Bit per solid and source slot that is set, and per source that holds velocity. */
  uint32_t solidMask = 0, sourceMask = 0, sourceVelocityMask = 0;
  /** Per slot: three rows mapping finest cells to the volume box's [0, 1]³ (placementRows). */
  std::array<float, 12 * DCGRID_MAX_SOLIDS> solidXform{};
  /** Per solid: the box extent in finest cells. */
  std::array<float, 4 * DCGRID_MAX_SOLIDS> solidExtent{};
  /** Bit per solid that moves; per solid: velocity (m/s), angular velocity (rad/s), center (cells). */
  uint32_t movingSolidMask = 0;
  std::array<float, 12 * DCGRID_MAX_SOLIDS> solidMotion{};
  std::array<float, 12 * DCGRID_MAX_SOURCES> sourceXform{};
  /** Per source: the field a scalar source adds to (0: density, 1 + i: extra scalar i). */
  std::array<uint32_t, DCGRID_MAX_SOURCES> sourceField{};
  /** Bit per face with an inflow map. */
  uint32_t faceMapped = 0;
};

/**
 * The rows that map a point in finest cells to a placement's box ([0, 1]³ inside), and the box
 * extent in finest cells (xyz).
 */
void placementRows(const DCGridPlacement& placement, const DCGridDesc& desc, float rows[12], float extent[4]);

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
