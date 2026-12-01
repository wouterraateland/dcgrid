# DCGrid performance profile (Vulkan port, Apple M1)

> Measured on the Vulkan port that `tools/` has since replaced. The per-kernel costs describe the algorithms and the WGSL shaders, which have not changed; absolute times differ on the current tool (Dawn): steps take about the same time, renders are faster. Run `tools/build/dcgrid --benchmark --profile` for current numbers.

What every algorithm in the simulation and renderer costs, measured per kernel with GPU timestamps, and where the time could be won back. The measurements in the sections below were taken before any optimization; the profiling lives in `dcgrid --benchmark --profile`. Four optimizations have since been implemented: see [Implemented optimizations](#implemented-optimizations).

## Setup

- **Machine:** Apple M1 (8-core GPU), macOS, MoltenVK 1.4.2, Vulkan loader 1.4.363. Shaders are WGSL → SPIR-V through naga with bounds checks (the app default). An earlier benchmark showed that the shader route (bounds checks, `spirv-opt -O`) makes no measurable difference.
- **Configurations:**
  - Sphere obstacle, DCGrid 256 (256×512×256 finest level, 40k blocks, 2.56M cells, 7 levels)
  - Sphere obstacle, uniform 128 (128×256×128, 4.19M cells, 6 multigrid levels)
  - Clouds over mountains, DCGrid 256 (1024×256×256, 40k blocks, 7 levels)
- **Settings:** benchmark defaults (`shadowSamples = 32`, trilinear sampling, shadows on, `aaSamples = 1`, refinement criterion: vorticity). Renders are 1280×720 from the scene's default camera.
- **Command:** `./build/dcgrid --benchmark --profile --steps 30 --renders 6 --cooldown 30`, run twice with a 45 s pause in between. A third run (`--config 2 --steps 10`) added the "no solids / terrain" render variant.
- **Per configuration:** 10 warm-up steps, then three measurements:
  - 30 steps with a wait after each step, as the app does
  - 30 steps submitted back to back
  - 30 profiled steps

  Then a ≥30 s cooldown, followed by 8 renders per render variant (2 warm-up) and 6 profiled renders. Before each burst the run waited for `NSProcessInfo.thermalState` to be nominal and would have stopped at "serious". The thermal state stayed **nominal** in every run.
- **How it is measured:** with profiling on, the `Runner` writes a `vkCmdWriteTimestamp(BOTTOM_OF_PIPE)` after every recorded command (dispatch, copy, fill, update). Each interval therefore covers one command and the full memory barrier recorded before it. MoltenVK on Apple Silicon does report these at dispatch granularity: the profiled sums match the unprofiled wall time within about 10% (see the "GPU sum" rows). CPU time is measured with `steady_clock` scopes (`CpuTimer`) around score readback, `selectBest` and step recording.
- **Noise:** wall-clock medians differ by **5–15% between runs**, and render variants on Clouds by up to 25% (p10–p90 spreads are shown in the tables). Treat differences below about 15% as noise. Values below are given as run 1 / run 2.

> The earlier benchmark (shader variants) measured Sphere DCGrid 256 steps at 70–80 ms. This profile measures 45 ms with the same block budget, and the grid had every level full (`L0 15319/15319 … L6 2/2`). I did not find the cause of the difference. Candidates include the state the simulation was in and the extra warm-up. The relative costs below hold in both runs.

## Headline numbers

| Configuration | Step (wait after each) | Step (back to back) | Render 1280×720 | App iteration ≈ step + render | Render share |
|---|---:|---:|---:|---:|---:|
| Sphere, DCGrid 256 | 45.2 / 45.8 ms | 38.9 / 41.3 ms | 140 / 133 ms | ≈ 180 ms | ≈ 75% |
| Sphere, uniform 128 | 21.9 / 21.2 ms | 22.8 / 22.0 ms | 51 / 59 ms | ≈ 75 ms | ≈ 70% |
| Clouds, DCGrid 256 | 82.4 / 85.9 ms | 69.9 / 81.5 ms | 514 / 530 / 472 ms | ≈ 600 ms | ≈ 85% |

The app runs one step and one render per iteration on the same queue. It records the next step only after the previous one has finished, and `step()` invalidates the light volume, so every render also recomputes it. **Rendering (raymarch plus light volume) is 70–85% of the time per iteration**, and the step is the remaining 15–30%.

## Algorithm inventory

Notation: `M` is the block capacity (40k); a block holds 4³ = 64 cells and has a 6³ = 216-entry apron of cell indices. `L` is the number of levels (7 here). "Commands/step" counts dispatches and copies, each preceded by a full barrier.

### Simulation step (`DCGridSimulation::step`, `UniformGridSimulation::step`)

| Algorithm | Kernels (WGSL) | What it computes | Runs | Work scales with |
|---|---|---|---|---|
| **Semi-Lagrangian advection** | `advect_velocity`, `advect_density`, `advect_quantities` (weather: 3 + 2 fields), then `copy` from the temporary back to the field | Traces each leaf cell back along its velocity. `initSample` finds the finest block at that point through `getBlockIndexDeep`, which walks the hash tables of sparse levels from fine to coarse with linear probing. It then reads 8 apron indices, 8 fluidities and 8 values for fluidity-weighted trilinear interpolation. | velocity and density once per step each; weather fields as 2 dispatches | all `M·64` cells; per cell 1 to `sparseLevels` hash probes plus about 25–50 scattered reads |
| **Restriction (`accumulate`)** | `accumulate` per level | Averages the 8 fine cells of each refined subblock into the parent cell | after every advection and after the projection: `(L-1)` dispatches per field. Sphere: 4×6 per step. Clouds: 12×6 per step, 5 of them for weather fields | subblocks per level |
| **Multigrid pressure solve** | `calc_divergence`, `accumulate` (divergence), `jacobi` ×10 per level (5 iterations, ping-pong), `prolongate` per level, `apply_pressure`, `accumulate` (velocity) | A cascadic, coarse-to-fine scheme. Pressure is zeroed every step, divergence is restricted up the levels, and each level runs 5 Jacobi iterations (uniform grid: 2) after prolongating the coarser *pressure*, not an error correction. There is no V-cycle and no residual check. | 90 commands per step (DCGrid), 26 (uniform) | `Σ` blocks per level × 10. Each cell reads 6 apron indices, 6 pressures and the divergence. |
| **Vorticity** | `calc_vorticity` (plus `apply_vorticity` for weather confinement) | Curl of velocity, written to the temporary buffer | once per step as the refinement score. In weather scenes it runs **a second time** for vorticity confinement. | all cells, 6 neighbours |
| **Adaptation: scores** | `calc_subblock_scores`, `accumulate_subblock_scores`, `copy` to a host-visible staging buffer | Score per subblock (sum of \|ω\| over 8 cells) and per block (mean, or −∞ if not movable). 36·M bytes (1.44 MB) are read back. | every step (one readback in flight, applied in the next step) | `8M` threads |
| **Adaptation: CPU selection** | `readScores` (copy out of mapped memory), `moveBlocks` / `refineSubblocks` with `selectBest` (`nth_element` and a sort of the best k) | Matches the lowest-scoring blocks with the highest-scoring parent subblocks per level, with a move limit | moves and refinements alternate. Selection runs while the next step is recorded. | O(M) per level plus O(k log k) |
| **Adaptation: topology update** | `fill` flags, `write` move lists, `move_blocks` / `refine_subblocks` (atomics), `fill_hash` + `refill_hash_table`, `refresh_apron_indices` (216 threads per block), `propagate_values` per level | Moves or allocates blocks, rebuilds the per-level open-addressing hash tables, re-resolves apron neighbours of moved blocks and blocks next to them, and prolongates values into new blocks | every other step for each kind, only when something moved | `refresh_apron_indices` is M workgroups × 216 threads, most of them exiting early |
| **Weather physics** | `apply_emission`, `apply_buoyancy`, `apply_vorticity`, `calc_/apply_precipitation_transport`, `apply_state_transitions` | Ground heat and humidity exchange, buoyancy, vorticity confinement, rain falling, and phase changes (vapour, cloud, ice, rain) | once each per step | all cells, mostly pointwise |
| **Terrain surface** | `gather_slice`, `surface_advect`, `surface_flush` ×2, `surface_diffuse`, `surface_state`, `surface_mip` ×(L-1) | 2D gx×gz surface model: gathers the air cells just above the terrain through the hash, then advects, diffuses and applies state transitions, and builds mips | once per step | gx·gz = 262k |
| **Uniform-grid fluidity** | `set_fluidity` per level | Fluidity mip pyramid from the scene SDF | every step (`adaptTopology`) | all mip cells |

### Rendering (`FluidSimulation::render`)

| Algorithm | Kernel | What it computes | Runs | Work scales with |
|---|---|---|---|---|
| **Light volume** | `light_volume` | Sun transmittance on a coarse grid of at most 128 voxels per axis. For every voxel it runs a 100-iteration soft-shadow SDF march (solids or terrain), then up to `shadowSamples` (32) `sampleGrid` calls towards the sun. | before every render after a step (the step invalidates it) | voxels × (100 SDF + 32 grid samples). Sphere: 64×128×64 = 524k voxels. Clouds: 128×32×32 = 131k. Uniform: 64×128×64. |
| **Raymarch** | `render` (8×8 workgroups, one thread per pixel) | Per pixel: floor and debug-slice intersection, a scene SDF sphere-trace (up to 100 iterations), then a fluid march at half a cell of the *last sampled level* per step (up to 8192 steps; it stops at α > 0.99 or a solid). Each step calls `sampleGrid` (hash walk, 8 apron indices and 8 densities; weather scenes add 5 trilinear weather fields, about 48 reads) and, where there is density, a light-volume texture fetch. Finally it shades the hit surface. Solids and terrain are shadowed by a **full `lightmarch`** (100 SDF iterations and 32 grid samples), not by the light volume. | once per frame | pixels × steps per ray. There is no empty-space skipping. |

## Measured costs

### Step: GPU time per phase (ms per step, run 1 / run 2)

| Phase | Sphere DCGrid 256 | Sphere uniform 128 | Clouds DCGrid 256 |
|---|---:|---:|---:|
| Pressure solve | 23.5 / 27.4 (53–56%) | 8.7 / 10.7 (40–42%) | 24.7 / 32.7 (31–32%) |
| Advection (incl. copies and `accumulate`) | 15.0 / 15.6 (32–34%) | 12.5 / 13.9 (55–57%) | 32.4 / 38.5 (38–41%) |
| Adaptation (GPU) | 5.5 / 6.0 (12%) | — | 5.8 / 7.4 (7%) |
| Weather physics | — | — | 14.1 / 19.3 (18–19%) |
| Terrain surface | — | — | 2.5 / 2.9 (3%) |
| Fluidity | — | 0.5 (2%) | — |
| **GPU sum** | 44.1 / 49.2 | 21.8 / 25.2 | 79.6 / 100.9 |
| Commands per step | 119 | 37 | 176 |

### Step: top kernels (run 1, ms per step)

| Sphere DCGrid 256 | ms | Clouds DCGrid 256 | ms | Sphere uniform 128 | ms |
|---|---:|---|---:|---|---:|
| `advect_velocity` | 6.26 | `advect_quantities` (2×) | 18.08 | `advect_velocity` | 5.82 |
| `jacobi` L0 (10×) | 6.05 | `advect_velocity` | 7.55 | `advect_density` | 3.98 |
| `jacobi` L1 (10×) | 5.84 | `jacobi` L0 (10×) | 5.45 | `copy` (2×) | 2.68 |
| `advect_density` | 5.75 | `jacobi` L1 (10×) | 5.18 | `apply_pressure` | 2.54 |
| `calc_vorticity` (scores) | 3.11 | `jacobi` L2 (10×) | 4.71 | `calc_divergence` | 2.30 |
| `jacobi` L2 (10×) | 3.10 | `apply_vorticity` | 3.26 | `jacobi` L0 (2×) | 1.92 |
| `calc_divergence` | 3.01 | `copy` (3×) | 3.11 | `prolongate` L0 | 0.59 |
| `apply_pressure` | 2.44 | `calc_divergence` | 3.07 | `restrict_divergence` L1 | 0.46 |
| `copy` (2×) | 1.48 | `calc_vorticity` (scores) | 3.07 | | |
| `refresh_apron_indices` (every other step) | 1.37 | `calc_vorticity` (confinement) | 3.05 | | |
| all `accumulate` | ≈ 2.9 | `apply_pressure` | 2.72 | | |
| `jacobi` L3–L6 (40×) | 1.00 | all `accumulate` (78×) | ≈ 6.3 | | |

Other observations from the per-command tables:

- **Fixed cost per command:** tiny dispatches (`jacobi` L4–L6, `accumulate` L4–L5, `prolongate` L4–L5, `surface_mip` L4–L6) all take **20–30 µs**. That is the floor of one barrier plus one dispatch. With 119 (Sphere) or 176 (Clouds) commands per step, about **2.5–4.5 ms per step** goes to this floor.
- **Copies** from the temporary buffer back to the fields cost 1.5–3.1 ms per step.
- **Topology update kernels** (`move_blocks`, `refill_hash_table`, `fill_hash`, `propagate_values`) are each under 0.4 ms. Of the adaptation GPU time, `calc_vorticity` takes 3.1 ms, `refresh_apron_indices` 2.7 ms when it runs, and `calc_subblock_scores` 0.6–0.7 ms. 2,400–3,600 blocks moved per move step, and nothing refined, since every level was at capacity.

### Step: CPU time and synchronisation (median ms)

| | Sphere DCGrid | Clouds DCGrid | Uniform |
|---|---:|---:|---:|
| Record and submit one step (includes selection) | 3.9 / 2.6 (max 9–11) | 3.9 / 4.3 (max 10–11) | 0.33 |
| `selectBest` for moves (every other step) | 4.9 / 2.0 | 3.3 / 3.7 | — |
| `selectBest` for refinements | < 0.01 | < 0.01 | — |
| Read scores out of mapped memory | 0.31 | 0.20–0.25 | — |
| Wall time lost by waiting after each step (sync − back to back) | 4.5–6.3 | 4.4–12.5 | ≈ 0 |

DCGrid steps leave the GPU idle for about 4–6 ms while the CPU records the next step and runs `selectBest`. The readback itself is cheap (1.44 MB, 0.06 ms of GPU copy, 0.2–0.3 ms of CPU copy). A new host-visible staging buffer is allocated for every readback, and that cost falls inside "record and submit".

### Render (1280×720, ms per frame)

| Variant | Sphere DCGrid | Uniform 128 | Clouds DCGrid |
|---|---:|---:|---:|
| Default (light volume + raymarch) | 140 / 133 | 51 / 59 | 514 / 530 / 472 |
| Raymarch only (light volume reused) | 93 / 92 | 39 / 40 | 387 / 528 / 434 |
| Raymarch only, shadows off | 87 / 89 | 42 / 52 | 332 / 333 / 340 |
| Raymarch only, no solids or terrain | — | — | 351 |
| Nearest-cell sampling (light volume + raymarch) | 83 / 86 | 26 / 33 | 461 / 360 / 300 |
| 640×360 (light volume + raymarch) | 71 / 83 | 20 / 29 | 238 / 227 / 181 |
| **Profiled: `light_volume`** | 37 / 56 | 9.2 / 11.7 | 78 / 47 |
| **Profiled: `render`** | 93 / 94 | 36 / 45 | 461 / 420 |

What the variants show:

- **The fluid march dominates the raymarch.** Removing solids and terrain from Clouds still leaves 351 ms. Terrain intersection and its shadow `lightmarch` together cost about 85–95 ms of the 434 ms raymarch (raymarch only, compared with no shadows).
- **Memory gathers are a large part of each sample.** Nearest-cell sampling (one cell instead of 8 apron indices and 8 values per field) saves 40% on Sphere DCGrid and 35–50% on the uniform grid. On Clouds it saves 10–40%, which is within the noise of that configuration.
- **The light volume is 10–37% of the frame** (Sphere DCGrid 37–56 ms) and is recomputed after every step. For each voxel it repeats a 100-iteration SDF march towards the sun, which never changes for static geometry.
- **Halving the resolution saves 40–65%, not 75%,** because the light volume does not depend on the resolution.

## Ranked hotspots

Shares are of one app iteration (step plus render), using the medians of both runs.

| # | Hotspot | Sphere DCGrid (≈180 ms) | Clouds (≈600 ms) | Uniform (≈75 ms) |
|---|---|---:|---:|---:|
| 1 | Raymarch `render` (fluid march, `sampleGrid` gathers, no empty-space skipping) | 93 ms, 52% | 420–460 ms, ≈ 73% | 36–45 ms, ≈ 54% |
| 2 | `light_volume`, recomputed every step | 37–56 ms, ≈ 26% | 47–78 ms, ≈ 10% | 9–12 ms, ≈ 14% |
| 3 | Multigrid pressure solve (Jacobi L0–L2 is about 2/3 of it) | 24–27 ms, ≈ 14% | 25–33 ms, ≈ 5% | 9–11 ms, ≈ 13% |
| 4 | Advection (including copies and restriction) | 15–16 ms, ≈ 9% | 32–39 ms, ≈ 6% | 12–14 ms, ≈ 18% |
| 5 | Weather physics (including duplicate vorticity) | — | 14–19 ms, ≈ 3% | — |
| 6 | Adaptation: GPU vorticity, scores and topology (5.5–7.4 ms) plus CPU selection on the critical path (2–5 ms) | ≈ 10 ms, ≈ 5% | ≈ 11 ms, ≈ 2% | — |
| 7 | Idle GPU while the next step is recorded (sync − back to back) | 4.5–6.3 ms, ≈ 3% | 4–12 ms, ≈ 1–2% | ≈ 0 |
| 8 | Per-command barrier and dispatch floor (20–30 µs × commands) | ≈ 3 ms, ≈ 2% | ≈ 4.5 ms, ≈ 1% | ≈ 1 ms |
| 9 | Terrain surface | — | 2.5–2.9 ms | — |

## Optimization opportunities

Ordered by expected gain per iteration. Estimates are extrapolated from the measurements above; none of them has been implemented or measured. Where an optimization changes numerics (solver, sampling), the result must be compared visually and, for the solver, by the divergence that remains after projection.

### Rendering (70–85% of the iteration)

1. **Empty-space skipping in the raymarch.** *Implemented. Measured: −25% raymarch on Clouds and −37% on the uniform grid, but no gain on Sphere DCGrid once its smoke has spread; the 2–4× estimate below was too optimistic. See [Implemented optimizations](#implemented-optimizations).* Add a cheap per-step kernel that writes each block's maximum density, or maximum extinction for weather, dilated by one cell for trilinear support (`M` threads, well under 1 ms). In `raymarch`, when the block under the ray is empty, jump to the ray's exit from that block (4·scale cells) instead of stepping half a cell at a time. A coarse occupancy bit per level-L block lets the march skip large empty regions in one step. The DCGrid blocks already form the acceleration structure, and the hash lookup that `sampleGrid` does anyway finds the block.
   - **Expected gain:** 2–4× on the fluid part of the raymarch for smoke plumes that fill a small part of the domain (Sphere DCGrid and uniform), so about 45–70 ms per Sphere DCGrid frame. On Clouds the gain depends on cloud cover, plausibly 1.5–2×, or 150–250 ms.
   - **Risk:** low to medium. Block borders need the dilation, and the step length must not skip thin features.
2. **Make the light volume cheap.** *Implemented in a different form (a density texture marched with hardware filtering): 37–78 ms → 4–6 ms. See [Implemented optimizations](#implemented-optimizations).*
   - **(a) Cache static geometry:** keep the solid or terrain soft-shadow term (the 100-iteration SDF march) in its own channel or texture, computed once per scene and camera-independent, and only march the fluid part per step.
   - **(b) Lower the update rate:** recompute every 2–4 steps, or when enough steps have passed, instead of after every step.
   - **(c) Sweep instead of marching:** each voxel takes its upstream neighbour's transmittance along the sun direction (one dispatch per slice, or a few passes with shared memory) instead of 32 samples, which makes the cost O(voxels) instead of O(voxels × 32).
   - **Expected gain:** (a) alone removes most of the 37–78 ms. (a), (b) and (c) together bring it under 5 ms, about 20–25% of a Sphere DCGrid iteration and about 10% of a Clouds iteration.
   - **Risk:** low. (b) delays shadows by a few steps.
3. **Shade terrain and solids with the cached light volume instead of a full `lightmarch`.** *Implemented, keeping the exact solid soft shadow and taking only the cloud or smoke part from the cache: −25% raymarch on Clouds. See [Implemented optimizations](#implemented-optimizations).* Today every pixel that hits terrain or the sphere runs 100 SDF iterations and 32 grid samples. Look up `cachedSunLight` plus the static shadow channel from item 2(a).
   - **Expected gain:** most of the 85–95 ms that the shadow-off variant saves on Clouds, and 4–6 ms on Sphere.
   - **Risk:** low. Shadows become softer at the light-volume resolution, which could be offset by sampling the static term at higher resolution.
4. **Cheaper `sampleGrid` along a ray.**
   - Cache the block found for the previous sample and reuse it while the sample stays inside the block, skipping the hash walk from level 0 upward. A half-cell step stays in a 4-cell block for about 8 samples.
   - For weather scenes, add a render-time field that packs the 4 extinction channels (cloud + ice, smoke, fire, rain) per cell, so a sample reads 8 indices and 8 packed values instead of 5×8 scalars.
   - **Expected gain:** the nearest-cell experiment bounds what gathers cost: 35–50% of the raymarch. Block caching and packing could recover a third to half of that, about 10–20% of the raymarch.
   - **Risk:** low.
5. **Render at reduced resolution and upsample** (half resolution plus bilinear or depth-aware upscaling, optionally only while the camera moves).
   - **Expected gain:** measured 40–65% of the frame (55% on Clouds).
   - **Risk:** visual quality. This is a setting, not an algorithmic fix, so it is best combined with items 1–3.
6. **Early ray termination and step control.** Termination at α > 0.99 already exists. Lowering the threshold to about 0.97, or growing the step length with distance from the camera (`STEP_MULTIPLIER` is 1.0), is a small gain (5–15%) with low risk, mostly useful for the dense Clouds scene.

### Simulation step (15–30% of the iteration)

7. **Overlap CPU recording with GPU execution** (hotspot 7). *The first part, keeping a second step in flight, is implemented in the native app: 3–14% per DCGrid step. Persistent staging buffers and moving `selectBest` off the recording path are still open.* Record and submit step N+1 while step N runs: the adaptation already tolerates a readback that arrives a step late. Also reuse two persistent staging buffers for the readback instead of allocating one per step, and move `selectBest` off the recording path (for example, run it in the readback completion callback, or replace it with a GPU top-k: a histogram threshold followed by compaction).
   - **Expected gain:** the measured gap between waiting and back-to-back stepping, 4–12 ms per DCGrid step (10–15% of the step).
   - **Risk:** low to medium. The app loop and `stepping()` need to allow two steps in flight.
8. **Faster Jacobi smoothing** (hotspot 3; L0–L2 Jacobi is 15 ms on Sphere DCGrid and 15 ms on Clouds).
   - **(a) Shared memory per block:** one workgroup per block already exists. Load the block's 6³ apron of pressure into workgroup memory once and do the 6-neighbour sums from it. That cuts global reads per cell from 13 to about 7.
   - **(b) Better smoother:** red-black Gauss–Seidel, or several block-local iterations per dispatch (block Jacobi), roughly halves the iterations needed for the same residual. That means fewer of the 70 Jacobi dispatches.
   - **(c) Warm start:** start from the previous step's pressure instead of zero.
   - **Expected gain:** 30–50% of the solve, so 8–13 ms per Sphere DCGrid step.
   - **Risk:** medium, because the solver's convergence changes. Measure the remaining divergence before and after.
9. **Fuse advection passes and drop the copies** (hotspot 4).
   - Clouds runs `advect_quantities` as 2 dispatches that each redo the backtrace and `initSample` (18 ms in total). One dispatch for all 5 fields would save one backtrace (≈ 4–7 ms) and needs temporary space for 5 fields.
   - Replace the temporary-to-field `copy` calls (1.5–3.1 ms) with ping-pong field offsets passed as dispatch arguments.
   - **Expected gain:** 3–10 ms per step.
   - **Risk:** low to medium. Field offsets are currently constants in WGSL.
10. **Compute vorticity once in weather scenes.** `calc_vorticity` runs for confinement and again for the refinement score (3 ms each), and the velocity changes very little in between.
    - **Expected gain:** 3 ms per Clouds step.
    - **Risk:** low. The score would use vorticity from before projection.
11. **Run the adaptation less often.** Requesting scores every step costs 3.7 ms of GPU work (vorticity and scores) plus the readback. Requesting them every 2–4 steps would save 2–3 ms per step on average, and the topology still keeps up with the flow.
    - **Risk:** low, but the refinement follows features more slowly.
12. **Fewer commands and barriers** (hotspot 8).
    - Restrict all 5 weather fields in one `accumulate` dispatch per level (30 → 6 dispatches).
    - Fuse pointwise weather kernels: emission with buoyancy, and precipitation apply with state transitions.
    - Solve levels L3–L6 (≤ 1,150 blocks) with fewer dispatches.
    - Replace the full `ALL_COMMANDS` memory barrier with compute-to-compute barriers. This was not measured separately; on MoltenVK both probably map to the same Metal fence.
    - **Expected gain:** 1–3 ms per step.
    - **Risk:** low.
13. **Smaller items.**
    - `refresh_apron_indices` launches 216 threads for each of the 40k blocks, and most exit at once (2.7 ms per move step). Launching only for touched blocks and their neighbours (a list the move and refine kernels could build) would cut this to well under 1 ms.
    - The uniform grid's `set_fluidity` runs every step for a static scene (0.5 ms).

### Not worth pursuing

- **Shader compilation route** (bounds checks, `spirv-opt`): no measurable effect, as found earlier.
- **GPU→CPU readback size:** 0.06 ms GPU and 0.2–0.3 ms CPU. The cost of the adaptation readback lies in the selection on the critical path (item 7), not in the transfer.
- **Topology kernels** (`move_blocks`, `refine_subblocks`, `refill_hash_table`, `fill_hash`, `propagate_values`): under 0.4 ms each.

## Suggested order

1. ~~Light-volume changes (item 2)~~, ~~empty-space skipping (item 1)~~ and ~~terrain or solid shadows from the cache (item 3)~~ (done).
2. Cheaper samples where there is smoke: what remains of the raymarch is marching through occupied space (see the empty-space section). Options are an alpha-based emptiness threshold, a longer step in faint smoke, and cheaper shading per sample (item 4).
3. The rest of item 7 (persistent staging buffers, `selectBest` off the recording path; two steps in flight is done) and the weather and advection cleanups (items 9–12): about 10–20% of a step at low risk.
4. Solver work (item 8), with a divergence check.

## Implemented optimizations

Measured with the same command and settings as above, after the two changes (run 3, plus two extra Clouds step runs).

### Light volume from a density texture (item 2)

`light_volume` used to call `sampleGrid` (hash walk and trilinear gather) 32 times per voxel. It is now two passes:

1. `light_density` samples the grid once per light voxel into a second `rgba16float` 3D texture of the same size.
2. `light_volume` marches the same 32 shadow-ray steps through that texture with `textureSampleLevel`, using hardware trilinear filtering.

The solid and terrain soft-shadow SDF march is unchanged. The change is in the shared WGSL (`raymarch.wgsl`) and in both ports (`native/src/simulation.cpp`, `web/src/simulation.ts`); the light layout gets bindings 5–6, and a new `lightDensity` layout has binding 4.

| | Before | After |
|---|---:|---:|
| Sphere DCGrid: `light_volume` (+ `light_density`) | 37–56 ms | 2.4 + 3.0 = 5.4 ms |
| Sphere DCGrid: full render | 133–140 ms | 96 ms |
| Uniform 128: light volume | 9–12 ms | 2.8 + 1.0 = 3.8 ms |
| Uniform 128: full render | 51–59 ms | 44 ms |
| Clouds: light volume | 47–78 ms | 1.4 + 4.2 = 5.6 ms |
| Clouds: full render | 472–530 ms | 416 ms |

**Image check:** on the same simulation state, the old and the new light volume give renders that differ by a mean of 0.01–0.1 / 255 per channel. On Sphere, no pixel differs by more than 9/255. On Clouds, 0.085% of pixels differ by more than 8/255, all on cloud edges. That comes from the light-voxel trilinear filtering of the density; side by side the two images look identical. `--dump DIR` saves each configuration's default render as a PPM for such checks.

The light volume is now 1–10% of a render, so it has dropped out of the hotspot list. Item 2's remaining ideas (caching the static term, a lower update rate) would save at most a few ms. On Clouds, the terrain shadow `lightmarch` (item 3) is now the largest shadow cost: 431 ms for the raymarch with shadows against 309 ms without.

### Two steps in flight (item 7, first part)

The native app now submits the next step while the previous one still runs, with at most 2 in flight (`FluidSimulation::stepsInFlight()`; the loop in `native/src/main.cpp`). The DCGrid adaptation already handles a score readback that arrives a step late: no new scores are requested while one readback is pending, so the scores still describe the current topology. The profile mode measures this as "with at most 2 in flight".

| Step, ms | Waiting after each step | At most 2 in flight |
|---|---:|---:|
| Sphere DCGrid | 46.7 | 40.3 (−14%) |
| Sphere uniform | 21.4 | 21.3 (no change: recording takes 0.3 ms) |
| Clouds DCGrid (3 runs) | 86.3 / 82.7 / 78.5 | 92.6 / 74.6 / 76.3 |

On Clouds, two of the three runs show a 3–10% gain. The third shows a 7% loss, inside that configuration's p10–p90 spread of ±10%. The web port's loop is unchanged.

### Empty-space skipping (item 1)

The raymarch now steps over boxes that cannot contribute.

- **Bounds:** before each render (only after a step), the grid writes an upper bound on the extinction any sample inside a box can see. The bound lives in the temporary cell data, which is free between steps.
  - **DCGrid**, in three passes:
    - `block_extinction`: the maximum over a block's 64 cells, one workgroup per block with a shared-memory reduction.
    - `block_extinction_apron`: also over the blocks its apron reads, because trilinear sampling reaches into neighbours.
    - `block_extinction_up`, per level: folds the children's bounds into their parents, so an empty block can be skipped together with everything refined below it.
  - **Uniform grid:** a bound per 8³ brick, including the one-cell ring, and per 4³ bricks.
- **Lookup:** `emptySpace(pos)` returns the box around a point: for DCGrid the finest block, or its largest empty ancestor if the block is empty. When the box is empty, the raymarch jumps to where the ray leaves it. A box with matter is remembered, so the lookup only happens again once the ray leaves it.
- **Threshold:** a box counts as empty when the bound is at most 1e-6. That is the same threshold below which shading already skipped a sample, so skipping never drops visible matter. For weather, the bound covers the sum of the four extinction channels.
- **Cost of the bounds:** 3.6–4.9 ms (DCGrid) and 1.2–2.0 ms (uniform) per render after a step.
- **Image check:** against the same render without skipping, on the same state, the largest difference is 1/255 on Sphere and uniform and 6/255 on Clouds (p99.9 ≤ 1/255). The only source of difference is that sample positions shift after a skip.

Raymarch time on the same simulation state, alternating renders with and without skipping in one process (medians of 7, light volume reused):

| | 40 steps after reset | 120 steps after reset |
|---|---:|---:|
| Sphere DCGrid | 104 → 88 ms (−15%, full render) | 101.8 → 100.7 ms (no gain) |
| Clouds DCGrid | 461 → 335 ms (−27%, full render) | 406 → 305 ms (−25%) |
| Sphere uniform 128 | 40 → 26 ms (−35%, full render) | 37.9 → 23.9 ms (−37%) |

**Why Sphere DCGrid gains little:**

- **The empty space was already cheap.** In DCGrid it lies in coarse blocks, where the march already takes long steps (half a cell of the coarse level).
- **The plume is not empty by this threshold.** Once the plume has spread, faint smoke above 1e-6 keeps most blocks around it "non-empty".

**Where the raymarch time is now:** counting samples per pixel (40-step state, with skipping):

- Sphere: 9 samples per pixel on average; 69% of pixels take no fluid sample at all. Among pixels that do march: median 4, 90th percentile 96, 99th percentile 249.
- Clouds: 15 samples per pixel on average; 43% of pixels march. Median 20, 90th percentile 88, 99th percentile 133.

The remaining cost is rays through smoke. On the GPU, neighbouring pixels execute together and wait for the longest ray among them.

**Possible next steps for the raymarch:**

- **Alpha-based empty threshold:** skip a box when the most alpha it could add stays under half a display step. On Sphere DCGrid this would treat the faint haze as empty. It changes the image slightly, so it needs a visual check.
- **Longer steps in faint smoke.**

The ideas in item 4 do not look promising. Passing the block found by the empty-space lookup into `sampleGrid` to skip its hash walk was tried and measured no gain (75 → 80 ms, within noise), so it was dropped.

### Surface shadows from the light volume (item 3)

Terrain, the sphere and the floor were shadowed by a full `lightmarch` per pixel. That is the 100-iteration solid soft-shadow march plus 32 `sampleGrid` calls through the clouds or smoke. Now:

- The solid soft shadow is still marched exactly, so terrain and sphere shadows keep their shape.
- The fluid part marches the same 32 steps through the light volume's density with hardware filtering. `light_volume` now also stores each voxel's density in the light texture's green channel, which `render` already samples, so no new bindings are needed in either port.
- Shading reads the density instead of the finished transmittance in the red channel, because that transmittance is 0 inside the terrain and would darken surfaces through trilinear filtering.

Raymarch time on the same state, alternating old and new in one process (120 steps, medians of 7):

| | Old | New |
|---|---:|---:|
| Clouds DCGrid | 269 ms | 203 ms (−25%) |
| Sphere DCGrid | 112 ms | 103 ms (−8%) |
| Sphere uniform 128 | 20.5 ms | 19.7 ms (noise) |

**Image check:** the mean difference is under 0.2/255. On Clouds, 0.2% of pixels differ by more than 8/255, up to 37/255. Those pixels lie only on the edges of cloud shadows on the terrain and floor, which are slightly softer because the cloud density now comes at light-volume resolution (8 cells per voxel on Clouds). Sphere: 0.006% of pixels differ by more than 8/255.

In a later run, Clouds rendered with shadows in the same time as without (raymarch 215 ms against 231 ms, within noise). The full Clouds render is now 255 ms, down from 472–530 ms before any change.

### Effect on the app

The time per iteration (step plus render) is now roughly:

- Sphere DCGrid: 180 → 135 ms
- Uniform: 75 → 65 ms
- Clouds: 600 → 490 ms

With empty-space skipping as well, using the 120-step A/B results:

- Clouds: about 490 → 390 ms, and about 330 ms with surface shadows from the light volume
- Uniform: about 65 → 50 ms
- Sphere DCGrid: about 135 ms, unchanged once the smoke has spread

The raymarch is still by far the largest cost: about 70% of a Sphere DCGrid iteration and 80% of a Clouds iteration. Runs vary with the simulation state. Sphere DCGrid renders measured 96–121 ms across runs, so A/B comparisons should render the same state in one process.

## Reproducing

With the current tool (Dawn); the numbers above came from the Vulkan port.

```bash
cmake -S tools -B tools/build && cmake --build tools/build -j
./tools/build/dcgrid --benchmark --profile --steps 30 --renders 6 --cooldown 30   # all configurations
./tools/build/dcgrid --benchmark --profile --config 2 --steps 10 --renders 6       # Clouds only
./tools/build/dcgrid --benchmark --profile --steps 10 --renders 4 --dump out       # also save renders as PNG
```

`--profile` prints, for each configuration:

- wall-time step statistics: waiting after each step, at most 2 in flight, and back to back
- GPU time per phase and per dispatch, with the level appended to per-level kernels
- CPU timers
- grid occupancy
- render variants
- GPU time per render phase

GPU times come from timestamp queries at the start and end of each dispatch (one compute pass per dispatch while profiling), so copies and buffer writes are not timed. Without `--profile`, `--benchmark` prints build, step and render times per configuration. The profiling hooks (`Profiler`, `ProfilePhase` and `CpuTimer` in `lib/src/gpu.h`) add only a few string moves and clock reads per step when profiling is off.
