# DCGrid use cases and targets

Status: assessed 2026-12-02 on HEAD `9a0a571` (Apple M1). This lists who could use the library, how hard that is today, and measurable targets that would make each use case easy. [library-design.md](library-design.md) records how the library got here.

## Baseline (2026-12-02)

| Measure | Value | How |
|---|---|---|
| Self-test, golden images | all pass (7 of 7 renders identical) | `dcgrid --selftest`, `dcgrid --golden tests/golden` |
| Step, sphere on DCGrid 256 (40k blocks) | 41 ms | `dcgrid --benchmark --steps 20 --renders 4` |
| Step, sphere on the uniform grid 128 | 19.5 ms | same |
| Step, clouds on DCGrid 256 | 69 ms | same |
| Render 1280×720 (sphere DCGrid / uniform / clouds) | 129 / 46 / 145 ms | same |
| Build, shaders cached (creation until simulation and renderer are ready) | 0.36–0.42 s | same, "build ms", second run |
| Build, shaders not cached (first run of a shader text) | 9.3 s (simulation ready at 2.0 s, renderer at 8.7 s) | `dcgrid --render --scene Sphere --res 256 --blocks <unused> --steps 1` |

Since the baseline, sizes no longer change the shader text, so the uncached case only happens once per library version or `userCode` (see T1 findings).
| Platforms run | macOS (M1) native, Chrome | CI only builds Linux, Windows, CUDA |
| Licence | GPL-3.0-only | |

## Use cases

Difficulty today: 🟢 easy, 🟡 moderate, 🔴 hard.

| # | Use case | Today | Main blockers |
|---|---|---|---|
| 1 | Teaching and browser explainers (CFD, graphics, physics) | 🟢 | WebGPU browser coverage, laptop GPUs, startup time |
| 2 | Graphics and simulation research | 🟢 | CUDA backend never run |
| 3 | Synthetic training data (smoke datasets, neural surrogates) | 🟢–🟡 | Batch scripting left to the user |
| 4 | Generative art, installations, web visuals | 🟢–🟡 | GPL for client work, startup time, frame rate |
| 5 | Offline VFX and motion design | 🟡 | No OpenVDB export or DCC plug-in, basic renderer |
| 6 | Wildfire and weather storytelling | 🟡 | No DEM loader or georeferencing, no forecast input, weather not validated |
| 7 | Qualitative wind and smoke previews for architecture and cities | 🟡 | No mesh → signed distance conversion |
| 8 | Web games and three.js scenes | 🟡–🔴 | Frame cost, startup time, GPL |
| 9 | Native game engines (Unity, Unreal, Godot) | 🔴 | Needs a WebGPU device the engines don't expose, GPL |
| 10 | XR | 🔴 | 72–90 Hz frame budget |
| 11 | Engineering CFD (ventilation, fire safety, drag) | 🔴 not a fit | No viscosity or turbulence model, no pressure or force output, unchecked solver accuracy, no validation |

## Targets

Each target has a measure, so it is either met or not. Targets marked **(cross-cutting)** move several use cases.

### Startup and speed (1, 4, 8, 10)

- **T1 Build under 1 s (cross-cutting).** From `create` until the simulation and its renderer are ready, every benchmark configuration, native on M1 and in Chrome, **with the shader cache cold**. Baseline 9.3 s cold, 0.4 s warm.
- **T2 Real-time profile.** A documented configuration (for example a 128³ adaptive grid and half-resolution rendering) that steps and renders in under 16 ms per frame on M1, and under 33 ms on a mid-range laptop GPU (an Intel Iris Xe or similar).
- **T3 Game budget.** A 64³ smoke volume composited into three.js costs under 4 ms of GPU time per frame on M1.
- **T4 Benchmarks off the M1.** The benchmark table includes at least one Windows/NVIDIA and one Linux machine.

### Platforms and confidence (cross-cutting)

- **T5 Browsers.** The demo and `npm test` checks run in Chrome, Safari and Firefox (the versions that ship WebGPU), and the results are recorded here.
- **T6 CUDA runs.** `dcgrid_cuda --headless` and the self-test checks for the CUDA backend run on an NVIDIA GPU, and golden images match the WebGPU backend within the tolerance.
- **T7 GPU tests in CI.** Self-test and golden images run automatically on a machine with a GPU (a self-hosted or GPU runner), not only by hand.

### Pipelines in and out (3, 5, 6, 7)

- **T8 OpenVDB export.** `dcgrid --render --fields ... --vdb` writes density, temperature and velocity grids that open in Blender and Houdini.
- **T9 Mesh to solid.** A helper (C API and npm) turns a triangle mesh into a signed distance volume for `setSolid`, under 1 s for 100k triangles at 128³.
- **T10 Terrain from elevation data.** Load a GeoTIFF heightmap (or a documented conversion path) into `setTerrain`, with the domain's position given in map coordinates.
- **T11 Batch generation.** An example script that produces N varied runs (randomised sources, solids, winds) as NumPy or VDB files, with throughput reported.

### Physics (6, 7, 11)

- **T12 Pressure output.** `readField("pressure")` and the net force and torque on each solid.
- **T13 Solver accuracy reported.** After projection, the remaining divergence (max and RMS) is reported per step and documented for the default iteration counts; an option iterates until a tolerance.
- **T14 Validation cases.** At least two standard cases compared against reference data and documented: a buoyant plume (rise height against an empirical plume model) and flow past a sphere or cylinder (drag or shedding frequency). Results here, whatever they show.

### Engines (8, 9)

- **T15 Native engine route.** One working integration path into a native engine: sharing a Dawn device with an engine's D3D12, Vulkan or Metal device, or exporting the rendered texture through a shared handle. A minimal sample proves it.

### Licence (4, 8, 9)

- **T16 Licence decision.** Decide between staying GPL-3.0-only, a dual licence (GPL plus commercial) or a permissive licence, and record the decision in library-design.md. This is a decision, not engineering work.

## Order

1. T1 (startup): it affects every interactive use case and has a single cause to find.
2. T2, T4, T5: know how fast it is on the hardware people have.
3. T8, T9: the cheapest way to open up offline graphics and architecture.
4. T6, T7: confidence beyond the M1.
5. T12–T14: only if engineering-adjacent use (6, 7) becomes a goal.
6. T15, T16: only if games become a goal.

## Progress

| Target | Status | Notes |
|---|---|---|
| T8 | prototype | `dcgrid --render --format vdb` and `sim.exportVdb()` in the npm package write OpenVDB files that Blender loads; see below |
| T11 | met | [examples/batch](../examples/batch): randomized runs as NumPy or VDB, reproducible, with throughput; see below |
| T9 | met | `dcgridMeshToSdf` and `dcgrid.meshToSdf()`: 100k triangles at 128³ in 70 ms natively (8 threads), 0.21–0.36 s in WebAssembly; see below |
| T2 | met on M1 | 14.6 ms per frame for a 128 adaptive grid at 640×360 (`raymarchStep` 1, `sampleLightVolume`), 6.4 ms for uniform 64; laptop GPUs and browsers not measured; see below |
| T5 | npm checks met | All 36 npm tests pass in Chrome 158, Safari 26.6, Firefox 161 and Edge 153 on macOS (`npm run test:browsers`). The demo was opened in the in-app Chromium browser only. Frame times: Chrome matches native, Safari takes about 1.5×. With two renders in flight, the real-time profile draws 60 fps in Chrome, 43 in Safari and 41 in Firefox; see below |
| T1 | partly met | Any size or block budget after the first: 0.3–0.55 s (was 9.3 s per new budget). The first compile per library version or `userCode`: 4.9–5.8 s cold (was 9.1–9.4 s), see option 3 below |

### T1 findings (2026-12-02)

- **The time is Metal's shader compiler on a cache miss.** Pipelines are ready in 70 ms when macOS's Metal cache (`$(getconf DARWIN_USER_CACHE_DIR)com.apple.metal`) already holds them. The 6.4–9.7 s first measured came from the first benchmark run after the shaders changed in `9a0a571`.
- **Cache misses are common.** `AdaptiveGrid::gridSource()` writes `M` (the block budget), `MIP2` and every buffer offset of `dcgrid_layout.json` into the WGSL as constants. So every block budget, scalar count, weather on or off, terrain size and `userCode` is a different shader text and compiles from scratch. So do the first run of every library version, and in the demo every change of grid size or block budget.
- **Where the cold time goes (Sphere, DCGrid 256, M1):** about 50 simulation kernels together take 1.8–2.0 s. Each of the three raymarch variants (`render`, `render_hdr`, `render_slabs`) takes about 3 s, and they finish one after another (at 5.0, 5.4 and 8.0 s), so compiles appear to run serially.
- **Experiment: compile only `render` up front** (`render_hdr` and `render_slabs` on first use): renderer ready at 5.0 s instead of 8.7 s, 6.0 s in total instead of 9.3 s. Reverted; not yet a change.

Options, cheapest first:

1. **Compile render variants on first use.** About −3.5 s cold before option 3; now about −1.3 s (`render_hdr`) and −1 s (`render_slabs`). Needs the renderer to report "not ready" (or busy) the first time an HDR or multi-simulation render is asked for, which changes behaviour callers see.
2. **Make the shader text independent of the size and budget.** *Done.* `M`, `NC`, `MIP2`, every region offset of `dcgrid_layout.json` and the uniform grid's `N` and `MIP` are upper-case fields of `Params`. New block budgets, resolutions and the uniform grid then build in 0.3–0.55 s (a whole `dcgrid --render` run with one step and one frame). Self-test, golden images (mean difference at most 0.001/255) and the 30 npm API tests pass. Step and render times did not change beyond noise (60 steps, 8 renders):

   | | Before: step / render ms | After: step / render ms |
   |---|---:|---:|
   | Sphere, DCGrid 256 | 42.2 / 157.2 | 40.1 / 155.6 |
   | Sphere, uniform 128 | 23.7 / 48.9 | 16.4 / 43.9 |
   | Clouds, DCGrid 256 | 71.5 / 214.7 | 72.4 / 206.6 |
3. **Make the raymarch kernel cheaper to compile.** *Done.* Metal inlines every function at every call, so what mattered was how many copies of the expensive functions each kernel holds, not what they do. Measured with a harness that compiles each entry point alone with a random constant in it, so the cache never hits (Dawn, M1, ms):

   | Pipeline | Before | After |
   |---|---:|---:|
   | `render` | 2,900–3,350 | 1,330 |
   | `render_hdr` | 2,900–3,230 | 1,270–1,300 |
   | `render_slabs` | 2,560 | 980 |
   | `light_volume`, `light_density`, `light_foreign` | 350, 220, 225 | unchanged |

   What changed, all giving the same results (golden images within 0.002/255, self-test, 30 npm tests):
   - `sceneNormal` took 12 inlined distance evaluations (6 `solidDistance`, 6 `sceneSDF`, each a loop over 8 solids through an 8-way texture switch); it now takes the six from one call in a loop. Knocking it out had saved 0.37 s, the solid loop 0.44 s.
   - `sceneSDF` calls `solidDistance` once instead of in both its branches.
   - The three surface cases (weather terrain, solid, floor) shade in one block, with one `lightmarchSurface` and one `surfaceLights`. The weather normal takes an `if` instead of a `select`, which evaluated both normals.
   - `render_slabs` calls `raymarchSegment` once: a ray that misses every domain is a single last slab.

   Tried and dropped: one `raymarch` call for both camera kinds in `shadePixel` saved another 0.35 s per variant, but rendered the sphere scene 6% slower in alternating runs (the basis camera's copy loses its constants), so `shadePixel` keeps two calls. A version of the normal loop without vector indexing at run time was no faster.

   Renders, alternating old and new binaries: Sphere DCGrid 116–122 ms against 118–128 ms, Clouds 144 ms against 146–157 ms, uniform 41 ms against 44 ms. Cold library build (`--render` with one step, random constant in every kernel): 4.9–5.8 s against 9.1–9.4 s. What remains is about 2 s for the simulation kernels and the render variants, which compile one after another.
4. **Simulation kernels** take about 2 s cold together; the same approach (counting inlined copies of `sampleGrid`, `initSample` and the solid distance) may apply.
5. Not measured yet: cold compile time in Chrome (Chrome keeps its own persistent shader cache per site) and on D3D12 or Vulkan.

### T8 findings (2026-12-02)

- **A writer without dependencies** ([tools/src/vdb.h](../tools/src/vdb.h), about 250 lines) writes `float` and `vec3s` grids as standard 5-4-3 trees (what OpenVDB calls FloatGrid and Vec3SGrid) from the dense volumes `readField` returns. Voxels at most a threshold (1e-6 for densities) are inactive. Leaves without active voxels are left out, and leaves store only their active values (OpenVDB's active-mask compression). Linking OpenVDB instead would bring TBB and more into every build, and could not run in the browser; this header could be compiled into the WebAssembly package as it is.
- **In the tool:** `dcgrid --render --fields density,velocity,... --format vdb` writes one `.vdb` per frame with a grid per field, named after it. Coordinates are meters in the domain's frame (y up), with voxel centers where `readField` samples. Velocity is a vec3s grid; densities, extra scalars, cloud, ice, ash and rain are fog volumes.
- **Checked with OpenVDB in Blender 4.2** (no OpenVDB reader is installable here: no Python wheel, and Blender's Mantaflow crashes when baking headless, so there is no reference file):
  - Every file loads without errors, with the right grid names, types and channels, with and without active-mask compression.
  - An asymmetric box of density turned into a mesh (Volume to Mesh) has the expected extent on every axis. Blender places it half a voxel further along each axis than OpenVDB's convention (voxel centers at index × size + translation), as it does for all VDB files.
  - Velocity components: halves set to (1, 0, 0), (0, 1, 0) and (0, 0, 1) render as red, green and blue with an emission shader reading the attribute. **Blender's volume clipping (default 0.001) culls space by a vector grid's first component**, so where velocity has no x component it looked empty until `clipping` was set to 0.
  - The sphere plume after 60 steps renders in Cycles with the shape of the library's own render.
- **Sizes:** sphere scene at 128 × 256 × 128 with density and velocity: 52 MB, nearly all velocity (dense, 12 bytes per voxel). Clouds at 128 with five fields: 17.7 MB (the same fields as `.npy`: 32 MB).

Not done yet:

1. **Smaller files:** half floats (OpenVDB's `_HalfFloat` grids) would halve them; velocity only where there is density is the usual choice for VFX; zlib compression needs zlib (OpenVDB's Blosc needs Blosc).
2. **Houdini** has not opened a file (not installed here).
3. **The npm package:** *done.* `sim.exportVdb(fields, size?)` runs the same writer (`lib/src/vdb.h`) in the WebAssembly build; an npm test checks the file's header and grids, and Blender loads its files.
4. **Axes and units:** y-up meters suit Houdini. Blender users rotate the object 90° about x and usually scale it down; an option for z-up or kilometers would save them that.

### T11 findings (2026-12-02)

- **[examples/batch](../examples/batch)** runs the npm package in Node on Dawn. It generates N scenes from seeds: a plume from an inflow disk or a source ball, up to three spheres, a crosswind, and random buoyancy, confinement, dissipation and advection. It writes each run's parameters (`meta.json`) and its fields as NumPy arrays, OpenVDB files or both, and reports steps per second, runs per minute and MiB written. CI type-checks it against the packed package.
- **The adaptive grid makes runs depend on GPU timing when steps overlap.** It applies refinement scores when their readback arrives, so with two steps in flight the same seed gave total smoke mass differing by up to 5% between invocations, even one simulation at a time. Waiting for each step before the next makes runs exact: the same masses to six digits across invocations and with 1, 2 or 4 simulations at once. The example waits by default; `--overlap` opts out. The npm README says so under Behavior.
- **Throughput (M1, 200 steps per run):** at 64³, waiting with 4 simulations at once reaches 662 steps/s, more than overlapping steps (573); at 128³, waiting with 2 at once reaches 105 steps/s against 119 overlapping.
- **Found on the way:** `setInflowMap` read 4 floats per face cell whatever the array held, so a mask of one float per cell turned the plume into NaN. The TypeScript wrapper now rejects arrays of the wrong length (npm test). The C API cannot check the length and documents it.

Followed up:

1. **Timing-independent adaptation: deferred.** Scores describe the topology they were computed on, so a readback requested in step N must be applied before any other adaptation. With a lag of one step, that means waiting for it, which the example already does. Overlapping steps and exact results together would need adapting every other step on a fixed two-step lag, which changes the dynamics, for at most 13% more throughput (128³, two simulations at once; waiting already wins at 64³). Not worth the library change unless interactive use needs exact runs.
2. **Python: a helper, not bindings.** [examples/batch/python/dcgrid_batch.py](../examples/batch/python/dcgrid_batch.py) writes scenes as JSON, runs the example with `--scenes`, and loads the fields as memory-mapped numpy arrays; [sweep.py](../examples/batch/python/sweep.py) runs a crosswind sweep written in Python, where the smoke's centre moves downwind with the wind (1.9 km at 0 m/s, 4.1 km at 20–40 m/s, where it starts leaving through the outflow face). It still needs Node. Real Python bindings (a native module on the C API with Dawn, built as wheels per platform) are a project of their own.
3. **Scenario variety: done.** Plumes now carry heat in a temperature field half the time and have moving spheres; weather runs vary the wildfire and clouds presets' wind, heat, humidity and ignition. `--scenes` replays a run's meta.json exactly (checked: the same density as the generated run, and the moving solids move and bounce). Wildfire runs at 64³ reach 260–400 m/s updrafts, which is worth a look at the preset's physics at low resolution.

### T5 findings (2026-12-04)

- **The npm tests run unchanged in browsers.** [js/test/browser/index.html](../js/test/browser/index.html) loads `test/api.test.mjs` through an import map. The map points its three Node imports at small browser stand-ins: `node:assert/strict`, `node:test`, and `webgpu` (which becomes `navigator.gpu`). `npm run test:browsers` ([js/scripts/browser-test.mjs](../js/scripts/browser-test.mjs)) serves the package and opens the page in each installed browser. Chrome, Edge and Firefox get throwaway profiles, and the script quits them afterwards; Safari's window stays open. It prints what each page posts back. Each result carries its run's token, so a page that reports after its browser's timeout isn't counted for the next browser.
- **Results on an M1 Mac (macOS 26.6):**

  | Browser | npm tests |
  |---|---|
  | Chrome 158 | 36 of 36 |
  | Safari 26.6.2 | 36 of 36 |
  | Firefox 161 | 36 of 36 |
  | Edge 153 | 36 of 36 |

  Nothing needed changing for any browser: field readback, checkpoints, OpenVDB export, mesh solids, custom WGSL, multi-domain renders and canvas compositing all behave as on Dawn for Node.
- **Frame times in the browser** (`npm run test:browsers -- --realtime`, [js/test/browser/realtime.html](../js/test/browser/realtime.html)). This runs T2's configurations two ways. The first is as `dcgrid --realtime` does: a step and a render (640×360, into a texture) per frame, as soon as the previous ones allow. The second is as a page does: a step and a render into a 1280×720 canvas at half scale on each animation frame, counted over 5 s.

  | Configuration | Native | Chrome | Safari | Firefox |
  |---|---:|---:|---:|---:|
  | Sphere, adaptive 128, defaults | 54 ms | 40 ms, 18 fps | 73 ms, 11 fps | 100 ms, 10 fps |
  | Sphere, adaptive 128, `raymarchStep` 1, `sampleLightVolume` | 14.7 ms | 14.8 ms, 32 fps | 21.9 ms, 29 fps | 100 ms, 19 fps |
  | Open plume, adaptive 128, `raymarchStep` 1.5, `sampleLightVolume`, `lightResolution` 64 | 14.6 ms | 14.7 ms, 32 fps | 23.5 ms, 30 fps | 100 ms, 22 fps |
  | Sphere, uniform 64, `raymarchStep` 1 | 6.4 ms | 6.6 ms, 60 fps | 9.8 ms, 60 fps | 100 ms, 20 fps |

  (The native "defaults" row used 32 shadow samples at 640×360 too.)
- **Chrome** runs as fast as native. **Safari** takes about 1.5 times as long per frame.
- **Firefox reports finished GPU work only every 100 ms.** `device.queue.onSubmittedWorkDone()` after an empty submit takes 100 ms in Firefox, against 0–0.1 ms in Chrome and Safari. A host that waits for a step or render to finish before submitting the next (`stepsInFlight`, `renderer.busy`, as the demo does) is therefore held to about 10 waits per second. The GPU work itself is not slow there.
- **Animation frames halve the rate near 16 ms.** At 15 ms of GPU work per frame, Chrome shows 32 fps, not 60. The renderer is busy until its completion callback, which lands just after the next animation frame, so every other frame is skipped.
- **Fixed: two renders in flight** (2026-12-04). `render()` never required the last render to have finished: the GPU runs submissions in order. Only the hosts waited, on `renderer.busy`. `renderer.inFlight` (`dcgridRendererInFlight`) now counts the renders the GPU hasn't finished. The demo, the basic example, the native window and the README's loop render while fewer than 2 are in flight. Renders per second on animation frames, by renders/steps allowed in flight (real-time profile, sphere scene):

  | Browser | 1 / 2 (before) | 2 / 2 (now) | 4 / 4 |
  |---|---:|---:|---:|
  | Chrome | 31 | 60 | 60 |
  | Safari | 29 | 43 | 47 |
  | Firefox | 22 | 41 | 44 |

  On animation frames, Firefox gets its completions every 50 ms or so rather than every 100 ms, and with two renders in flight it reaches 41–52 renders per second. Uniform 64 runs at 60 in Chrome and Safari either way, and at 41 (two in flight) or 52 (four) in Firefox. More than two in flight adds little and delays what the user sees by more frames.

Not done:

1. **The demo in Safari and Firefox**: opened only in the in-app browser (Chromium). The pages above exercise the same library paths, including canvas rendering.
2. **Firefox's completion latency** still costs it about a third of its frames against Chrome. Its time per frame when waiting for each frame (100 ms) is its callback timer, not its GPU.

### T2 findings (2026-12-04)

Measured with `dcgrid --realtime`. Each frame records a step and a render, with at most one step and no render already in flight, as the demo and an interactive host run them. Times are the wall clock per frame over 400 frames after 100 to let the smoke develop, native on M1. The render scales up to the window, as the demo's `scale` does.

**Where a frame went** (sphere scene, 128 adaptive grid, 8000 blocks, 640×360): 7 ms step, 50 ms render, 54 ms per frame. The raymarch pass was 98% of the render. Three changes brought it to 8 ms:

1. **Surface marches stop at the domain** (always on). Most of the image is floor, and each floor pixel sphere-traced the solids toward the sun for up to 100 steps; rays that missed went on until they were far away. Camera rays traced the solids all the way to the floor. Both now run only where the ray crosses the domain: solids outside it take no part in the simulation either. At 1280×720 on the uniform 128 grid the raymarch fell from 35 to 11 ms without solids, and the uniform 64 render from 15 to 4 ms at 640×360. The golden images still match; the weather scenes differ by a few hundred pixels at the terrain's edge.
2. **`raymarchStep`** (new): the raymarch's step in cells, half a cell by default. One cell cut the adaptive render from 34 to 21 ms with little visible change.
3. **`sampleLightVolume`** (new): raymarch the density the light volume already holds, a texture recomputed after each step at `lightResolution`, with hardware filtering, instead of looking cells up in the adaptive grid's hash table. It cut the render from 21 to 8 ms. It renders smoke only: extra fields' colors and glow need the grid, and weather scenes always sample it. The resolution is the light volume's, by default 128 along the longest axis, so it shows less detail than the finest cells of a 256 domain.

| Configuration (M1, native) | ms per frame | step alone | render alone |
|---|---:|---:|---:|
| Sphere, adaptive 128 (8000 blocks), 640×360, defaults | 54 | 7.0 | 50 |
| Sphere, adaptive 128, 640×360, `raymarchStep` 1, `sampleLightVolume` | **14.7** | 7.4 | 8.1 |
| Open plume, adaptive 128, 640×360, `raymarchStep` 1, `sampleLightVolume`, `lightResolution` 64 | 16.3 | 6.9 | 9.9 |
| Open plume, same with `raymarchStep` 1.5 | **14.6** | 7.0 | 8.0 |
| Sphere, uniform 64, 640×360, `raymarchStep` 1 | **6.4** | 2.6 | 4.5 |
| Sphere, uniform 64, 1280×720, `raymarchStep` 1 | 11.5 | 2.7 | 10.3 |
| Open plume, uniform 64, 1280×720, `raymarchStep` 1 | 10.1 | 1.3 | 9.2 |

The open plume's domain is a 128³ cube, so its light volume is four times the sphere's (128 × 128 × 128 against 64 × 128 × 64). Recomputing it after every step cost 9.5 ms there, which is why it uses `lightResolution` 64. Rendered at 640×360, the plume looks nearly the same with each of these settings as with the defaults (76 ms per frame).

**Real-time profile:** an adaptive grid of 128 with 8000 blocks, or a uniform grid of 64, rendered at half resolution (640×360 scaled to 720p), with `raymarchStep: 1` (1.5 for cube-shaped domains), `sampleLightVolume: true` on the adaptive grid, and `lightResolution: 64` where the domain is a cube.

Not measured yet: a mid-range laptop GPU (the 33 ms half of T2) and browsers. The demo has both settings (Raymarch step, From light volume) for trying them in Chrome.

### T9 findings (2026-12-04)

- **On the CPU, in the library core** ([lib/src/mesh.cpp](../lib/src/mesh.cpp)), so it works with either backend and in the npm package, without a device. `dcgridMeshToSdf(mesh, size, padding, thickness, sdf, placement)` writes the volume and the box it spans; `dcgrid.meshToSdf({ positions, indices }, { resolution, thickness })` returns `{ volume, placement }` for `setSolid`.
- **Three passes:**
  - Exact distances to each triangle for the voxels within two voxels of its bounds, keeping the nearest point on the mesh.
  - Elsewhere, a separable distance transform (Felzenszwalb and Huttenlocher) finds the nearest of those voxels, and the distance is measured to that voxel's nearest point. So it is never too small, because that point is on the mesh. Taking the transform's own distances instead underestimated them by up to a factor of √2.
  - The sign comes from ray parity along each axis, by majority, so a small hole or a stray triangle does not flip whole rows. Rays are offset by odd fractions of a voxel so they miss edges and vertices.
- **Accuracy** (self-test, a torus at 64 × 32 × 64): within 0.3 mm near the surface, from facets of the mesh; at most a third of a voxel off further out; no voxel with the wrong sign, including the torus's hole.
- **Speed on M1:** 102,400 triangles at 128³ in 58–70 ms natively and 0.21–0.36 s in WebAssembly (one thread).
- **Not done:** reading mesh files (OBJ, STL, glTF) is left to the caller. Three.js users already have `geometry.attributes.position` and `geometry.index`. Open or thin surfaces (sails, leaves, single walls) take a `thickness`: the solid is then a shell that thick around the surface (its unsigned distance less half the thickness), with no inside to decide. To block the flow a shell needs to be about a finest cell thick. A closed mesh with self-intersections or small holes gets a sign only as good as the majority vote. Generalized winding numbers would be robust but cost O(triangles × voxels) without a hierarchy.

### Wildfire check (2026-12-02)

The batch example's wildfire runs reached updrafts of 260–400 m/s. In real fire plumes they are about 10–30 m/s, up to about 50 m/s in extreme fires.

**What it looks like:** the preset renders plausibly. After 120 s a dark smoke column about 1–2 km tall rises from the burn scar (blobby at 64³, detailed at 256³). The extreme speeds barely move the smoke: they sit in the ground cell layer, against the floor.

**Measured** (Wildfire preset, M1; scripts in the session's scratchpad):

| | 64³ (156 m cells) | 128³ (78 m) | 256³ (39 m) |
|---|---:|---:|---:|
| Fastest updraft, 20–120 s | 257–303 m/s | 133–362 m/s | 119–198 m/s |
| Hottest air | 377–397 K, about 105 K above ambient | same | same |

- **Not converging with the time step:** at dt 1, 0.5 and 0.25 s the fastest updraft after 60 s is 300, 350 and 470–560 m/s. On flat ground it is 150–170 m/s at every dt (the hill roughly doubles it).
- **The fastest air is in the ground row:** on flat ground after 10 s, up to 92 m/s straight up in the bottom cell layer, against 16–21 m/s one layer up, and most of the kinetic energy is in that layer. A real buoyant plume speeds up with height.
- **Ruled out:** vorticity confinement (the preset's 10 m/s; off changes nothing), pressure-solver iterations (4–8× more changes nothing), the wind, and the core solver. A heated plume without the weather extension gains 70–94% of its buoyancy work as kinetic energy, with a thick heat source, a one-cell heat layer on the floor, and heat above a solid floor slab, on both grids.

**Likely cause:** `apply_emission` (weather.wgsl) sets the air of each ground cell to the ground's temperature every step, weighted by how much of an 18 m layer above the ground the cell holds, which is all of it for cells 39–156 m tall. So the heating:
- ignores the cell's size (a 156 m column takes the full ground temperature at once, where a fire releasing 50 kW/m² heats it by about 0.3 K/s);
- is applied per step rather than per second, so smaller steps heat harder;
- pins the ground row hot, where the collocated pressure projection (a cell's divergence uses only its neighbours' velocities) removes little of the vertical velocity next to the floor.

Buoyancy acts on that temperature before advection carries the heat away, which is why a budget from the temperatures read after each step (about 380 K) undercounts the forcing.

**Experiment (reverted):** scaling the heating by the 18 m layer's share of the cell's height roughly halved the speeds (64³: 115–150 m/s; 256³: 90–120 m/s) without fixing them.

**Proposed fix:** heat the air from a heat flux (W/m², from the burning fuel) per second of simulated time: dT/dt = flux / (ρ c_p × cell height). Bound the flux by measured fire intensities (about 10–100 kW/m²), then check that updrafts converge with dt and resolution and land in the 10–50 m/s range. This changes the weather model, so the golden images for the weather scenes will change.

**Also found in weather.wgsl:**
- `R_GAS` is 8.134; the gas constant is 8.314 J/(mol·K), which looks like swapped digits. It enters the dry-air gas constant and the heat capacity.
- `LATENT` is 438 kJ/kg; water's latent heat of vaporisation is about 2,500 kJ/kg. Both come from the original weather code.
- In the npm package, `describeScene`'s third argument is a base that the preset's values overwrite: overrides placed there (vorticity confinement, weather settings) are silently dropped. Override the returned `desc` instead.

**Fixed (2026-12-02):**

- **Constants:** `R_GAS` is 8.314 J/(mol·K). Latent heats are 2,501 kJ/kg for vaporization, 2,834 for sublimation and 334 for fusion, each used for its own phase change (one 438 kJ/kg value served all three).
- **Ground-air exchange as fluxes** (`apply_emission`). Each flux is spread over the cells of the 18 m surface layer by their share, divided by their height, so every grid gets the same heat per square metre and second. The surface layer's e-folding length no longer has dt in it.
  - **The ground's own warmth and moisture:** a bulk transfer law, flux = ρ c_p u (T_ground − T_air) with u = 0.05 m/s, about 240 W/m² over ground 4 K warmer than the air. It's integrated exactly over dt and converted to the potential temperature the air holds.
  - **The fire:** heats the air by its combustion heat. Burned fuel × 18.78 MJ/kg × a convective fraction of 0.7 gives about 250 kW/m² where the model's fuel burns at its full rate. Measured flaming-zone intensities are about 0.1–1 MW/m².
  - **Smoke:** ash is a concentration in kg/m³, with a particulate yield of 0.5% of the burned fuel (grass fires: about 0.5–1%). The renderer uses a mass extinction coefficient of 3.5 m²/g (wildfire smoke: about 3–5).
- **Ambient humidity:** the air starts with relative humidity `emitRelativeHumidity` up to 3 km (drier above) and brings it in through open faces. It used to start dry, so clouds formed only from vapor that the ground's instant saturation added.
- **Flames** glow near the ground at the burning ground's temperature, fading into the air's over the surface layer (rendering only): flames are thinner than a cell.
- **Scene dimensions:**
  - **Per-scene `extent`:** in `scenes.json` (and `DCGridSceneView.extent`): the length `resolution` cells span. The wildfire is 5 km instead of 10, so its physically sized plume fills the frame much as the old one did. (At 2.5 km, the smoke filled the domain within 300 steps.)
  - **Hill and ignition:** the hill rises by a fifth of the domain's width, and the ignition ellipse is a fixed share of the domain, half as elongated as before (four cells wide at 64³).
  - **Clouds over mountains:** humidity 0.85 instead of 0.7, since the ground no longer saturates the air instantly.
  - **Thumbnail:** the demo's wildfire thumbnail is taken at step 200.
- **`describeScene(scene, resolution, base)`** in the npm package merges `base` over the scene as a JSON merge patch (npm test).

**After the fix** (wildfire at 5 km; fastest updraft in fluid cells, leaving out cells mostly inside the terrain, where velocity is not constrained):

| | t = 100 s | 200 s | 300 s |
|---|---:|---:|---:|
| 64³ (78 m cells), dt 1 | 12 m/s | 38 m/s | 32 m/s |
| 128³ (39 m) | 29 m/s | 29 m/s | 31 m/s |
| 256³ (20 m) | 36 m/s | 32 m/s | 40 m/s |

| Fastest updraft after 120 s | dt 1 | dt 0.5 | dt 0.25 |
|---|---:|---:|---:|
| 64³ | 19 m/s | 13 m/s | 10 m/s |
| 128³ | 29 m/s | 18 m/s | 15 m/s |

- Before the fix: 120–560 m/s, growing as the step shrank.
- Now every value is within the 10–50 m/s of real fire plumes, and the three resolutions agree from 100 s on.
- Smaller steps still give somewhat weaker updrafts (about 2× from dt 1 to 0.25). This fits the extra smoothing of more semi-Lagrangian steps and the surface model's fire spread, which also steps with dt; it is not the earlier runaway.

**Look:**
- **Wildfire:** a column rises over the burn scar, ringed by a glowing front. The smoke is denser than before (the old code reset smoke near the ground every step), and over the cooled burn it stays low.
- **Clouds over mountains:** forms its cloud on the upwind side of the main peak and along the ridge, as the README image shows. It forms as ice: the reference atmosphere is below freezing above sea level.
- **Golden images:** both weather scenes' are updated; the other five are unchanged.

**Velocity inside solids (fixed 2026-12-02):**
- **The problem:** cells that solids fill completely (fluidity 0) kept whatever advection wrote into them, because the projection and the sampling weight every cell by its fluidity and leave these alone. The flow wasn't affected, but readbacks, `sampleField`, VDB export, checkpoints and the velocity debug view showed up to 45 m/s inside the wildfire's terrain and 124 m/s inside the sphere obstacle (99th percentile 102 m/s).
- **The fix:** `apply_pressure` now sets these cells to the velocity of the solid they lie in (zero in still solids and the terrain, the rigid motion in moving solids), on both grids.
- **Checks:** they read zero (an npm test checks a still and a moving solid). The golden images match within tolerance: the vorticity used for refinement scores and confinement now sees zero inside solids, which moves a few pixels.
- **Partly solid cells** keep their fluid part's velocity, which follows the flow around them.
