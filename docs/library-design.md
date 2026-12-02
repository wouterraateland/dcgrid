# DCGrid as a library: design

Status: phases 1–5 done (2026-12-01). One library (`lib/`) replaces the two host implementations (TypeScript in `web/`, C++/Vulkan in `native/`); the browser demo, the native tools, the CUDA app and other people's code all use it.

## Decisions

| Question | Decision |
|---|---|
| Who uses the library | Web/JS developers and native C/C++ code (engines, research code) |
| How the app is distributed | The browser demo is the only distributed app; native builds are developer tools |
| What native tools must do | Headless benchmark, per-kernel GPU profiling, desktop window, offline rendering |
| How users describe a scene | Volumes: up to 8 solid and 4 source volumes (density or velocity), each placed in a box, plus per-face domain boundaries |
| Rendering | An optional render module; the core only simulates and exposes fields |
| CUDA | A backend behind the same API, supporting the core smoke solver; features it lacks report "unsupported" |
| Licence | GPL-3.0 (unchanged) |

Decisions made while building it:

| Question | Decision |
|---|---|
| Solid volume | A signed distance in meters (negative inside), not occupancy: fluidity and the rendered surface both come from it, and an analytic sphere or height field sampled into it reproduces the old scenes |
| Volume sampling | Voxels on the domain's corners (voxel 0 at the origin, n − 1 at the far side), trilinear, half precision on WebGPU. Cell-centered voxels lost thin terrain near the floor |
| Faces | Per face: no-slip, free-slip, inflow (uniform, or a map with a value per finest cell of the face) or outflow. Where faces meet: inflow, then no-slip, outflow, free-slip, then the lower index |
| Weather | An extension with its own terrain, which joins the solids; faces and sources apply as elsewhere (`DCGRID_FACE_WIND` blows the weather's wind through a face). Adaptive grid only |
| Extensions | `DCGridDesc`, `DCGridStepParams` and `DCGridRenderSettings` start with `nextInChain`, a list of `{next, sType}`-headed structs as in WebGPU (`DCGridWeatherDesc`, `DCGridWeatherStepParams`). New settings arrive as chained structs, so the core structs keep their size; unknown types are rejected. Getters fill the structs the caller chains |
| Lifecycle | Nothing blocks: pipelines compile asynchronously, resets run over several polls, `dcgridPoll` advances both. A step counts as in flight until its score readback has arrived |
| Renderer | A separate module (`dcgrid/render.h`) whose pipelines compile on first use; the core only compiles simulation kernels |
| JS binding | A C shim that takes JSON for descriptions and settings, so the TypeScript wrapper never mirrors struct layouts |
| CUDA | Ready at creation, synchronous adaptation as in the original; volumes as CUDA textures, inflow maps in device memory |
| Grid sizes in shaders | Uniforms (upper-case `Params` fields), not constants written into the WGSL: each size or block budget made new shader text, which Metal compiled from scratch in about 9 s on M1. Same step and render times |

## Architecture

```
lib/
├── include/dcgrid/  dcgrid.h (C API, all backends), webgpu.h, render.h, cuda.h
├── src/             api.cpp + scenes.cpp (dcgrid_core: no GPU dependency)
│                    gpu, simulation, dcgrid, uniformgrid, weather, webgpu_api (dcgrid: WebGPU backend)
├── shaders/         WGSL kernels, raymarcher, field output, dcgrid_layout.json
└── scenes.json      preset scenes as volumes, faces and inflow maps

js/      Emscripten build (emdawnwebgpu) + TypeScript wrapper → npm package "dcgrid"
web/     browser demo on js/
examples/basic/  the npm package in a minimal Vite app (CI builds it from the packed package)
tools/   dcgrid: window, --benchmark [--profile], --render, --check, --selftest, --golden (Dawn or wgpu-native)
cuda/    CUDA kernels as a backend of the C API (src/api_cuda.cpp) + viewer and headless app
tests/golden/  reference renders for dcgrid --golden
```

- **One host.** The C++ core runs natively and, compiled to WebAssembly, in the browser. A JS `GPUDevice` crosses into wasm with emdawnwebgpu's `importJsDevice`, so a page keeps its own device and the library records into it.
- **Native** builds run on Dawn's prebuilt releases (or wgpu-native with `-DDCGRID_WEBGPU=wgpu`). Dawn uses the browser's shader compiler (Tint), so native renders match the browser.
- **Packaging.** `cmake --install` installs `dcgrid_core`, `dcgrid`, the headers and a CMake package (`find_package(dcgrid)`); consumers link their own WebGPU implementation. `js/` builds the npm package, published as [`dcgrid`](https://www.npmjs.com/package/dcgrid) (0.2.1).

The C API is in [lib/include/dcgrid/dcgrid.h](../lib/include/dcgrid/dcgrid.h) and its backend headers.

## Phase 1 results

- `lib/` (static library `dcgrid`) and `tools/` (`dcgrid`: window, `--benchmark [--profile]`, `--render`, `--check`) replace `native/`. The library takes a `WGPUDevice` and a function that processes WebGPU callbacks (`GpuContext`); it never creates the device.
- **Parity.** Same protocol (reset, 30 steps, one 1280×720 render) on the three benchmark configurations. C++ host on Dawn against the TypeScript host on Dawn: identical for sphere DCGrid and the uniform grid, mean difference 0.008/255 for clouds (no pixel off by more than 16). On wgpu-native: mean differences 0.000–0.011/255.
- **Speed (Apple M1, ms per step / render).** Sphere DCGrid 41 / 58, sphere uniform 19 / 14, clouds 76 / 107 on Dawn, against 41 / 63, 21 / 20, 76 / 196 on the Vulkan port and 44 / 78, 24 / 19, 78 / 240 on wgpu-native. Building a simulation takes 1–2.4 s on Dawn (pipeline compilation) against under 0.1 s on wgpu-native.
- **Params layout check.** The naga reflection check went away with the Rust crate. In its place, `checkParamsLayout` runs on the device: a generated shader copies every component of the uniform to a buffer and the host compares it with what it packed, so it checks against whichever compiler runs the shaders (also in the browser later).
- **Shader change.** wgpu-native's Metal backend cannot add to a `vec3<i32>` struct field that Metal packs (`packed_int3`); `Sample.x0` in `dcgrid.wgsl` is now a `vec4i`.
- **Still blocking.** `reset()` (and building a simulation) waits on the GPU by polling, which a browser cannot do. Phase 2 has to make it asynchronous.

## Phase 2 results: WebAssembly and npm

- `js/` builds the library with Emscripten 7.0.1 and `--use-port=emdawnwebgpu` (660 KB of WebAssembly, 230 KB gzipped) plus a TypeScript wrapper. The demo in `web/` runs on it; `web/src/dcgrid.ts`, `uniformgrid.ts`, `simulation.ts`, `gpu.ts`, `params.ts`, `layout.ts` and `weather.ts` are gone.
- **Making it non-blocking.** `reset()` and pipeline creation used to wait on the GPU. Pipelines now compile with `createComputePipelineAsync` (which also cut native build time from 1–2.4 s to 0.25–0.4 s on Dawn, M1), the five initial adaptation rounds run one per poll, and map and submission callbacks keep their own state alive so destroying a simulation never waits.
- **Parity.** The three benchmark configurations through the npm package (on Dawn for Node) against the native tool: mean differences 0.002, 0.000 and 0.008/255, no pixel off by more than 13.
- **Speed.** In Chrome (M1), the sphere scene on DCGrid takes 34 ms per step with two steps in flight (43 ms waiting after each), and recording a step costs 1.7 ms of CPU, against 36 ms natively on Dawn. The wasm overhead risk did not materialize.
- **Found on the way.** The adaptive grid's readback could arrive after a step reported done, so steps adapted on a different schedule in the browser than natively; `stepsInFlight` now includes it. Dawn for Node frees its instance when the `gpu` object is garbage collected even while a device still uses it (a crash in tests, not in the library).

## Phase 3 results: library API

- Scene IDs, `GEOMETRY_*` and `BOUNDARY_*` are gone from the shaders. `@group(2)` binds the scene: solid distance, density and velocity sources (3D textures), inflow maps (a 2D array texture, one layer per face). The preset scenes are helpers (`dcgridSceneDescribe`, `dcgridSceneApply`) that compute these from `scenes.json`.
- New output: `dcgridSampleFieldWebGPU` resamples density, velocity, fluidity or cell size into a 3D texture.
- **Parity with phase 1** (native, same protocol): sphere DCGrid 0.004/255, sphere uniform 0.0005/255 (two silhouette pixels: the sphere is now sampled from a volume), clouds identical, open plume identical on both grids (the inflow map reproduces the old inlet exactly), wind over hills 0.08–0.11/255 (one-pixel lines along the terrain's edges).
- **Bugs caught by the self-test**: the solid distance was clamped to zero inside the domain (fluidity 0.5 inside solids), and volumes with cell-centered voxels lost the thin terrain near the floor.

## Phase 4 results: CUDA backend

- `dcgridCreateCUDA` runs `cuda/src` behind the same API: solid and source volumes as CUDA textures, per-face boundaries with inflow maps, the static, vorticity and density criteria (the original only used the static one), field output into device memory. It also takes the pressure solver's iteration counts and density dissipation. The weather extension, the render module, extra scalar fields, focus points, criterion weights, score sources, buoyancy, vorticity confinement, MacCormack advection and WGSL hooks report `DCGRID_ERROR_UNSUPPORTED`. The CUDA app uses the C API and the preset scenes.
- Two fixes in the original: the block score summed a ninth subblock from the next block, and blocks with a zero score could never move (they can on WebGPU).
- **Not run.** There is no NVIDIA GPU here. Every changed CUDA file compiles with clang's CUDA mode against CUDA 12.6 headers (device code to PTX, host code to objects); linking needs nvcc, which CI's CUDA job provides.

## Phase 5 results: packaging and CI

- CMake install and package config (tested with a separate project linking `dcgrid::dcgrid` and Dawn), and the npm package, published as `dcgrid` 0.2.1. It ships the project licence and the notices of the third-party code compiled into the WebAssembly (nlohmann/json, Emscripten). Installed from the registry, it passes the API tests and bundles with Vite.
- CI builds the native tool on Linux, macOS and Windows (and on wgpu-native), the WebAssembly package and the demo, and the CUDA backend in `nvidia/cuda`. GitHub's runners have no GPU, so the GPU checks run locally: `dcgrid --selftest`, `dcgrid --golden tests/golden` (7 preset renders, identical run to run on M1) and `npm test` in `js/`.
- Embedded shaders are byte arrays now: MSVC limits string literals to about 16 KB and `dcgrid.wgsl` is twice that.

## Risks and open questions

- **Platforms not run.** Linux and Windows builds are only checked by CI; the CUDA backend has not run on a GPU; the browser demo was checked in Chrome only.
- **Deployment.** GitHub Actions builds the demo (including the WebAssembly) and deploys it to Vercel prebuilt; Vercel's own builds are off.
- **Publishing.** Releases publish from GitHub Actions with npm's trusted publishing on a `js-v*` tag (release.yml, `npm` environment), without a stored token. The registry also holds a deprecated placeholder version `0.0.0-stage` from npm's staged publishing; `0.2.0` and `0.2.1` have the same code.
- **Volume input cost.** Host volumes are converted to half floats on the CPU. Region updates (`dcgridUpdateSolid`) and caller-owned textures (`dcgridSetSolidTextureWebGPU`) avoid re-uploading whole volumes, but a texture-backed solid still recomputes the fluidity of every cell when it changes.
- **CUDA and threads.** All CUDA simulations share one `__constant__` parameter block per device. Each CUDA call holds a process-wide lock while it selects its device, copies its simulation's parameters and launches its kernels on the legacy default stream, where the next copy waits for them. Two simulations can step from two threads, but their calls take turns on the host; moving the parameters into per-simulation device memory (131 uses in the kernels) would let them overlap. The support matrix is in `lib/include/dcgrid/cuda.h`. Neither has run on an NVIDIA GPU.
- **Golden-image tolerance.** The thresholds (mean 0.5/255, 0.2% of pixels off by more than 16) are a guess for other GPUs; the references come from an Apple M1.
