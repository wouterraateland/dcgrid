# DCGrid as a library: design

Status: phase 1 done (2026-12-01); phases 2–5 proposed. Replaces the two host implementations (TypeScript in `web/`, C++/Vulkan in `native/`) with one library that the browser demo, the native tools and other people's code all use.

## Decisions

| Question | Decision |
|---|---|
| Who uses the library | Web/JS developers and native C/C++ code (engines, research code) |
| How the app is distributed | The browser demo is the only distributed app; native builds are developer tools |
| What native tools must do | Headless benchmark, per-kernel GPU profiling, desktop window, offline rendering |
| How users describe a scene | Volumes: a solid volume and source volumes (density, velocity), plus per-face domain boundaries |
| Rendering | An optional render module; the core only simulates and exposes fields |
| CUDA | A backend behind the same API, supporting the core smoke solver; features it lacks report "unsupported" |
| Licence | GPL-3.0 (unchanged) |

## Architecture

```
libdcgrid (C++17, C API: include/dcgrid.h)
├── core: block tables, adaptation (score readback, move/refine selection), step orchestration
├── backend/webgpu: WGSL kernels (today's web/src/shaders), on webgpu.h
├── backend/cuda: today's cuda/src kernels, adapted to the API
├── render (optional): light volume + raymarcher (WebGPU; CUDA has its own)
└── scenes (helpers): fill solid/source volumes for the sphere, hills, terrain and weather presets

Builds
├── native: static/shared library + CMake package (consumers bring a WGPUDevice)
├── wasm: Emscripten + emdawnwebgpu → npm package "dcgrid" (TypeScript wrapper, takes a GPUDevice)
└── tools/dcgrid: one native app (benchmark, --profile, offline render, desktop window)
```

- **One host.** The C++ core runs natively and, compiled to WebAssembly, in the browser. A JS `GPUDevice` crosses into wasm with emdawnwebgpu's `importJsDevice` (needs Emscripten 4.0.10 or later), so a page keeps its own device and the library records into it.
- **The browser demo** keeps its HTML panel in TypeScript and drives the npm package. `web/src/dcgrid.ts`, `uniformgrid.ts` and `gpu.ts` go away.
- **The native tools** replace the Vulkan port (`native/`, including the naga crate and the Vulkan runner). They run on **Dawn**, which now publishes prebuilt releases for macOS, Linux and Windows (and the `emdawnwebgpu` package for phase 2). Dawn uses the browser's shader compiler (Tint), so native renders match the browser, and the native and wasm builds use the same `webgpu.h`. wgpu-native remains a build option (`-DDCGRID_WEBGPU=wgpu`); it builds simulations faster but renders up to 2× slower on Apple M1 (see phase 1 results).
- **Shared definitions stay** (`scenes.json`, `dcgrid_layout.json`, `struct Params` in WGSL). They move into the library.

## C API sketch

```c
typedef struct DCGridSimulation DCGridSimulation;

typedef enum { DCGRID_FACE_NO_SLIP, DCGRID_FACE_FREE_SLIP, DCGRID_FACE_INFLOW, DCGRID_FACE_OUTFLOW } DCGridFaceType;
typedef struct { DCGridFaceType type; float velocity[3]; float density; } DCGridFace;

typedef struct {
  uint32_t size[3];        /* cells at the finest level */
  float cellSize;          /* meters */
  uint32_t maxBlocks;      /* memory budget (DCGrid); 0 = uniform grid */
  DCGridCriterion criterion;
  DCGridFace faces[6];     /* -x, +x, -y, +y, -z, +z */
  uint32_t extensions;     /* DCGRID_EXTENSION_WEATHER (WebGPU only) */
} DCGridDesc;

DCGridResult dcgridCreateWebGPU(WGPUDevice device, const DCGridDesc* desc, DCGridSimulation** out);
DCGridResult dcgridCreateCUDA(int deviceOrdinal, const DCGridDesc* desc, DCGridSimulation** out);
void dcgridDestroy(DCGridSimulation*);

/* Scene input: solid occupancy (0..1) and sources, as dense volumes at any resolution. */
DCGridResult dcgridSetSolids(DCGridSimulation*, const DCGridVolume* solids);
DCGridResult dcgridSetSources(DCGridSimulation*, const DCGridVolume* density, const DCGridVolume* velocity);

void dcgridSetStepParams(DCGridSimulation*, const DCGridStepParams*); /* dt, emission, buoyancy, ... */
void dcgridReset(DCGridSimulation*);
void dcgridStep(DCGridSimulation*);  /* records and submits; adaptation reads back asynchronously */
DCGridStats dcgridGetStats(const DCGridSimulation*);

/* Output: resample a field into a dense 3D texture/array the caller owns, for any renderer. */
DCGridResult dcgridSampleField(DCGridSimulation*, DCGridField field, const DCGridVolume* target);
```

A `DCGridVolume` is a backend handle: a `WGPUTexture` (3D) for WebGPU, a `cudaArray_t` or device pointer for CUDA, or host memory for either. The JS wrapper mirrors this with `GPUTexture`s and `Float32Array`s.

## Phase 1 results

- `lib/` (static library `dcgrid`) and `tools/` (`dcgrid`: window, `--benchmark [--profile]`, `--render`, `--check`) replace `native/`. The library takes a `WGPUDevice` and a function that processes WebGPU callbacks (`GpuContext`); it never creates the device.
- **Parity.** Same protocol (reset, 30 steps, one 1280×720 render) on the three benchmark configurations. C++ host on Dawn against the TypeScript host on Dawn: identical for sphere DCGrid and the uniform grid, mean difference 0.008/255 for clouds (no pixel off by more than 16). On wgpu-native: mean differences 0.000–0.011/255.
- **Speed (Apple M1, ms per step / render).** Sphere DCGrid 41 / 58, sphere uniform 19 / 14, clouds 76 / 107 on Dawn, against 41 / 63, 21 / 20, 76 / 196 on the Vulkan port and 44 / 78, 24 / 19, 78 / 240 on wgpu-native. Building a simulation takes 1–2.4 s on Dawn (pipeline compilation) against under 0.1 s on wgpu-native.
- **Params layout check.** The naga reflection check went away with the Rust crate. In its place, `checkParamsLayout` runs on the device: a generated shader copies every component of the uniform to a buffer and the host compares it with what it packed, so it checks against whichever compiler runs the shaders (also in the browser later).
- **Shader change.** wgpu-native's Metal backend cannot add to a `vec3<i32>` struct field that Metal packs (`packed_int3`); `Sample.x0` in `dcgrid.wgsl` is now a `vec4i`.
- **Still blocking.** `reset()` (and building a simulation) waits on the GPU by polling, which a browser cannot do. Phase 2 has to make it asynchronous.

## Phases

1. **C++ core on webgpu.h, same behavior as today.** Done; see phase 1 results.
2. **WebAssembly and npm.** Build with Emscripten/emdawnwebgpu, write the TypeScript wrapper, switch the demo to it, delete the TypeScript host. Check the step-rate overhead of wasm against the current TypeScript host.
3. **Library API.** Replace scene IDs and boundary presets with solid/source volumes and per-face boundaries; scenes become helpers; split the renderer into the optional module.
4. **CUDA backend.** Wrap `cuda/src` behind the API (core smoke solver: volumes, faces, the vorticity criterion); report unsupported features.
5. **Packaging and CI.** npm package, CMake install/package config, CI for the web build, the native tool, a CUDA compile check in `nvidia/cuda`, and golden-image tests.

## Risks and open questions

- **wasm overhead.** The adaptation does CPU work per step (selecting blocks to move or refine). In wasm it should be no slower than in TypeScript, but this needs measuring in phase 2.
- **webgpu.h differences.** Dawn and emdawnwebgpu share a header; wgpu-native differs in extensions (polling, logging). Keep extension use inside the tools (`tools/src/device.cpp`), not the library.
- **Volume input cost.** Re-uploading solid/source volumes every step is expensive at high resolutions. Allow static volumes, and sparse updates later.
- **CUDA parity.** The CUDA kernels hard-code the sphere and the bottom inlet. Phase 4 needs a volume-based fluidity and per-face boundary conditions in CUDA; this is the main CUDA work.
