# DCGrid

DCGrid is an adaptive grid structure for memory-constrained fluid simulation on the GPU. This repository has three implementations:

- `cuda/`: the original CUDA implementation from the paper, with an interactive viewer and a headless mode that renders frames to PNG files.
- `web/`: a WebGPU port that runs in the browser. Its WGSL shaders and data files (`web/src/shaders`, `web/src/scenes.json`) are shared with the library below.
- `lib/` and `tools/`: the WebGPU port as a C++ library on the WebGPU C API (`webgpu.h`), and a native tool built on it (window, benchmark, profiler, offline rendering). See [docs/library-design.md](docs/library-design.md) for where this is going: one library for the browser and native code.

## Running in the browser

**Live demo: [dcgrid.vercel.app](https://dcgrid.vercel.app)** (needs a browser with WebGPU).

The `web/` folder contains a WebGPU port of the simulation (uniform grid and DCGrid) and the ray-marched renderer. It needs a browser with WebGPU (recent Chrome, Edge or Safari) and Node.js.

```sh
cd web
npm install
npm run dev
```

Then open http://localhost:5173. `npm run build` writes a static site to `web/dist`.

The panel has five scenes: sphere obstacle, open plume, wind over hills, and two weather scenes ported from the original weather code (wildfire on a hill, and clouds forming over mountains). The weather scenes simulate temperature, vapor, clouds, ash and rain over a terrain surface and run on DCGrid only. There are three DCGrid adaptivity criteria: vorticity, smoke density, and the static distance-based criterion that is active in the CUDA code. Smoke shadows come from a low-resolution light volume that is recomputed once per simulation step, and the page only renders when the simulation, camera or settings change.

Grid sizes are smaller than in the CUDA version (default DCGrid: 256 × 512 × 256 finest resolution with a 40,000-block budget) and can be changed in the panel. Drag to orbit the camera; the keyboard controls below also work, with keys 1–5 selecting the normal, density, velocity, fluidity and resolution views.

## Running natively

`tools/` builds `dcgrid`, a native app on the library in `lib/`. It runs the same WGSL shaders as the browser on [Dawn](https://dawn.googlesource.com/dawn), Chrome's WebGPU implementation (Metal on macOS, Vulkan on Linux, D3D12 on Windows). CMake downloads prebuilt Dawn, GLFW, Dear ImGui and stb; you only need CMake 3.21 or later and a C++20 compiler.

```sh
cmake -S tools -B tools/build
cmake --build tools/build -j
./tools/build/dcgrid
```

The window has the same scenes, settings and controls as the browser. Other modes run without a window:

```sh
./tools/build/dcgrid --render --scene "Clouds" --steps 300 --every 10 --out frames   # PNG frames
./tools/build/dcgrid --benchmark            # step and render times per configuration
./tools/build/dcgrid --benchmark --profile  # GPU time per kernel (timestamp queries) and CPU timers
./tools/build/dcgrid --check                # check the device and the params layout
```

`-DDCGRID_WEBGPU=wgpu` builds on [wgpu-native](https://github.com/gfx-rs/wgpu-native) instead. It builds simulations faster, but its shader compiler makes renders up to 2× slower than Dawn on Apple M1. Only macOS has been tested.

### Shared definitions

The browser and the library read the same sources, so most changes are made in one place:

- **Scenes** live in `web/src/scenes.json`. A scene's `geometry` and `boundary` name `GEOMETRY_*` and `BOUNDARY_*` constants in `common.wgsl`; a new kind of obstacle or boundary needs a constant there and the shader code that uses it.
- **The `Params` uniform** is defined only by `struct Params` in `common.wgsl`. Both hosts compute its layout from the source and pack it by field name, so a new field needs a line in the struct and a value in `packParams` in `params.ts` and `params.cpp`. The native tool checks the layout on the device at startup: a generated shader reads every field back.
- **DCGrid's storage buffers** are laid out in `web/src/shaders/dcgrid_layout.json`. The hosts size the buffers from it and inject each region's offset into the shaders as a constant.
- **Compute pipelines** are created for every `@compute` entry point in a module, so a new kernel needs no registration.

## Running the CUDA version

The original implementation in `cuda/` needs an NVIDIA GPU, the CUDA Toolkit (11.1 or later) and CMake 3.24 or later. It builds on Linux and Windows. CMake downloads GLFW, Dear ImGui and stb.

```sh
cmake -S cuda -B cuda/build -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build cuda/build -j --config Release
```

Leave out `-DCMAKE_CUDA_ARCHITECTURES=native` to build for every major GPU architecture. On Linux, GLFW needs the X11 or Wayland development packages (for example `libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev libgl-dev`); configure with `-DDCGRID_CUDA_VIEWER=OFF` to build only the headless mode.

Run `cuda/build/dcgrid_cuda` for the interactive viewer, or render frames without a window:

```sh
cuda/build/dcgrid_cuda --headless --scene sphere --res 256 --blocks 100000 --steps 300 --every 10 --out frames
```

`--help` lists every option (grid type, resolution, block budget, image size, render channel, camera).

### Controls

| Key          | Description                                    |
| ------------ | ---------------------------------------------- |
| <kbd>N       | Switch between uniform and adaptive simulation |
| <kbd>H       | Reset simulation                               |
| <kbd>Space   | Toggle Pause / Running                         |
| <kbd>T       | Toggle rendering solids                        |
| <kbd>1       | Set render mode: normal                        |
| <kbd>2       | Set render mode: density                       |
| <kbd>3       | Set render mode: velocity                      |
| <kbd>4       | Set render mode: fluidity                      |
| <kbd>5       | Set render mode: resolution                    |
| Mouse drag   | Tilt and pan the camera                        |
| Mousewheel   | Zoom                                           |

The render kernels only tilt the camera about the x axis, as in the original code, so the camera cannot turn sideways.

## Related paper

- [DCGrid: An Adaptive Grid Structure for
  Memory-Constrained Fluid Simulation on the GPU](https://graphics.tudelft.nl/~klaus/papers/DCGrid.pdf)
