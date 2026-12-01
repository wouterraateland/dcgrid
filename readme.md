# DCGrid

> **Please note:** The project won't run out of the box. For managing the window, UI, user input, etc. A proprietary library was used, which I can't include here. Only `main.cpp` and `simulation.*` are affected. I'd be happy to accept a PR that allows this project to run without the library. If you're interested in helping out, feel free to reach out for any questions.

## Running in the browser

**Live demo: [dcgrid.vercel.app](https://dcgrid.vercel.app)** (needs a browser with WebGPU).

The `web/` folder contains a WebGPU port of the simulation (uniform grid and DCGrid) and the ray-marched renderer, which runs without the proprietary library. It needs a browser with WebGPU (recent Chrome, Edge or Safari) and Node.js.

```sh
cd web
npm install
npm run dev
```

Then open http://localhost:5173. `npm run build` writes a static site to `web/dist`.

The panel has five scenes: sphere obstacle, open plume, wind over hills, and two weather scenes ported from the original weather code (wildfire on a hill, and clouds forming over mountains). The weather scenes simulate temperature, vapor, clouds, ash and rain over a terrain surface and run on DCGrid only. There are three DCGrid adaptivity criteria: vorticity, smoke density, and the static distance-based criterion that is active in the CUDA code. Smoke shadows come from a low-resolution light volume that is recomputed once per simulation step, and the page only renders when the simulation, camera or settings change.

Grid sizes are smaller than in the CUDA version (default DCGrid: 256 × 512 × 256 finest resolution with a 40,000-block budget) and can be changed in the panel. Drag to orbit the camera; the keyboard controls below also work, with keys 1–5 selecting the normal, density, velocity, fluidity and resolution views.

## Running natively with Vulkan (macOS)

The `native/` folder contains a Vulkan port of the WebGPU version. It runs the same WGSL shaders (`web/src/shaders`), compiled to SPIR-V at runtime with [naga](https://github.com/gfx-rs/wgpu/tree/trunk/naga). On macOS, Vulkan runs on Metal through MoltenVK. The window uses GLFW and the panel uses Dear ImGui (both downloaded by CMake). Scenes, settings and controls are the same as in the browser.

Install the dependencies with Homebrew, then build and run:

```sh
brew install cmake rust molten-vk vulkan-loader vulkan-headers
cmake -S native -B native/build
cmake --build native/build -j
./native/build/dcgrid
```

To check for Vulkan API errors, install `vulkan-validationlayers` and run with `VK_LAYER_PATH=/opt/homebrew/opt/vulkan-validationlayers/share/vulkan/explicit_layer.d VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`. The port should also build on Linux and Windows with a Vulkan SDK and Rust installed, but it has only been tested on macOS.

## Prerequisites

- Visual Studio 2019
- CUDA v11.1 or later
- VCPKG
- C++ boost

## Installation

1. Clone the repository
2. Open the repository in Visual Studio
3. Run the project in Visual Studio (Preferably in "Release" or "Release with debug symbols" mode)

## Controls

| Key          | Description                                    |
| ------------ | ---------------------------------------------- |
| <kbd>N       | Switch between uniform and adaptive simulation |
| <kbd>H       | Reset simulation                               |
| <kbd>Space   | Toggle Pause / Running                         |
| <kbd>T       | Toggle terrain debugging                       |
| <kbd>1       | Set render mode: normal                        |
| <kbd>2       | Set render mode: pressure                      |
| <kbd>3       | Set render mode: temperature                   |
| <kbd>4       | Set render mode: resolution                    |
| <kbd>5       | Set render mode: vapor                         |
| <kbd>6       | Set render mode: velocity                      |
| <kbd>W S A D | Move camera                                    |
| Mousewheel   | Move camera back and forth                     |

Explore the UI for further interactions.

## Related paper

- [DCGrid: An Adaptive Grid Structure for
  Memory-Constrained Fluid Simulation on the GPU](https://graphics.tudelft.nl/~klaus/papers/DCGrid.pdf)
