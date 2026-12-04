# DCGrid

![Clouds forming over mountains, rendered by the library (left), and the same moment in the resolution view (right): checkerboards show the adaptive grid's cell size, fine around the terrain and the clouds and coarse elsewhere](docs/images/clouds-over-mountains.png)

*The "Clouds over mountains" preset after 300 steps: the render (left) and the resolution view (right), where each checkerboard square is one grid cell. The grid refines where the flow needs it. [Try it in the browser](https://dcgrid.vercel.app).*

DCGrid is an adaptive grid structure for memory-constrained fluid simulation on the GPU. This repository turns it into one library for the browser and native code:

- `lib/`: **libdcgrid**, a C API ([include/dcgrid/dcgrid.h](lib/include/dcgrid/dcgrid.h)) with a WebGPU backend in C++ on `webgpu.h`, and an optional render module. It takes a device from the caller and never blocks. The WGSL shaders, the preset scenes and the buffer layout live here too.
- `js/`: the **[`dcgrid` npm package](https://www.npmjs.com/package/dcgrid)**, the library compiled to WebAssembly with a TypeScript wrapper that takes a `GPUDevice`.
- `web/`: the browser demo, on the npm package.
- `tools/`: `dcgrid`, a native developer tool on the library (window, benchmark, profiler, offline rendering, self-test, golden images).
- `cuda/`: the original CUDA implementation from the paper, now a second backend behind the same C API (the core smoke solver), with its own viewer and headless mode.

[docs/library-design.md](docs/library-design.md) records the design decisions and what each phase measured.

## Using the library

The render module also composites into an engine's scene (its camera matrix and depth buffer, HDR output): see [examples/three](examples/three) for three.js.

A simulation is a domain of cells, six boundary faces, up to 8 solids (signed distances in meters) and up to 4 density, velocity or scalar sources, and up to 4 extra scalar fields (several colored smokes, a dye, a temperature). Each volume fills a box placed in the domain (by default the whole domain), at any resolution with voxels on the box's corners. The adaptive grid refines where vorticity or density is highest, towards focus points, or where a score volume says, with the criteria weighted together if you like. WGSL hooks added at creation (`DCGridDesc.userCode`) can add a force field and a refinement score. Between steps you can change the time step, faces, the advection scheme (semi-Lagrangian or MacCormack), buoyancy (of the density, and of a temperature or other scalar field), density dissipation, vorticity confinement and the pressure solver's iteration counts.

In JavaScript:

```sh
npm install dcgrid
```


```ts
import { DCGrid } from "dcgrid";

const dcgrid = await DCGrid.load();
const sim = dcgrid.create(device, {
  size: [128, 256, 128],
  cellSize: 40,
  faces: { "-y": { type: "inflow", velocity: [0, 100, 0], density: 0.002 } },
});
sim.setSolids({ size: [65, 129, 65], data: signedDistanceInMeters });
await sim.whenReady();

const renderer = sim.createRenderer(); // optional
function frame() {
  sim.poll();
  if (sim.stepsInFlight < 2) sim.step();
  if (renderer.ready && !renderer.busy) renderer.render(camera, {}, rgba8Texture);
  requestAnimationFrame(frame);
}
```

`sim.sampleField("density" | "velocity" | "fluidity" | "cell_size", texture3d)` resamples a field into a 3D texture for your own renderer, `await sim.readField("density", [64, 64, 64])` reads one back as a `Float32Array` (with the weather extension also `"temperature"`, `"vapor"`, `"cloud"`, `"ice"`, `"ash"` and `"rain"`), and `dcgrid.describeScene(i, resolution)` with `sim.applyScene(i)` loads one of the five preset scenes.

In C or C++, link `dcgrid::dcgrid` (from `find_package(dcgrid)` after `cmake --install`, or `add_subdirectory(lib)` with a `webgpu` target) and a WebGPU implementation such as Dawn:

```c
DCGridDesc desc;
dcgridDescDefaults(&desc);
desc.faces[DCGRID_FACE_NEGATIVE_Y] = (DCGridFace){DCGRID_FACE_INFLOW, {0, 100, 0}, 0.002f};
DCGridSimulation* sim;
dcgridCreateWebGPU(instance, device, &desc, &sim);  /* or dcgridCreateCUDA(0, &desc, &sim) */
while (!dcgridIsReady(sim)) dcgridPoll(sim);         /* a browser polls once per frame instead */
dcgridStep(sim);
```

Extensions chain to the descriptions as in WebGPU: the weather extension is a `DCGridWeatherDesc` in `desc.nextInChain` (`dcgridWeatherDescDefaults` fills one). `dcgridReadField(sim, field, size, callback, userdata)` reads a field back to host memory; `dcgridPoll` calls the callback when it arrives. `dcgridRenderMulti` draws several simulations into one image, ordered and shadowing each other; `dcgridSetFields` sets initial conditions, and `dcgridSaveState` and `dcgridLoadState` checkpoint a run and resume or branch from it. Every function returns a `DCGridResult`; `dcgridGetLastError()` explains failures. `dcgridQueryLimitsWebGPU(device, &desc, &limits)` reports the levels a size gets (and a padded size that gets more) and the largest `maxBlocks` or cell count the device allows. WebGPU's default limits suffice (the adaptive grid binds 8 storage buffers per stage); large grids need the adapter's storage buffer sizes, and creation reports which limit is missing.

## Running in the browser

**Live demo: [dcgrid.vercel.app](https://dcgrid.vercel.app)** (needs a browser with WebGPU).

The demo in `web/` runs the npm package from `js/` (the source, not the published version, so it always matches `lib/`). Building it compiles the library to WebAssembly, which needs CMake and [Emscripten](https://emscripten.org) 4.0.10 or later; without `emcc` on the PATH, the build installs the Emscripten SDK into `.emsdk/` first.

```sh
cd web
npm install
npm run build   # builds js/ (WebAssembly and TypeScript), then the site in web/dist
npm run dev     # after one build; `npm run build --prefix ../js` rebuilds the package
```

Then open http://localhost:5173.

The hosted demo is built by GitHub Actions ([deploy.yml](.github/workflows/deploy.yml)) and uploaded to Vercel ready-built: production from `main`, previews from pull requests. Vercel's own Git builds are off (`web/vercel.json`).

The scene menu (top left, with a thumbnail of each scene) has three presets: smoke around a sphere obstacle, and two weather scenes ported from the original weather code (wildfire on a hill, and clouds forming over mountains). Six showcase scenes ([web/src/showcase.ts](web/src/showcase.ts)) use the rest of the library: a campfire whose temperature field glows and lifts the smoke under a flickering point light, smoke rising through a trefoil knot (a signed distance volume built in the page), a spinning propeller (a moving solid) blowing smoke downstream, two placed simulations drawn into one image, a smoke ring set as initial conditions on the adaptive grid (with a view of the cells it refines), and three runs branching from one checkpoint with different crosswinds. The library's other presets (open plume, wind over hills) remain available through its API. Showcase scenes add settings of their own to the panel (heat, stream speed, spin, winds, …), show their first simulation's stats, and take the camera, pause, step, reset and the rendering settings and views (the debug views slice every simulation of a scene); the grid, step and color settings apply to the presets. The scene box shows each scene's build progress. After changing a scene, `node scripts/thumbnails.ts [slug]` in `web/` renders its thumbnail (on Dawn for Node). The weather scenes simulate temperature, vapor, clouds, ash and rain over a terrain surface and run on DCGrid only. There are three DCGrid adaptivity criteria: vorticity, smoke density, and a static distance-based criterion. Smoke shadows come from a low-resolution light volume that is recomputed once per simulation step, and the page only renders when the simulation, camera or settings change.

Grid sizes are smaller than in the CUDA version (default DCGrid: 256 × 512 × 256 finest resolution with a 40,000-block budget) and can be changed in the panel ([Tweakpane](https://tweakpane.github.io/docs/)). Drag to orbit the camera, right-drag or shift-drag (two fingers on touch) to pan, and scroll or pinch to zoom. The keyboard controls below also work, with <kbd>R</kbd> as well as <kbd>H</kbd> resetting the simulation and keys 1–5 selecting the normal, density, velocity, fluidity and resolution views; the page's "Keyboard and mouse" section lists them. The URL keeps the scene, camera and changed settings, so a view can be shared by copying it.

To use the simulation in your own page, see the [npm package](js/README.md) and [examples/basic](examples/basic), a preset scene in a canvas in about 30 lines. [examples/batch](examples/batch) runs many randomized simulations in Node and writes their fields as NumPy or OpenVDB files, for training data or offline rendering.

## Running natively

`tools/` builds `dcgrid`, a native app on the library's C API. It runs the same WGSL shaders as the browser on [Dawn](https://dawn.googlesource.com/dawn), Chrome's WebGPU implementation (Metal on macOS, Vulkan on Linux, D3D12 on Windows). CMake downloads prebuilt Dawn, GLFW, Dear ImGui and stb; you only need CMake 3.21 or later and a C++20 compiler.

```sh
cmake -S tools -B tools/build
cmake --build tools/build -j
./tools/build/dcgrid
```

The window has the same scenes, settings and controls as the browser. Other modes run without a window:

```sh
./tools/build/dcgrid --render --scene "Clouds" --steps 300 --every 10 --out frames   # PNG frames
./tools/build/dcgrid --render --scene Wildfire --fields density,temperature,velocity  # and fields as NumPy arrays
./tools/build/dcgrid --render --scene Wildfire --fields density,temperature,velocity --format vdb  # or OpenVDB files
./tools/build/dcgrid --benchmark            # step and render times per configuration
./tools/build/dcgrid --benchmark --profile  # GPU time per kernel (timestamp queries) and CPU timers
./tools/build/dcgrid --realtime --res 128 --blocks 8000 --size 640x360 --step 1 --from-light 1  # frame times
./tools/build/dcgrid --check                # check the device and the params layout
./tools/build/dcgrid --selftest             # check the C API numerically on both grids
./tools/build/dcgrid --golden tests/golden  # compare preset renders with the reference images
```

On Windows, Dawn's prebuilt libraries need a recent Visual Studio 2022 (CI uses the `windows-2025` image); older toolsets fail to link with unresolved `__std_*` symbols. `-DDCGRID_WEBGPU=wgpu` builds on [wgpu-native](https://github.com/gfx-rs/wgpu-native) instead. It builds simulations faster, but its shader compiler makes renders up to 2× slower than Dawn on Apple M1. Only macOS has been tested.

### Tests

GitHub's runners have no GPU, so CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) only builds: the native tool on Linux, macOS and Windows (and on wgpu-native), the WebAssembly package and the demo, and the CUDA backend in NVIDIA's CUDA image. On a machine with a GPU, run:

- `dcgrid --selftest`: sources, solids, inflow maps, field output, resets and argument errors on both grids, checked numerically.
- `dcgrid --golden tests/golden`: every preset scene (and the uniform grid on the smoke scenes) after 30 steps at 640×360, against the PNGs in `tests/golden`. `--update` rewrites them after an intended change.
- `npm test` in `js/`: the same API checks through the WebAssembly build, on Dawn for Node; `npm run test:browsers` runs them in Chrome, Safari, Firefox and Edge.

### Releasing the npm package

Releases publish from GitHub Actions with npm's trusted publishing ([release.yml](.github/workflows/release.yml)): no npm token is stored, and each version carries provenance (the commit and workflow that built it). Set the version in `js/package.json`, commit and push, then push a matching tag:

```sh
git tag js-v0.2.2 && git push origin js-v0.2.2
```

The workflow checks that the tag matches the package version, builds the WebAssembly and publishes. It runs in the `npm` environment, where you can require an approval in the repository settings.

### Shared definitions

Both backends and every host read the same sources in `lib/`, so most changes are made in one place:

- **Preset scenes** live in `lib/scenes.json`: shape (in units of `extent` meters, 10 km unless a scene sets it), solid (sphere or hills, turned into a distance volume), faces with optional inflow maps (disk, smoke band; the weather scenes use wind faces), weather settings, camera and colors.
- **The `Params` uniform** is defined only by `struct Params` in `lib/shaders/common.wgsl`. The library computes its layout from the source and packs it by field name. `dcgrid --check` checks the layout on the device: a generated shader reads every field back.
- **DCGrid's storage buffers** are laid out in `lib/shaders/dcgrid_layout.json`. The library sizes the buffers from it and passes each region's offset to the shaders in the `Params` uniform (upper-case fields), with the block budget and the other grid sizes. No size is written into the shader text, so the GPU driver's shader cache serves every size and block budget once the shaders have compiled.
- **Compute pipelines** are created for every `@compute` entry point in a module, so a new kernel needs no registration.

## Running the CUDA version

The original implementation in `cuda/` is the CUDA backend of the C API (`dcgridCreateCUDA`, [include/dcgrid/cuda.h](lib/include/dcgrid/cuda.h)): the smoke solver with solid and source volumes, per-face boundaries and all three criteria. The weather extension and the render module are WebGPU only. It needs an NVIDIA GPU, the CUDA Toolkit (11.1 or later) and CMake 3.24 or later, and builds on Linux and Windows. CMake downloads GLFW, Dear ImGui and stb.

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
