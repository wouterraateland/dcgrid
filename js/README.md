# dcgrid

Adaptive-grid smoke simulation on WebGPU: [DCGrid](https://graphics.tudelft.nl/~klaus/papers/DCGrid.pdf) compiled to WebAssembly, on a `GPUDevice` you own.

```ts
import { DCGrid } from "dcgrid";

const adapter = await navigator.gpu.requestAdapter();
const device = await adapter!.requestDevice({
  requiredLimits: {
    maxStorageBuffersPerShaderStage: adapter!.limits.maxStorageBuffersPerShaderStage,
    maxStorageBufferBindingSize: adapter!.limits.maxStorageBufferBindingSize,
    maxBufferSize: adapter!.limits.maxBufferSize,
  },
});

const dcgrid = await DCGrid.load();
const sim = dcgrid.create(device, {
  size: [128, 256, 128], // cells
  cellSize: 40, // meters
  maxBlocks: 20000, // memory budget of the adaptive grid (blocks of 4³ cells)
  faces: { "-y": { type: "inflow", velocity: [0, 100, 0], density: 0.002 } },
});
await sim.whenReady();

for (;;) {
  sim.poll();
  if (sim.stepsInFlight < 2) sim.step();
  await new Promise(requestAnimationFrame);
}
```

## Scenes

- **Faces**: each of `-x`, `+x`, `-y`, `+y`, `-z`, `+z` is `no_slip` (default), `free_slip`, `inflow` or `outflow`. Inflow faces take a uniform velocity and density, or a value per cell with `sim.setInflowMap(face, Float32Array)`.
- **Solids**: `sim.setSolids({ size, data })`, a signed distance in meters (negative inside).
- **Sources**: `sim.setSources(density, velocity)`, rates per second added every step.

Volumes span the domain at any resolution, x fastest, with voxels on the domain's corners. `dcgrid.describeScene(i, resolution)` and `sim.applyScene(i)` load the five preset scenes of the demo (sphere obstacle, open plume, wind over hills, wildfire, clouds over mountains; the last two use the weather extension).

## Output

- `await sim.sampleField("density" | "velocity" | "fluidity" | "cell_size", texture)` resamples a field into a 3D `GPUTexture` (`r32float`, `rgba16float` or `rgba32float` with `STORAGE_BINDING`) for your own renderer.
- `sim.createRenderer()` is the optional raymarcher of the demo: `renderer.render(camera, settings, texture)` into an `rgba8unorm` texture with `STORAGE_BINDING`.

## Behavior

Nothing blocks. `create` and `reset` return at once; `whenReady()` resolves once the pipelines are compiled and the grid is initialized. `step()` submits to the device queue without waiting. The adaptive grid reads refinement scores back asynchronously and applies them in a later step; `stepsInFlight` counts a step until its readback has arrived. Errors are `DCGridError`s with a `code` (`invalid_argument`, `unsupported`, `not_ready`, `device`).

`dcgrid.wasm` is loaded from next to `dcgrid.mjs` (bundlers that handle `new URL(..., import.meta.url)` pick it up; Vite needs `optimizeDeps.exclude: ["dcgrid"]`). `DCGrid.load({ wasm })` takes another URL or the bytes.

## Building

`npm run build` compiles the library with Emscripten (installing the SDK into `../.emsdk` when `emcc` is not on the PATH) and the TypeScript wrapper into `dist/`. `npm test` runs the API checks on Dawn for Node (needs a GPU).

Licence: GPL-3.0.
