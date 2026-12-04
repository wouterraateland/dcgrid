# dcgrid

Adaptive-grid smoke simulation on WebGPU: [DCGrid](https://graphics.tudelft.nl/~klaus/papers/DCGrid.pdf) compiled to WebAssembly, on a `GPUDevice` you own.

![Clouds forming over mountains, rendered by the package (left), and the same moment in the resolution view (right): checkerboards show the adaptive grid's cell size, fine around the terrain and the clouds and coarse elsewhere](https://raw.githubusercontent.com/wouterraateland/dcgrid/main/docs/images/clouds-over-mountains.png)

*The "Clouds over mountains" preset after 300 steps: the render (left) and the resolution view (right), where each checkerboard square is one grid cell. The grid refines where the flow needs it. [Try it in the browser](https://dcgrid.vercel.app).*

```ts
import { DCGrid, orbitCamera, sceneOrbit } from "dcgrid";

const device = await DCGrid.requestDevice(); // the limits large grids need (DCGrid.requiredLimits)
const dcgrid = await DCGrid.load();

const context = canvas.getContext("webgpu")!;
context.configure({ device, format: navigator.gpu.getPreferredCanvasFormat() });

const scene = dcgrid.describeScene("Open plume", 64);
const sim = dcgrid.create(device, scene.desc);
sim.applyScene("Open plume");
const renderer = sim.createRenderer();
await renderer.whenReady();

for (;;) {
  sim.poll();
  if (sim.stepsInFlight < 2) sim.step();
  if (renderer.inFlight < 2) renderer.render(orbitCamera(sceneOrbit(scene.view)), scene.render, context);
  await new Promise(requestAnimationFrame);
}
```

[examples/basic](../examples/basic) is this as a Vite app. Your own scene instead of a preset:

```ts
const sim = dcgrid.create(device, {
  size: [128, 256, 128], // cells
  cellSize: 40, // meters
  maxBlocks: 20000, // memory budget of the adaptive grid (blocks of 4³ cells)
  faces: { "-y": { type: "inflow", velocity: [0, 100, 0], density: 0.002 } },
});
await sim.whenReady();
```

## Scenes

- **Faces**: each of `-x`, `+x`, `-y`, `+y`, `-z`, `+z` is `no_slip` (default), `free_slip`, `inflow` or `outflow`. Inflow faces take a uniform velocity and density, or values per cell with `sim.setInflowMap(face, Float32Array)`: 4 floats (velocity xyz in m/s, density) for each finest cell of the face.
- **Solids**: up to 8 slots, `sim.setSolid(index, { size, data }, solid)`, each a signed distance in meters (negative inside); they combine as their union. A solid's placement can carry a rigid motion (`velocity` in m/s, `angularVelocity` in rad/s about its center) that pushes the fluid; you move the solid with `placeSolid` as it goes. `sim.setSolids(volume)` sets slot 0 over the whole domain and clears the others. `dcgrid.meshToSdf({ positions, indices }, { resolution })` turns a closed triangle mesh (meters) into `{ volume, placement }` for `setSolid`, on the CPU: 100k triangles at 128³ in about 0.3 s. With `thickness` (meters), the mesh need not be closed: the solid is a shell that thick around the surface, for sails, leaves or single walls.
- **Sources**: up to 4 slots, `sim.setSource(index, volume, placement, field?)`, density per second (scalar volume) or velocity in m/s² (vector volume) added every step. A scalar source adds to `field`: `"density"` (the default) or an extra scalar field (`"scalar0"` and on). `sim.setSources(density, velocity)` sets slots 0 and 1 over the whole domain.
- **Refinement** (adaptive grid): `criterion` picks what the grid refines towards; `criterionWeights` (such as `{ static: 1, density: 0.01 }`) combines several, and `focusPoints` gives the static criterion up to 8 points (fractions of the domain, as `focus`). A source with field `"score"` adds its values per cell to the scores and nothing to the fluid, so you can keep a region refined; `placeSource` moves it. To keep the area around a moving camera refined while the density criterion handles the rest, update a focus point (or move a score source) each frame.
- **Buoyancy**: `densityBuoyancy` and each extra field's `buoyancy` are upward accelerations in m/s² per unit (along the domain's +y; negative sinks), as in the Fedkiw smoke model's -α ρ + β (T - T_ambient). A temperature is an extra field with positive buoyancy, holding the difference from the ambient air in kelvin, fed by a heat source (`setSource(..., "scalar0")`). Both can change between steps.
- **Extra scalar fields**: `scalarCount` in the description (up to 4) adds fields advected with the flow besides the density: several colored smokes, a dye, a temperature. Each has a `dissipation` (`scalars` in the description and step parameters), an inflow value per face (`Face.scalars`), and a render color with an opacity per unit (`RenderSettings.scalarColors`; opacity 0 leaves it unseen).

Volumes have any resolution, x fastest, with voxels on the corners of their box. A placement `{ center, size, rotation }` puts the box in the domain (meters, rotated about its center by a quaternion); without one it spans the domain. `sim.placeSolid(index, solid)` and `sim.placeSource(index, placement)` move a volume without uploading it again, and `sim.updateSolid(index, offset, region)` and `sim.updateSource(...)` overwrite part of one.

Instead of a `Volume`, `setSolid` and `setSource` take a 3D `GPUTexture` of yours (`r16float` for distances or density, `rgba16float` for velocity; the 32-bit formats with the `float32-filterable` feature). It is referenced, not copied, so your own compute passes can write it; after writing a solid, call `placeSolid` so the cells' fluidity follows.

In weather scenes (`weather` in the description) the terrain joins the solids, and faces and sources apply as in other scenes: a density source adds smoke. `wind` faces let the weather's horizontal wind blow through; the preset weather scenes use them on the four sides. `sim.setTerrain({ size: [nx, nz], height, fuel?, humidity?, heat? })` replaces the procedural terrain with heights in meters (and optional factors on the ground maps); `null` brings it back.

`dcgrid.describeScene(scene, resolution, base?)` and `sim.applyScene(scene)` load the five preset scenes of the demo by index or by name. `resolution` is cells per `view.extent` meters (10 km for most scenes, 5 km for the wildfire); every field of `base` overrides the scene's, and objects such as `faces` and `weather` merge field by field, so `{ weather: { ignite: false } }` keeps the rest of the scene's weather. The scenes are, in order (`dcgrid.scenes`): sphere obstacle, open plume, wind over hills, wildfire and clouds over mountains; the last two use the weather extension. A preset scene's inflow maps follow later changes to their faces' velocity and density in `sim.setStepParams`; maps you set with `setInflowMap` are kept as given.

## Physics

These settings go in the description and can change between steps with `sim.setStepParams`:

- `densityDissipation`: the fraction of the density that fades per second (rate k: it decays as exp(-k t)).
- `vorticityConfinement`: a strength in m/s (0: off) that adds back the swirls numerical diffusion smooths out, especially in coarse adaptive regions.
- `advection`: `"semi_lagrangian"` (default; stable, but smooths the fields out) or `"maccormack"`: a step forward and one back estimate the error, which is subtracted and clamped. It keeps the density, extra scalar fields and velocity sharper at about twice the advection cost.
- `pressureSmoothing` and `pressureCoarseSmoothing`: Jacobi iteration pairs of the pressure solver on each multigrid level and on the coarsest one. 0 is the grid's default (adaptive: 5 and 5; uniform: 1 and 2). More iterations leave less divergence (less volume loss) at more cost.

## WGSL hooks

`userCode` in the description is WGSL compiled into the simulation's shaders, on both grids:

```ts
const sim = dcgrid.create(device, {
  size: [128, 128, 128],
  cellSize: 50,
  criterion: "user",
  userParams: [5],
  userCode: `
    // An acceleration in m/s² at a cell center p (meters), velocity v and density
    fn userForce(p: vec3f, v: vec3f, density: f32) -> vec3f {
      let r = p - vec3f(3200.0);
      return userParam(0u) * vec3f(-r.z, 0.0, r.x) / max(length(r.xz), 1.0);
    }
    // Refinement score per cell for the "user" criterion (adaptive grid)
    fn userScore(p: vec3f, v: vec3f, density: f32) -> f32 { return length(v); }
  `,
});
```

Hooks left out do nothing. They read the 16 `userParams` (changeable between steps) with `userParam(i)`, and may use the `params` uniform (`dt`, `dx`, `gx`, `gy`, `gz`). A compile error rejects `whenReady()` with a `device` error that carries the shader log.

## Output

- `await sim.sampleField("density" | "velocity" | "fluidity" | "cell_size" | "scalar0" | ..., texture)` resamples a field into a 3D `GPUTexture` (`r32float`, `rgba16float` or `rgba32float` with `STORAGE_BINDING`) for your own renderer. `await sim.readField(field, size?)` reads one back to the CPU as a `Float32Array` (x fastest; 4 floats per texel for the velocity), by default at the grid's resolution.
- `await sim.exportVdb(["density", "velocity", ...], size?)` returns the fields as an OpenVDB file (`Uint8Array`), a grid per field named after it, in meters in the domain's frame (y up), with voxel centers where `readField` samples. The velocity is a vec3s grid; densities, extra scalar fields, cloud, ice, ash and rain are fog volumes whose voxels of at most 1e-6 are left out. Blender's volume clipping culls space by a vector grid's x component, so set it to 0 to see all of the velocity. [examples/batch](../examples/batch) writes these from Node.
- Initial conditions and checkpoints: `await sim.setFields({ density, velocity })` overwrites the fields from volumes over the domain (the adaptive grid first refines where they are nonzero), for example a smoke ball at rest. `await sim.saveState()` returns the state as a `Uint8Array` (fields, the adaptive grid's topology and pending adaptation, the step count) and `await sim.loadState(bytes)` restores it into a simulation with the same description; with the same scene and settings it continues exactly as the saved run did. The scene (solids, sources, inflow maps, terrain) and the settings are not part of the state. With the weather extension, the fields also include `"temperature"` (potential temperature in kelvin), `"vapor"`, `"cloud"`, `"ice"`, `"ash"` and `"rain"`.
- `sim.createRenderer()` is the optional raymarcher of the demo. `renderer.render(camera, settings, context, { scale })` draws into a canvas over `settings.backgroundColor`, raymarching at `scale` times the canvas size. `renderer.render(camera, settings, texture)` writes into an `rgba8unorm` texture with `STORAGE_BINDING` instead, with alpha for your own compositing. Renders are asynchronous: skip a frame while `renderer.inFlight` is 2 or more. With one in flight (`renderer.busy`) a render that finishes just after a display refresh skips the next frame, halving the frame rate near 60 fps; Firefox reports finished GPU work late and would be held to about 20 renders per second (see [docs/use-cases.md](../docs/use-cases.md#t5-findings-2026-12-04)).
- Shading: `smokeRamp` colors the smoke by density (up to 4 stops `[r, g, b, density]`), `smokePhase` scatters sunlight with the phase function weather scenes use (`phaseAnisotropy`, `phaseBlend`, `phaseStrength`, `phaseBase`: two Henyey-Greenstein lobes), `floor` and `floorPattern` (`"plain"` or `"checkerboard"`) control the floor, and `fireColor`, `ashColor`, `rainColor` and `cloudColor` the weather.
- Lights and glow: `lights` adds up to 4 lights besides the sun: `{ type: "directional" | "point" | "spot", color, intensity, position, direction, range, spotAngles, shadows }` in world meters. Shadowed directional lights share the sun's transmittance volume (two of them); point and spot lights march their shadows through the smoke. `emissionField` (`"density"` or an extra scalar field such as a temperature) makes the smoke glow in the color `emissionRamp` gives for its value (stops `[r, g, b, value]`; colors above 1 for HDR targets), with `emissionOpacity` per unit. The glow adds its light to the smoke's; with the density as the field, an opacity of at most 1 only adds light, while a hot field with little smoke needs more to show.
- Shadows: the smoke is shaded from a sun transmittance volume recomputed after every step, `settings.lightResolution` voxels along the domain's longest axis (default 128). Raise it for sharper shadows on large domains, lower it on small devices.
- Frame rate: the raymarch dominates a frame. `raymarchStep` (cells per step; default half a cell) of 1 to 1.5 cuts it with little visible change, and `sampleLightVolume` raymarches the light volume's filtered density instead of the grid, several times cheaper on the adaptive grid (smoke only: extra field colors and glow need the grid). On an M1, a 128 adaptive grid (8000 blocks) rendered at 640×360 with `raymarchStep: 1` and `sampleLightVolume: true` steps and renders in 14.6 ms per frame; a uniform 64 grid in 6.4 ms (11.5 ms at 1280×720). See [docs/use-cases.md](../docs/use-cases.md#t2-findings-2026-12-04).
- Cameras: `orbitCamera({ target, distance, yaw, pitch }, { fov })` builds the `Camera` the renderer takes, and `sceneOrbit(scene.view)` frames a preset scene. A camera can also be a matrix, `{ inverseViewProjection, sunDirection }`: the inverse of projection × view (16 numbers, column-major, WebGPU depth 0 to 1), so orthographic, off-axis (stereo, XR) and jittered (TAA) projections work. With three.js: `camera.matrixWorld.clone().multiply(camera.projectionMatrixInverse).elements` (a WebGPU-depth projection, as `WebGPURenderer` uses). Rays start at the near plane and sample pixel centers.
- Compositing with your own scene: render into an `rgba16float` texture for HDR (glow above 1 kept for your tone mapping), with `settings.premultiplied` to draw it over your scene, and pass your depth buffer as `options.depth` (with a matrix camera) so your geometry hides the smoke behind it. `options.depthOut` (r32float) receives the depth of the first opaque or half-opaque hit. [examples/three](../examples/three) does this with three.js.
- Inspecting the grid: `channel` `"density"`, `"velocity"`, `"fluidity"` or `"cell_size"` draws a slice through the domain instead of the smoke, along `sliceAxis` (`"x"`, `"y"` or `"z"`) at `slicePosition` (a fraction of the domain), with the colors spanning `sliceRange` (density, or speed in m/s).
- Several simulations in one image: `dcgrid.renderMulti([{ renderer, settings }, ...], camera, textureOrCanvasContext, { slabs, scale })` draws up to 4 simulations (each placed with its `domainPosition` and `domainRotation`) from one camera. Each raymarches into depth slabs shared by all, composited front to back, so overlapping domains order correctly, and each domain's smoke shadows the others' from the sun (surfaces take shadows from their own domain only). Draw the floor in one layer.
- Placing the domain in your world: `settings.domainPosition` (meters, the domain's origin corner) and `settings.domainRotation` (a quaternion about that corner) take the camera in world coordinates. The simulation stays in domain coordinates, with y up.

## Behavior

Nothing blocks. `create` and `reset` return at once; `whenReady()` resolves once the pipelines are compiled and the grid is initialized. `step()` submits to the device queue without waiting. The adaptive grid reads refinement scores back asynchronously and applies them in a later step; `stepsInFlight` counts a step until its readback has arrived. So when the grid adapts depends on GPU timing if steps overlap. For results that repeat exactly (datasets, tests), step only when `stepsInFlight` is 0; [examples/batch](../examples/batch) does, and steps several simulations at once to keep the GPU busy. Errors are `DCGridError`s with a `code` (`invalid_argument`, `unsupported`, `not_ready`, `device`).

`dcgrid.wasm` is loaded from next to `dcgrid.mjs` (bundlers that handle `new URL(..., import.meta.url)` pick it up; Vite needs `optimizeDeps.exclude: ["dcgrid"]`, see [the example's config](../examples/basic/vite.config.ts)). `DCGrid.load({ wasm })` takes another URL or the bytes.

`dcgrid.queryLimits(device, desc)` tells before creating a simulation what a size and a device allow: the levels the adaptive grid gets for the size (each level halves the cells and needs a whole number of them along every axis, so 100 × 60 × 100 gets 3 of the 4 its smallest side allows; `paddedSize` gets them all), the blocks the coarsest level needs (`minBlocks`) and the most the device's largest storage buffer holds (`maxBlocks`; `maxCells` for the uniform grid).

The adaptive grid binds 8 storage buffers per shader stage and the uniform grid 6, so both run on a device with WebGPU's default limits. Large grids need larger storage buffers than the default 128 MiB binding: `DCGrid.requestDevice(adapter?)` and `DCGrid.requiredLimits(adapter)` request what the adapter allows.

## Building

`npm run build` compiles the library with Emscripten (installing the SDK into `../.emsdk` when `emcc` is not on the PATH) and the TypeScript wrapper into `dist/`. `npm test` runs the API checks on Dawn for Node (needs a GPU). `npm run test:browsers` runs the same file in Chrome, Safari, Firefox and Edge on macOS: it serves the package, opens [test/browser/index.html](test/browser/index.html) in each (Chrome, Edge and Firefox with throwaway profiles) and prints what each reports; name browsers to run fewer (`npm run test:browsers -- safari`). With `--realtime` it measures the frame times of the real-time profile instead ([test/browser/realtime.html](test/browser/realtime.html)).

Licence: GPL-3.0.
