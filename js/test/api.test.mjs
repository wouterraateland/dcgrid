// Runs the package on Dawn for Node (the `webgpu` package): scenes, building, stepping, field output,
// sources, solids, errors and the render module.
import assert from "node:assert/strict";
import { test } from "node:test";
import { create, globals } from "webgpu";

import { DCGrid, DCGridError, orbitCamera, sceneOrbit } from "../dist/index.js";

Object.assign(globalThis, globals);
// Keep the GPU object alive: Dawn for Node frees its instance when it is garbage collected, even
// while a device still processes events through it (a segmentation fault)
const gpu = (globalThis.dcgridTestGpu = create([]));
const adapter = await gpu.requestAdapter();
const device = await DCGrid.requestDevice(adapter);
const dcgrid = await DCGrid.load();

async function readVolume(texture, channels) {
  const [w, h, d] = [texture.width, texture.height, texture.depthOrArrayLayers];
  const row = 4 * channels * w, stride = Math.ceil(row / 256) * 256;
  const buffer = device.createBuffer({ size: stride * h * d, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: stride, rowsPerImage: h }, [w, h, d]);
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const bytes = new Uint8Array(buffer.getMappedRange());
  const out = new Float32Array(channels * w * h * d);
  for (let z = 0; z < d; z++)
    for (let y = 0; y < h; y++)
      out.set(new Float32Array(bytes.slice((z * h + y) * stride, (z * h + y) * stride + row).buffer), (z * h + y) * w * channels);
  buffer.unmap();
  return out;
}

const volumeTexture = (n, format) =>
  device.createTexture({ size: [n, n, n], dimension: "3d", format, usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });

test("lists the preset scenes", () => {
  assert.deepEqual(dcgrid.scenes.slice(0, 2), ["Sphere obstacle", "Open plume"]);
  const plume = dcgrid.describeScene(1, 64, { grid: "uniform" });
  assert.deepEqual(plume.desc.size, [64, 64, 64]);
  assert.equal(plume.desc.grid, "uniform");
  assert.equal(plume.desc.faces["-y"].type, "inflow");
});

test("finds scenes by name", () => {
  const byName = dcgrid.describeScene("Open plume", 64);
  assert.deepEqual(byName, dcgrid.describeScene(1, 64));
  assert.throws(() => dcgrid.describeScene("Nope", 64), (e) => e.code === "invalid_argument" && /Open plume/.test(e.message));
  assert.throws(() => dcgrid.describeScene(99, 64), (e) => e.code === "invalid_argument");
});

test("overrides a scene's settings with the base description", () => {
  const preset = dcgrid.describeScene("Wildfire", 64).desc;
  const desc = dcgrid.describeScene("Wildfire", 64, { vorticityConfinement: 0, maxBlocks: 1234, weather: { ignite: false }, faces: { "+y": { type: "outflow" } } }).desc;
  assert.equal(desc.vorticityConfinement, 0);
  assert.equal(desc.maxBlocks, 1234);
  assert.equal(desc.weather.ignite, false);
  assert.deepEqual(desc.weather.wind, preset.weather.wind, "the rest of the weather is the scene's");
  assert.equal(desc.faces["+y"].type, "outflow");
  assert.equal(desc.faces["-x"].type, preset.faces["-x"].type, "the other faces are the scene's");
  assert.deepEqual(desc.size, preset.size);
});

test("frames a scene with an orbit camera", () => {
  const orbit = sceneOrbit(dcgrid.describeScene(0, 64).view);
  const camera = orbitCamera(orbit);
  const toTarget = orbit.target.map((t, i) => t - camera.eye[i]);
  assert.ok(Math.abs(Math.hypot(...toTarget) - orbit.distance) < 1e-6 * orbit.distance, "eye at the orbit distance");
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  assert.ok(Math.abs(dot(camera.forward, camera.right)) < 1e-9 && Math.abs(dot(camera.forward, camera.up)) < 1e-9, "orthogonal basis");
  assert.ok(Math.abs(camera.fovScale - Math.sin((50 * Math.PI) / 180)) < 1e-9, "100° field of view");
});

test("preset inflow maps follow the face velocity", async () => {
  const scene = dcgrid.describeScene("Open plume", 64, { grid: "uniform" });
  const sim = dcgrid.create(device, scene.desc);
  await sim.whenReady();
  sim.applyScene("Open plume");
  const vector = volumeTexture(32, "rgba32float");
  const upflow = async (speed) => {
    const p = sim.getStepParams();
    p.faces["-y"].velocity = [0, speed, 0];
    sim.setStepParams({ faces: p.faces });
    await sim.reset();
    for (let i = 0; i < 5; i++) sim.step();
    await sim.idle();
    await sim.sampleField("velocity", vector);
    const vel = await readVolume(vector, 4);
    let vy = 0;
    for (let i = 1; i < vel.length; i += 4) vy += vel[i];
    return vy;
  };
  const fast = await upflow(300);
  const still = await upflow(0);
  const again = await upflow(300);
  assert.ok(fast > 0, `inflow drives the plume (${fast})`);
  assert.ok(Math.abs(still) < fast * 0.01, `no inflow at speed 0 (${still} against ${fast})`);
  assert.ok(Math.abs(again - fast) < fast * 0.01, `the map follows the speed back up (${again} against ${fast})`);
  sim.destroy();
});

test("rejects invalid descriptions", () => {
  assert.throws(() => dcgrid.create(device, { size: [2, 64, 64], cellSize: 10 }), (e) => e instanceof DCGridError && e.code === "invalid_argument");
  assert.throws(() => dcgrid.create(device, { size: [64, 64, 64], cellSize: 10, faces: { "-x": { type: "wall" } } }), /Unknown face type/);
});

test("refines around focus points next to the smoke, and where a score source says", async () => {
  const sim = dcgrid.create(device, {
    size: [64, 64, 64],
    cellSize: 100,
    dt: 1,
    maxBlocks: 1500,
    criterion: "density",
    criterionWeights: { static: 1, density: 0.01 },
    focusPoints: [[0.8, 0.8, 0.8, 0]],
  });
  await sim.whenReady();
  assert.deepEqual(sim.getStepParams().focusPoints, [[0.800000011920929, 0.800000011920929, 0.800000011920929, 0]]);
  const small = { size: [2, 2, 2], data: new Float32Array(8).fill(0.05) };
  sim.setSource(0, small, { center: [1200, 1200, 1200], size: [1200, 1200, 1200] });
  sim.setSource(1, { size: [2, 2, 2], data: new Float32Array(8).fill(5) }, { center: [1200, 5000, 5000], size: [1600, 1600, 1600] }, "score");
  // One step at a time: the grid adapts from score readbacks that arrive between steps
  for (let i = 0; i < 40; i++) {
    sim.step();
    await sim.idle();
  }
  const scalar = volumeTexture(32, "r32float");
  await sim.sampleField("cell_size", scalar);
  const size = await readVolume(scalar, 1);
  const at = (x, y, z) => size[(Math.floor(z * 32) * 32 + Math.floor(y * 32)) * 32 + Math.floor(x * 32)];
  assert.deepEqual([at(0.19, 0.19, 0.19), at(0.8, 0.8, 0.8), at(0.19, 0.78, 0.78), at(0.8, 0.2, 0.8)], [1, 1, 1, 2],
    "smoke, focus point and score source refined; elsewhere not");
  assert.throws(() => sim.setStepParams({ focusPoints: new Array(9).fill([0, 0, 0, 0]) }), (e) => e.code === "invalid_argument");
  sim.destroy();
});

test("reports the levels a size gets and the device's largest grid", () => {
  const l = dcgrid.queryLimits(device, { size: [100, 60, 100], cellSize: 100 });
  assert.equal(l.levels, 3);
  assert.equal(l.maxLevels, 4);
  assert.deepEqual(l.paddedSize, [104, 64, 104]);
  assert.equal(l.minBlocks, 7 * 4 * 7);
  const bytes = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
  assert.ok(l.maxBlocks * 2048 <= bytes && (l.maxBlocks + 1) * 2048 > bytes, `maxBlocks ${l.maxBlocks}`);
  assert.throws(() => dcgrid.queryLimits(device, { size: [2, 64, 64], cellSize: 100 }), (e) => e.code === "invalid_argument");
});

test("runs the adaptive grid on a device with default limits", async () => {
  const small = await (await gpu.requestAdapter()).requestDevice();
  assert.equal(small.limits.maxStorageBuffersPerShaderStage, 8);
  const scene = dcgrid.describeScene("Wildfire", 64, { maxBlocks: 3000 });
  const sim = dcgrid.create(small, scene.desc);
  await sim.whenReady();
  sim.applyScene("Wildfire");
  for (let i = 0; i < 3; i++) sim.step();
  await sim.idle();
  assert.equal(sim.stats().steps, 3);
  sim.destroy();
  small.destroy();
});

test("names the device limit a large grid needs", async () => {
  const small = await (await gpu.requestAdapter()).requestDevice();
  const scene = dcgrid.describeScene(4, 256, { maxBlocks: 40000 });
  assert.throws(
    () => dcgrid.create(small, scene.desc),
    (e) => e.code === "invalid_argument" && /maxStorage/.test(e.message),
  );
  small.destroy();
});

for (const grid of ["adaptive", "uniform"]) {
  test(`${grid}: sources, solids and fields`, async () => {
    const sim = dcgrid.create(device, { size: [64, 64, 64], cellSize: 100, grid, maxBlocks: 1500, dt: 1, criterion: "static" });
    assert.equal(sim.ready, false);
    assert.throws(() => sim.step(), (e) => e.code === "not_ready");
    await sim.whenReady();

    const n = 16, density = new Float32Array(n ** 3), lift = new Float32Array(4 * n ** 3);
    for (let z = 0; z < n; z++)
      for (let y = 0; y < n; y++)
        for (let x = 0; x < n; x++) {
          const r = Math.hypot(x / (n - 1) - 0.5, y / (n - 1) - 0.5, z / (n - 1) - 0.5);
          density[(z * n + y) * n + x] = r < 0.2 ? 0.01 : 0;
          lift[4 * ((z * n + y) * n + x) + 1] = 1;
        }
    sim.setSources({ size: [n, n, n], data: density }, { size: [n, n, n], data: lift });
    for (let i = 0; i < 5; i++) sim.step();
    await sim.idle();

    const scalar = volumeTexture(32, "r32float"), vector = volumeTexture(32, "rgba32float");
    await sim.sampleField("density", scalar);
    const rho = await readVolume(scalar, 1);
    await sim.sampleField("velocity", vector);
    const vel = await readVolume(vector, 4);
    assert.ok(rho.reduce((a, b) => a + b) > 0, "density from the source");
    let vy = 0;
    for (let i = 1; i < vel.length; i += 4) vy += vel[i];
    assert.ok(vy > 0, "upward velocity from the source");

    const sdf = new Float32Array(n ** 3);
    for (let z = 0; z < n; z++)
      for (let y = 0; y < n; y++)
        for (let x = 0; x < n; x++)
          sdf[(z * n + y) * n + x] = (Math.hypot(x / (n - 1) - 0.5, y / (n - 1) - 0.5, z / (n - 1) - 0.5) - 0.25) * 6400;
    sim.setSolids({ size: [n, n, n], data: sdf });
    sim.step();
    await sim.idle();
    await sim.sampleField("fluidity", scalar);
    const fluid = await readVolume(scalar, 1);
    assert.ok(fluid[(16 * 32 + 16) * 32 + 16] < 0.01, "solid at the center");
    assert.ok(fluid[0] > 0.99, "fluid in the corner");

    assert.equal(sim.stats().steps, 6);
    await sim.reset();
    assert.equal(sim.ready, true);
    sim.destroy();
  });
}

test("reads fields back to the CPU, weather fields too", async () => {
  const scene = dcgrid.describeScene("Wildfire", 64, { maxBlocks: 3000 });
  const sim = dcgrid.create(device, scene.desc);
  const early = sim.readField("density", [8, 8, 8]);
  await sim.whenReady();
  sim.applyScene("Wildfire");
  assert.equal((await early).length, 512, "a read before the simulation is ready waits for it");
  // The ground heats the air by a heat flux: tens of seconds for the fire to show
  for (let i = 0; i < 30; i++) sim.step();
  const n = 32;
  const [density, velocity, temperature] = await Promise.all([
    sim.readField("density", [n, n, n]),
    sim.readField("velocity", [n, n, n]),
    sim.readField("temperature", [n, n, n]),
  ]);
  assert.equal(density.length, n ** 3);
  assert.equal(velocity.length, 4 * n ** 3);
  const max = (a) => a.reduce((m, x) => Math.max(m, x), -Infinity), min = (a) => a.reduce((m, x) => Math.min(m, x), Infinity);
  assert.ok(min(temperature) > 200 && max(temperature) < 2000, `potential temperature in kelvin (${min(temperature)} to ${max(temperature)})`);
  assert.ok(max(temperature) > min(temperature) + 10, "the fire heats the air");
  assert.equal((await sim.readField("ash", [n, n, n])).length, n ** 3);
  // The same values as sampleField
  const texture = volumeTexture(n, "r32float");
  await sim.sampleField("temperature", texture);
  assert.deepEqual(await readVolume(texture, 1), temperature);
  assert.deepEqual((await sim.readField("density")).length, 64 ** 3, "the grid's cells by default");
  sim.destroy();

  const plain = dcgrid.create(device, { size: [32, 32, 32], cellSize: 100, maxBlocks: 600 });
  await assert.rejects(plain.readField("temperature", [8, 8, 8]), (e) => e.code === "invalid_argument" && /weather/.test(e.message));
  await assert.rejects(plain.readField("scalar0", [8, 8, 8]), (e) => e.code === "invalid_argument");
  const pending = plain.readField("density", [8, 8, 8]);
  plain.destroy();
  await assert.rejects(pending, "destroying the simulation fails a pending read");
});

test("rejects inflow maps of the wrong length", async () => {
  const sim = dcgrid.create(device, { size: [32, 16, 8], cellSize: 100, maxBlocks: 600, faces: { "-y": { type: "inflow" } } });
  await sim.whenReady();
  assert.throws(() => sim.setInflowMap("-y", new Float32Array(32 * 8)), (e) => e.code === "invalid_argument" && /1024 values/.test(e.message));
  sim.setInflowMap("-y", new Float32Array(4 * 32 * 8));
  assert.throws(() => sim.setInflowMap("-x", new Float32Array(4 * 16 * 8)), (e) => e.code === "invalid_argument" && /inflow faces/.test(e.message));
  sim.destroy();
});

test("exports fields as an OpenVDB file", async () => {
  const scene = dcgrid.describeScene("Open plume", 64, { maxBlocks: 3000 });
  const sim = dcgrid.create(device, scene.desc);
  await sim.whenReady();
  sim.applyScene("Open plume");
  for (let i = 0; i < 20; i++) sim.step();
  const bytes = await sim.exportVdb(["density", "velocity"], [32, 32, 32]);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  assert.equal(view.getUint32(0, true), 0x56444220, "the VDB magic number");
  assert.equal(view.getUint32(8, true), 224, "file format version");
  // Header (8 + 12 + 1 + 36 bytes), no file metadata, then the grid count and the first descriptor
  assert.equal(view.getUint32(57, true), 0);
  assert.equal(view.getInt32(61, true), 2, "a grid per field");
  const text = new TextDecoder("latin1").decode(bytes);
  for (const s of ["density", "Tree_float_5_4_3", "velocity", "Tree_vec3s_5_4_3", "fog volume", "ScaleTranslateMap"])
    assert.ok(text.includes(s), s);
  const empty = await sim.exportVdb([]);
  assert.equal(new DataView(empty.buffer, empty.byteOffset).getInt32(61, true), 0, "no fields: no grids");
  await assert.rejects(sim.exportVdb(["temperature"]), (e) => e.code === "invalid_argument");
  sim.destroy();
});

test("turns a mesh into a solid", async () => {
  const scene = dcgrid.describeScene("Open plume", 64, { maxBlocks: 2000 });
  const sim = dcgrid.create(device, scene.desc);
  await sim.whenReady();
  const D = 64 * sim.cellSize, c = D / 2, r = 0.2 * D;
  // A box 2r × r × 2r around the domain's center, its triangles facing out
  const positions = new Float32Array(
    [0, 1, 2, 3, 4, 5, 6, 7].flatMap((i) => [c + (i & 1 ? r : -r), c + (i & 2 ? r / 2 : -r / 2), c + (i & 4 ? r : -r)]),
  );
  const indices = new Uint32Array([0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5]);
  const { volume, placement } = dcgrid.meshToSdf({ positions, indices }, { resolution: 32 });
  assert.deepEqual(volume.size, [32, 16, 32]);
  placement.center.forEach((x) => assert.ok(Math.abs(x - c) < 1e-3 * D, `centered (${placement.center})`));
  const at = (i, j, k) => volume.data[(k * 16 + j) * 32 + i];
  const h = placement.size[1] / 15;
  assert.ok(Math.abs(at(16, 8, 16) + r / 2) < h, `half the box's height inside at its center (${at(16, 8, 16)}, ${-r / 2})`);
  assert.ok(at(0, 0, 0) > 0, "outside at the corner");
  assert.ok(dcgrid.meshToSdf({ positions, indices }, { size: [8, 9, 10], padding: 0 }).volume.data.length === 720);
  assert.throws(() => dcgrid.meshToSdf({ positions, indices: new Uint32Array([0, 1, 8]) }), (e) => e.code === "invalid_argument");

  // As a shell 4 cells thick: hollow, so fluid at the center and solid in the walls
  const shell = dcgrid.meshToSdf({ positions, indices }, { resolution: 32, thickness: 4 * sim.cellSize });
  const s = (i, j, k) => shell.volume.data[(k * shell.volume.size[1] + j) * shell.volume.size[0] + i];
  const [sx, sy, sz] = shell.volume.size.map((n) => n >> 1);
  assert.ok(s(sx, sy, sz) > 0, `hollow (${s(sx, sy, sz)})`);
  assert.ok(Math.abs(s(sx, sy, sz) - (r / 2 - 2 * sim.cellSize)) < shell.placement.size[1] / (shell.volume.size[1] - 1),
    "the center is half the box's height less half the wall away from the wall");
  assert.ok(shell.placement.size[0] > 2 * r + 4 * sim.cellSize, "the box grows by half the thickness on each side");

  sim.setSolid(0, volume, placement);
  const fluidity = await sim.readField("fluidity", [16, 16, 16]);
  assert.ok(fluidity[(8 * 16 + 8) * 16 + 8] < 0.5, "the box's center is solid");
  assert.ok(fluidity[(8 * 16 + 8) * 16 + 1] > 0.5, "beside it is fluid");
  sim.destroy();
});

test("continues from a saved state as the uninterrupted run, and takes initial fields", async () => {
  const scene = dcgrid.describeScene("Open plume", 64, { maxBlocks: 2000 });
  const create = async () => {
    const sim = dcgrid.create(device, scene.desc);
    await sim.whenReady();
    sim.applyScene("Open plume");
    return sim;
  };
  const run = async (sim, n) => {
    for (let i = 0; i < n; i++) {
      sim.step();
      await sim.idle();
    }
  };
  const a = await create();
  await run(a, 10);
  const state = await a.saveState();
  assert.ok(state instanceof Uint8Array && state.length > 1000);
  await run(a, 10);
  const expected = await a.readField("density", [32, 32, 32]);

  const b = await create();
  await b.loadState(state);
  assert.equal(b.stats().steps, 10);
  await run(b, 10);
  assert.deepEqual(await b.readField("density", [32, 32, 32]), expected, "identical density after 10 more steps");
  await assert.rejects(b.loadState(state.slice(0, 100)), (e) => e.code === "invalid_argument");
  b.destroy();

  // A ball of smoke at rest
  await a.reset();
  a.setSources(null, null);
  const n = 17, ball = new Float32Array(n ** 3);
  for (let z = 0; z < n; z++)
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++) ball[(z * n + y) * n + x] = Math.hypot(x / (n - 1) - 0.5, y / (n - 1) - 0.5, z / (n - 1) - 0.5) < 0.2 ? 1 : 0;
  await a.setFields({ density: { size: [n, n, n], data: ball } });
  const rho = await a.readField("density", [16, 16, 16]);
  assert.ok(Math.abs(rho[(8 * 16 + 8) * 16 + 8] - 1) < 1e-4 && rho[0] === 0, "the ball is in place");
  const cells = await a.readField("cell_size", [16, 16, 16]);
  assert.equal(cells[(8 * 16 + 8) * 16 + 8], 1, "refined to the finest cells");
  a.destroy();
});

test("cells inside solids move with them", async () => {
  // A ball in a 100 m/s jet: advection used to leave the jet's speed in the ball's cells
  const scene = dcgrid.describeScene("Sphere obstacle", 64, { maxBlocks: 3000 });
  const sim = dcgrid.create(device, scene.desc);
  await sim.whenReady();
  sim.applyScene("Sphere obstacle");
  for (let i = 0; i < 20; i++) sim.step();
  const [v, f] = await Promise.all([sim.readField("velocity"), sim.readField("fluidity")]);
  let solid = 0, fastest = 0;
  for (let i = 0; i < f.length; i++)
    if (f[i] === 0) { solid++; fastest = Math.max(fastest, Math.hypot(v[4 * i], v[4 * i + 1], v[4 * i + 2])); }
  assert.ok(solid > 100, `cells inside the ball (${solid})`);
  assert.equal(fastest, 0, "no velocity inside a still solid");
  sim.destroy();

  // A moving cube: its cells take its velocity
  const moving = dcgrid.create(device, { size: [32, 32, 32], cellSize: 100, maxBlocks: 600 });
  await moving.whenReady();
  const n = 5, cube = new Float32Array(n ** 3).fill(-200);
  moving.setSolid(0, { size: [n, n, n], data: cube }, { center: [1600, 1600, 1600], size: [800, 800, 800], velocity: [10, 0, 0] });
  moving.step();
  const mv = await moving.readField("velocity"), mf = await moving.readField("fluidity");
  const centre = (16 * 32 + 16) * 32 + 16;
  assert.equal(mf[centre], 0);
  assert.ok(Math.abs(mv[4 * centre] - 10) < 1e-4 && mv[4 * centre + 1] === 0, `the cube's velocity (${mv[4 * centre]})`);
  moving.destroy();
});

test("places solids and sources", async () => {
  const sim = dcgrid.create(device, { size: [64, 64, 64], cellSize: 100, grid: "uniform", dt: 1 });
  await sim.whenReady();
  const n = 16, ball = new Float32Array(n ** 3);
  for (let z = 0; z < n; z++)
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++)
        ball[(z * n + y) * n + x] = (Math.hypot(x / (n - 1) - 0.5, y / (n - 1) - 0.5, z / (n - 1) - 0.5) - 0.4) * 2400;
  const at = (v, x, y, z) => v[(Math.floor(z / 200) * 32 + Math.floor(y / 200)) * 32 + Math.floor(x / 200)];
  sim.setSolid(0, { size: [n, n, n], data: ball }, { center: [1600, 3200, 3200], size: [2400, 2400, 2400] });
  sim.setSolid(5, { size: [n, n, n], data: ball }, { center: [4800, 3200, 3200], size: [2400, 2400, 2400] });
  sim.setSource(1, { size: [2, 2, 2], data: new Float32Array(8).fill(1) }, { center: [1200, 1200, 1200], size: [1600, 1600, 1600] });
  sim.step();
  await sim.idle();
  const scalar = volumeTexture(32, "r32float");
  await sim.sampleField("fluidity", scalar);
  let fluid = await readVolume(scalar, 1);
  assert.ok(at(fluid, 1600, 3200, 3200) < 0.01 && at(fluid, 4800, 3200, 3200) < 0.01, "two solids");
  assert.ok(at(fluid, 3200, 3200, 3200) > 0.99, "fluid between them");
  await sim.sampleField("density", scalar);
  const rho = await readVolume(scalar, 1);
  assert.ok(at(rho, 1200, 1200, 1200) > 0.5 && at(rho, 5200, 5200, 5200) === 0, "density in the source's box only");

  sim.placeSolid(5, { center: [4800, 1600, 3200], size: [2400, 2400, 2400] });
  sim.step();
  await sim.idle();
  await sim.sampleField("fluidity", scalar);
  fluid = await readVolume(scalar, 1);
  assert.ok(at(fluid, 4800, 3200, 3200) > 0.99 && at(fluid, 4800, 1600, 3200) < 0.01, "a moved solid");
  assert.throws(() => sim.placeSolid(2, { center: [0, 0, 0] }), (e) => e.code === "invalid_argument");

  // Moving solid 5 along +x pushes the air ahead of it
  sim.setSolid(0, null);
  sim.setSource(1, null);
  await sim.reset();
  sim.placeSolid(5, { center: [3200, 3200, 3200], size: [2400, 2400, 2400], velocity: [50, 0, 0] });
  for (let i = 0; i < 5; i++) sim.step();
  await sim.idle();
  const vector = volumeTexture(32, "rgba32float");
  await sim.sampleField("velocity", vector);
  const vel = await readVolume(vector, 4);
  const ahead = vel[4 * ((16 * 32 + 16) * 32 + 21)];
  assert.ok(ahead > 20, `the air ahead of a moving solid moves along (${ahead})`);
  assert.throws(() => sim.setSolid(8, null), (e) => e.code === "invalid_argument");
  sim.destroy();
});

const sum = (v, stride = 1, c = 0) => {
  let s = 0;
  for (let i = c; i < v.length; i += stride) s += v[i];
  return s;
};

test("fades density and takes solver settings", async () => {
  const sim = dcgrid.create(device, { size: [64, 64, 64], cellSize: 100, grid: "uniform", dt: 1, densityDissipation: 0.5 });
  await sim.whenReady();
  assert.equal(sim.getStepParams().densityDissipation, 0.5);
  sim.setSource(0, { size: [2, 2, 2], data: new Float32Array(8).fill(0.01) }, { center: [3200, 3200, 3200], size: [1600, 1600, 1600] });
  const scalar = volumeTexture(32, "r32float");
  const totalAfter = async (n) => {
    for (let i = 0; i < n; i++) sim.step();
    await sim.idle();
    await sim.sampleField("density", scalar);
    return sum(await readVolume(scalar, 1));
  };
  const a = await totalAfter(20), b = await totalAfter(10);
  assert.ok(a > 0 && Math.abs(b - a) < 0.02 * a, `density settles under a constant source (${a} to ${b})`);
  sim.setStepParams({ pressureSmoothing: 3, pressureCoarseSmoothing: 8 });
  assert.equal(sim.getStepParams().pressureCoarseSmoothing, 8);
  assert.throws(() => sim.setStepParams({ densityDissipation: -1 }), (e) => e.code === "invalid_argument");
  sim.setStepParams({ vorticityConfinement: 5 });
  assert.equal(sim.getStepParams().vorticityConfinement, 5);
  sim.step();
  await sim.idle();
  assert.equal(dcgrid.describeScene("Wildfire", 64).desc.vorticityConfinement, 10, "preset weather scenes keep their confinement");
  sim.destroy();
});

test("lifts heat with buoyancy", async () => {
  const sim = dcgrid.create(device, { size: [64, 64, 64], cellSize: 100, grid: "uniform", dt: 1, scalarCount: 1, scalars: [{ buoyancy: 0.25 }] });
  await sim.whenReady();
  assert.equal(sim.getStepParams().scalars[0].buoyancy, 0.25);
  sim.setSource(0, { size: [2, 2, 2], data: new Float32Array(8).fill(10) }, { center: [3200, 1200, 3200], size: [1200, 1200, 1200] }, "scalar0");
  for (let i = 0; i < 12; i++) sim.step();
  await sim.idle();
  const vector = volumeTexture(32, "rgba32float");
  await sim.sampleField("velocity", vector);
  const vel = await readVolume(vector, 4);
  const up = vel[4 * ((16 * 32 + 10) * 32 + 16) + 1];
  assert.ok(up > 1, `the air above a heat source rises (${up} m/s)`);
  sim.setStepParams({ densityBuoyancy: -0.125, scalars: [{ buoyancy: 0 }] });
  assert.deepEqual([sim.getStepParams().densityBuoyancy, sim.getStepParams().scalars[0].buoyancy], [-0.125, 0]);
  sim.destroy();
});

test("emits and renders two colored smokes", async () => {
  const sim = dcgrid.create(device, { size: [64, 64, 64], cellSize: 100, grid: "uniform", dt: 1, scalarCount: 2 });
  const renderer = sim.createRenderer();
  await sim.whenReady();
  await renderer.whenReady();
  const cube = { size: [2, 2, 2], data: new Float32Array(8).fill(0.2) };
  sim.setSource(0, cube, { center: [1600, 3200, 3200], size: [1600, 1600, 1600] }, "scalar0");
  sim.setSource(1, cube, { center: [4800, 3200, 3200], size: [1600, 1600, 1600] }, "scalar1");
  assert.throws(() => sim.setSource(2, cube, undefined, "scalar2"), (e) => e.code === "invalid_argument");
  for (let i = 0; i < 5; i++) sim.step();
  await sim.idle();
  const scalar = volumeTexture(32, "r32float");
  const at = (v, x) => v[(16 * 32 + 16) * 32 + Math.floor(x / 200)];
  await sim.sampleField("scalar0", scalar);
  const a = await readVolume(scalar, 1);
  await sim.sampleField("scalar1", scalar);
  const b = await readVolume(scalar, 1);
  assert.ok(at(a, 1600) > 0.5 && at(a, 4800) === 0 && at(b, 4800) > 0.5 && at(b, 1600) === 0, "each field from its source");

  const W = 160, H = 90;
  const target = device.createTexture({ size: [W, H], format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
  const settings = { ...dcgrid.defaults().render, solids: false, scalarColors: [[1, 0, 0, 1], [0, 0, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]] };
  renderer.render(orbitCamera({ target: [3200, 3200, 3200], distance: 12000, yaw: 0, pitch: 0 }), settings, target);
  const buffer = device.createBuffer({ size: 768 * H, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture: target }, { buffer, bytesPerRow: 768 }, [W, H]);
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const px = new Uint8Array(buffer.getMappedRange());
  let red = 0, blue = 0;
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const [r, , bl, alpha] = px.subarray(y * 768 + 4 * x, y * 768 + 4 * x + 4);
      if (alpha > 64 && r > 2 * bl + 10) red++;
      if (alpha > 64 && bl > 2 * r + 10) blue++;
    }
  assert.ok(red > 100 && blue > 100, `red and blue smoke in the image (${red} and ${blue} pixels)`);
  renderer.destroy();
  sim.destroy();
});

test("advects with MacCormack past a solid", async () => {
  for (const grid of ["adaptive", "uniform"]) {
    const scene = dcgrid.describeScene("Sphere obstacle", 64, { grid, maxBlocks: 4000 });
    const sim = dcgrid.create(device, { ...scene.desc, advection: "maccormack" });
    await sim.whenReady();
    sim.applyScene("Sphere obstacle");
    assert.equal(sim.getStepParams().advection, "maccormack");
    for (let i = 0; i < 30; i++) sim.step();
    await sim.idle();
    const vector = volumeTexture(32, "rgba32float");
    await sim.sampleField("velocity", vector);
    const vel = await readVolume(vector, 4);
    let fastest = 0;
    for (let i = 0; i < vel.length; i += 4) fastest = Math.max(fastest, Math.hypot(vel[i], vel[i + 1], vel[i + 2]));
    const inflow = Math.hypot(...scene.desc.faces["-y"].velocity);
    assert.ok(Number.isFinite(fastest) && fastest < 3 * inflow, `${grid}: stable (fastest ${fastest} m/s, inflow ${inflow})`);
    assert.throws(() => sim.setStepParams({ advection: "bfecc" }), (e) => e.code === "invalid_argument");
    sim.destroy();
  }
});

test("adds a force field from WGSL", async () => {
  const userCode = `
    fn userForce(p: vec3f, v: vec3f, density: f32) -> vec3f {
      let r = p - vec3f(3200.0);
      return userParam(0u) * vec3f(-r.z, 0.0, r.x) / 3200.0;
    }`;
  const sim = dcgrid.create(device, { size: [64, 64, 64], cellSize: 100, dt: 1, userCode, userParams: [2] });
  await sim.whenReady();
  for (let i = 0; i < 4; i++) sim.step();
  await sim.idle();
  const vector = volumeTexture(32, "rgba32float");
  await sim.sampleField("velocity", vector);
  const vel = await readVolume(vector, 4);
  const vz = vel[4 * ((16 * 32 + 16) * 32 + 24) + 2];
  assert.ok(vz > 1, `the air swirls (${vz} m/s)`);
  sim.setStepParams({ userParams: [0, 1] });
  assert.deepEqual(sim.getStepParams().userParams.slice(0, 3), [0, 1, 0]);
  assert.throws(() => sim.setStepParams({ criterion: "user" }), (e) => e.code === "invalid_argument");
  sim.destroy();

  const broken = dcgrid.create(device, { size: [64, 64, 64], cellSize: 100, userCode: "fn userForce() -> f32 { return nope; }" });
  await assert.rejects(broken.whenReady(), (e) => e.code === "device" && /nope/.test(e.message));
  broken.destroy();
});

test("takes volumes from GPU textures and updates regions", async () => {
  const sim = dcgrid.create(device, { size: [64, 64, 64], cellSize: 100, grid: "uniform", dt: 1 });
  await sim.whenReady();
  const n = 16;
  const scalar = volumeTexture(32, "r32float");
  const fluidAtCenter = async () => {
    sim.step();
    await sim.idle();
    await sim.sampleField("fluidity", scalar);
    return (await readVolume(scalar, 1))[(16 * 32 + 16) * 32 + 16];
  };
  // A ball of radius 1600 m in an r16float texture of ours, then rewritten as empty
  const ball = new Float32Array(n ** 3);
  for (let z = 0; z < n; z++)
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++)
        ball[(z * n + y) * n + x] = (Math.hypot(x / (n - 1) - 0.5, y / (n - 1) - 0.5, z / (n - 1) - 0.5) - 0.25) * 6400;
  const half = (f) => {
    const b = new DataView(new ArrayBuffer(4));
    b.setFloat32(0, f);
    const x = b.getUint32(0), e = ((x >> 23) & 0xff) - 112;
    return e <= 0 ? (x >> 16) & 0x8000 : ((x >> 16) & 0x8000) | (e << 10) | ((x >> 13) & 0x3ff);
  };
  const sdf = device.createTexture({ size: [n, n, n], dimension: "3d", format: "r16float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  device.queue.writeTexture({ texture: sdf }, Uint16Array.from(ball, half), { bytesPerRow: 2 * n, rowsPerImage: n }, [n, n, n]);
  sim.setSolid(0, sdf);
  assert.ok((await fluidAtCenter()) < 0.01, "a solid from a texture");
  device.queue.writeTexture({ texture: sdf }, new Uint16Array(n ** 3).fill(half(1000)), { bytesPerRow: 2 * n, rowsPerImage: n }, [n, n, n]);
  sim.placeSolid(0, {});
  assert.ok((await fluidAtCenter()) > 0.99, "the solid follows the texture");
  const bytes = device.createTexture({ size: [n, n, n], dimension: "3d", format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING });
  assert.throws(() => sim.setSource(0, bytes), (e) => e.code === "invalid_argument");

  sim.setSolid(0, { size: [n, n, n], data: new Float32Array(n ** 3).fill(1000) });
  sim.updateSolid(0, [6, 6, 6], { size: [4, 4, 4], data: new Float32Array(64).fill(-1000) });
  assert.ok((await fluidAtCenter()) < 0.01, "a region written into a solid");
  assert.throws(() => sim.updateSolid(0, [14, 0, 0], { size: [4, 4, 4], data: new Float32Array(64) }), (e) => e.code === "invalid_argument");
  sim.destroy();
  sdf.destroy();
});

test("takes a weather terrain from a height map", async () => {
  const scene = dcgrid.describeScene("Wildfire", 64, { maxBlocks: 4681 });
  const sim = dcgrid.create(device, scene.desc);
  sim.applyScene("Wildfire");
  await sim.whenReady();
  const n = 33, height = new Float32Array(n * n);
  for (let z = 0; z < n; z++)
    for (let x = 0; x < n; x++) height[z * n + x] = Math.abs(x / (n - 1) - 0.5) < 0.2 && Math.abs(z / (n - 1) - 0.5) < 0.2 ? 3000 : 0;
  sim.setTerrain({ size: [n, n], height });
  sim.step();
  await sim.idle();
  const scalar = volumeTexture(32, "r32float");
  await sim.sampleField("fluidity", scalar);
  const fluid = await readVolume(scalar, 1);
  assert.ok(fluid[(16 * 32 + 6) * 32 + 16] < 0.01, "solid under the plateau");
  assert.ok(fluid[(3 * 32 + 6) * 32 + 3] > 0.99, "air beside it");
  assert.throws(() => sim.setTerrain({ size: [n, n], height: new Float32Array(5) }), (e) => e.code === "invalid_argument");
  sim.setTerrain(null);
  sim.destroy();
});

test("renders a moved and rotated domain from a world camera", async () => {
  const scene = dcgrid.describeScene(0, 64, { maxBlocks: 4000 });
  const sim = dcgrid.create(device, scene.desc);
  sim.applyScene(0);
  const renderer = sim.createRenderer();
  await renderer.whenReady();
  for (let i = 0; i < 10; i++) sim.step();
  await sim.idle();
  const W = 160, H = 90;
  const shot = async (camera, settings) => {
    const target = device.createTexture({ size: [W, H], format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
    renderer.render(camera, settings, target);
    const buffer = device.createBuffer({ size: 768 * H, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture: target }, { buffer, bytesPerRow: 768 }, [W, H]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    return new Uint8Array(buffer.getMappedRange()).slice();
  };
  const camera = orbitCamera(sceneOrbit(scene.view));
  const plain = await shot(camera, scene.render);

  // The domain turned 0.7 rad about a tilted axis and moved; the camera and sun follow
  const axis = [0.3, 1, 0.2], len = Math.hypot(...axis), s = Math.sin(0.35);
  const [x, y, z, w] = [(axis[0] / len) * s, (axis[1] / len) * s, (axis[2] / len) * s, Math.cos(0.35)];
  const R = [
    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
  ];
  const rotate = (v) => R.map((row) => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);
  const position = [1234, -500, 8000];
  const world = {
    ...camera,
    eye: rotate(camera.eye).map((c, i) => c + position[i]),
    right: rotate(camera.right),
    up: rotate(camera.up),
    forward: rotate(camera.forward),
    sunDirection: rotate(camera.sunDirection),
  };
  const moved = await shot(world, { ...scene.render, domainPosition: position, domainRotation: [x, y, z, w] });
  let worst = 0, total = 0, lit = 0;
  for (let i = 0; i < plain.length; i++) {
    const d = Math.abs(plain[i] - moved[i]);
    worst = Math.max(worst, d);
    total += d;
    lit += plain[i] > 0 ? 1 : 0;
  }
  assert.ok(lit > 1000, "something rendered");
  assert.ok(total / plain.length < 0.5 && worst <= 16, `the same image (mean ${total / plain.length}, worst ${worst})`);
  const off = await shot(camera, { ...scene.render, domainPosition: position, domainRotation: [x, y, z, w] });
  let changed = 0;
  for (let i = 0; i < plain.length; i++) changed += plain[i] !== off[i] ? 1 : 0;
  assert.ok(changed > 1000, "the transform moves the domain in the image");
  renderer.destroy();
  sim.destroy();
});

test("sharpens shadows with a finer light volume", async () => {
  const scene = dcgrid.describeScene("Open plume", 64, { grid: "uniform" });
  const sim = dcgrid.create(device, scene.desc);
  sim.applyScene("Open plume");
  const renderer = sim.createRenderer();
  await renderer.whenReady();
  for (let i = 0; i < 15; i++) sim.step();
  await sim.idle();
  const W = 160, H = 90;
  const shot = async (settings) => {
    const target = device.createTexture({ size: [W, H], format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
    renderer.render(orbitCamera(sceneOrbit(scene.view)), settings, target);
    const buffer = device.createBuffer({ size: 768 * H, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture: target }, { buffer, bytesPerRow: 768 }, [W, H]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    return new Uint8Array(buffer.getMappedRange()).slice();
  };
  const diff = (a, b) => a.reduce((n, x, i) => n + (x !== b[i] ? 1 : 0), 0);
  const base = await shot(scene.render);
  assert.equal(diff(base, await shot({ ...scene.render, lightResolution: 128 })), 0, "128 is the default");
  assert.ok(diff(base, await shot({ ...scene.render, lightResolution: 8 })) > 100, "a coarse light volume changes the shading");
  assert.ok(diff(base, await shot({ ...scene.render, lightResolution: 32 })) > 100, "and a medium one");
  assert.equal(diff(base, await shot({ ...scene.render, lightResolution: 512 })), 0, "never finer than the cells (64 here)");
  assert.throws(() => renderer.render(orbitCamera(sceneOrbit(scene.view)), { ...scene.render, lightResolution: 5000 }, device.createTexture({ size: [4, 4], format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING })), (e) => e.code === "invalid_argument");
  renderer.destroy();
  sim.destroy();
});

test("raymarches with longer steps or from the light volume, much as by default", async () => {
  const scene = dcgrid.describeScene("Open plume", 64, { maxBlocks: 2000 });
  const sim = dcgrid.create(device, scene.desc);
  sim.applyScene("Open plume");
  const renderer = sim.createRenderer();
  await renderer.whenReady();
  for (let i = 0; i < 30; i++) sim.step();
  await sim.idle();
  const W = 160, H = 90;
  const shot = async (settings) => {
    const target = device.createTexture({ size: [W, H], format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
    renderer.render(orbitCamera(sceneOrbit(scene.view)), { ...scene.render, ...settings }, target);
    const buffer = device.createBuffer({ size: 768 * H, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture: target }, { buffer, bytesPerRow: 768 }, [W, H]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const px = new Uint8Array(buffer.getMappedRange()).slice();
    buffer.unmap();
    return px;
  };
  const meanDiff = (a, b) => a.reduce((n, x, i) => n + Math.abs(x - b[i]), 0) / a.length;
  // Renders overlap: each submitted one counts until the GPU has finished it
  const target = device.createTexture({ size: [W, H], format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING });
  for (let i = 0; i < 3; i++) renderer.render(orbitCamera(sceneOrbit(scene.view)), scene.render, target);
  assert.equal(renderer.inFlight, 3, "three renders in flight");
  assert.ok(renderer.busy);
  while (renderer.inFlight > 0) {
    sim.poll();
    await new Promise((r) => setTimeout(r, 1));
  }
  assert.ok(!renderer.busy, "none once the GPU has finished them");
  const defaults = dcgrid.defaults().render;
  assert.equal(defaults.raymarchStep, 0);
  assert.equal(defaults.sampleLightVolume, false);
  const base = await shot({});
  assert.equal(meanDiff(base, await shot({ raymarchStep: 0.5 })), 0, "0 is half a cell");
  for (const settings of [{ raymarchStep: 1 }, { raymarchStep: 1, sampleLightVolume: true }, { raymarchStep: 1.5, sampleLightVolume: true, lightResolution: 32 }]) {
    const d = meanDiff(base, await shot(settings));
    assert.ok(d > 0 && d < 4, `${JSON.stringify(settings)} differs a little (${d.toFixed(2)} of 255 per channel)`);
  }
  renderer.destroy();
  sim.destroy();
});

test("moves the debug slice and sets its range", async () => {
  const scene = dcgrid.describeScene("Open plume", 64, { grid: "uniform" });
  const sim = dcgrid.create(device, scene.desc);
  sim.applyScene("Open plume");
  const renderer = sim.createRenderer();
  await renderer.whenReady();
  for (let i = 0; i < 15; i++) sim.step();
  await sim.idle();
  const W = 160, H = 90;
  const red = async (settings) => {
    const target = device.createTexture({ size: [W, H], format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
    renderer.render(orbitCamera(sceneOrbit(scene.view)), { ...scene.render, channel: "density", solids: false, ...settings }, target);
    const buffer = device.createBuffer({ size: 768 * H, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture: target }, { buffer, bytesPerRow: 768 }, [W, H]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const px = new Uint8Array(buffer.getMappedRange());
    let sum = 0;
    for (let i = 0; i < px.length; i += 4) sum += px[i];
    return sum;
  };
  const defaults = dcgrid.defaults().render;
  assert.equal(defaults.sliceAxis, "z");
  assert.equal(defaults.slicePosition, 0.5);
  const center = await red({});
  assert.equal(center, await red({ sliceRange: [0, 0.01] }), "the default density range is 0 to 0.01");
  assert.ok(await red({ sliceRange: [0, 1] }) < center / 4, "a wider range dims the slice");
  assert.ok(await red({ slicePosition: 0.02 }) < center / 2, "the plume rises through the center, not the edge");
  assert.ok((await red({ sliceAxis: "x" })) > center / 2, "a slice along x through the center also cuts the plume");
  const low = await red({ sliceAxis: "y", slicePosition: 0.1 }), high = await red({ sliceAxis: "y", slicePosition: 0.95 });
  assert.notEqual(low, high, "horizontal slices differ with height");
  renderer.destroy();
  sim.destroy();
});

test("takes shading settings", async () => {
  const scene = dcgrid.describeScene("Open plume", 64, { grid: "uniform" });
  const sim = dcgrid.create(device, scene.desc);
  sim.applyScene("Open plume");
  const renderer = sim.createRenderer();
  await renderer.whenReady();
  for (let i = 0; i < 15; i++) sim.step();
  await sim.idle();
  const W = 160, H = 90;
  const shot = async (settings) => {
    const target = device.createTexture({ size: [W, H], format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
    renderer.render(orbitCamera(sceneOrbit(scene.view)), { ...scene.render, ...settings }, target);
    const buffer = device.createBuffer({ size: 768 * H, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture: target }, { buffer, bytesPerRow: 768 }, [W, H]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    return new Uint8Array(buffer.getMappedRange()).slice();
  };
  const diff = (a, b) => a.reduce((n, x, i) => n + (x !== b[i] ? 1 : 0), 0);
  const d = dcgrid.defaults().render;
  assert.deepEqual([d.phaseAnisotropy.map((g) => Math.round(g * 100)), d.floor, d.floorPattern, d.smokeRamp], [[83, -30], true, "checkerboard", []]);
  const base = await shot({});
  const same = { phaseAnisotropy: d.phaseAnisotropy, floor: true, floorPattern: "checkerboard", smokeRamp: [] };
  assert.equal(diff(base, await shot(same)), 0, "the defaults change nothing");
  for (const [name, settings] of Object.entries({
    ramp: { smokeRamp: [[1, 0, 0, 0], [0, 0, 1, 0.001]] },
    phase: { smokePhase: true, phaseAnisotropy: [0.9, -0.5] },
    floor: { floor: false },
    pattern: { floorPattern: "plain" },
  }))
    assert.ok(diff(base, await shot(settings)) > 100, `${name} changes the image`);
  renderer.destroy();
  sim.destroy();
});

// Column-major 4×4 matrices (m[4 * column + row])
const mul = (a, b) => {
  const out = new Array(16).fill(0);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) out[4 * c + r] += a[4 * k + r] * b[4 * c + k];
  return out;
};
const invert = (m) => {
  // Gauss-Jordan on rows of the row-major form
  const a = [0, 1, 2, 3].map((r) => [0, 1, 2, 3].map((c) => m[4 * c + r]).concat([0, 1, 2, 3].map((c) => (c === r ? 1 : 0))));
  for (let i = 0; i < 4; i++) {
    let p = i;
    for (let r = i + 1; r < 4; r++) if (Math.abs(a[r][i]) > Math.abs(a[p][i])) p = r;
    [a[i], a[p]] = [a[p], a[i]];
    const d = a[i][i];
    for (let c = 0; c < 8; c++) a[i][c] /= d;
    for (let r = 0; r < 4; r++) if (r !== i) { const f = a[r][i]; for (let c = 0; c < 8; c++) a[r][c] -= f * a[i][c]; }
  }
  const out = new Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) out[4 * c + r] = a[r][c + 4];
  return out;
};
// View matrix of a camera basis (looking along -z), WebGPU projections (depth 0 to 1)
const viewOf = ({ eye, right, up, forward }) => {
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const back = forward.map((x) => -x);
  return [right[0], up[0], back[0], 0, right[1], up[1], back[1], 0, right[2], up[2], back[2], 0, -dot(right, eye), -dot(up, eye), -dot(back, eye), 1];
};
const perspective = (tanX, tanY, n, f) => [1 / tanX, 0, 0, 0, 0, 1 / tanY, 0, 0, 0, 0, f / (n - f), -1, 0, 0, (n * f) / (n - f), 0];
const orthographic = (halfX, halfY, n, f) => [1 / halfX, 0, 0, 0, 0, 1 / halfY, 0, 0, 0, 0, 1 / (n - f), 0, 0, 0, n / (n - f), 1];
const translate = (x, y) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, 0, 1];

test("lights the smoke with a point light and makes it glow", async () => {
  const scene = dcgrid.describeScene("Open plume", 64, { grid: "uniform" });
  const sim = dcgrid.create(device, scene.desc);
  sim.applyScene("Open plume");
  const renderer = sim.createRenderer();
  await renderer.whenReady();
  for (let i = 0; i < 20; i++) sim.step();
  await sim.idle();
  const W = 160, H = 90;
  const shot = async (settings) => {
    const target = device.createTexture({ size: [W, H], format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
    renderer.render(orbitCamera(sceneOrbit(scene.view)), { ...scene.render, ...settings }, target);
    const buffer = device.createBuffer({ size: 768 * H, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture: target }, { buffer, bytesPerRow: 768 }, [W, H]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const px = new Uint8Array(buffer.getMappedRange()).slice();
    let r = 0, g = 0, b = 0;
    for (let i = 0; i < px.length; i += 4) (r += px[i]), (g += px[i + 1]), (b += px[i + 2]);
    return { r, g, b, px };
  };
  const base = await shot({});
  assert.deepEqual((await shot({ lights: [], emissionField: "none" })).px, base.px, "no lights and no glow change nothing");
  const center = [3200, 3200, 3200];
  const lit = await shot({ lights: [{ type: "point", color: [1, 0.2, 0.1], intensity: 3, position: center, range: 2000, shadows: true }] });
  assert.ok(lit.r - lit.b > base.r - base.b + 1000, `a red point light inside the smoke reddens it (${lit.r - lit.b} vs ${base.r - base.b})`);
  const spot = await shot({ lights: [{ type: "spot", color: [0, 0, 1], intensity: 3, position: center, direction: [0, -1, 0], spotAngles: [1.2, 1.5] }] });
  assert.ok(spot.b > base.b + 1000, `a blue spot light (${spot.b} vs ${base.b})`);
  const sun2 = await shot({ lights: [{ type: "directional", color: [0, 1, 0], direction: [1, -1, 0], shadows: true }] });
  assert.ok(sun2.g > base.g + 1000, "a green directional light with shadows");
  // Dark smoke alone: an 8-bit target clamps the glow at 1
  const dark = await shot({ smokeColor: [0.05, 0.05, 0.05], solids: false });
  const glow = await shot({ smokeColor: [0.05, 0.05, 0.05], solids: false, emissionField: "density", emissionOpacity: 500, emissionRamp: [[0, 0, 0, 0], [4, 2, 0.5, 0.002]] });
  assert.ok(glow.r > dark.r * 1.5 && glow.r > glow.b * 3, `an emissive plume glows orange (r ${glow.r} vs ${dark.r}, b ${glow.b})`);
  const t = device.createTexture({ size: [4, 4], format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING });
  assert.throws(() => renderer.render(orbitCamera(sceneOrbit(scene.view)), { emissionField: "scalar0" }, t), (e) => e.code === "invalid_argument");
  renderer.destroy();
  sim.destroy();
});

test("renders from view-projection matrices", async () => {
  const scene = dcgrid.describeScene("Sphere obstacle", 64, { grid: "uniform" });
  const sim = dcgrid.create(device, scene.desc);
  sim.applyScene("Sphere obstacle");
  const renderer = sim.createRenderer();
  await renderer.whenReady();
  for (let i = 0; i < 15; i++) sim.step();
  await sim.idle();
  const W = 160, H = 90;
  const shot = async (camera) => {
    const target = device.createTexture({ size: [W, H], format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
    renderer.render(camera, scene.render, target);
    const buffer = device.createBuffer({ size: 768 * H, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture: target }, { buffer, bytesPerRow: 768 }, [W, H]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    return new Uint8Array(buffer.getMappedRange()).slice();
  };
  const camera = orbitCamera(sceneOrbit(scene.view));
  const basis = await shot(camera);
  // The orbit camera's projection: tan of half the view along the longer side is fovScale. Matrix
  // cameras sample pixel centers, the basis camera pixel corners: shift by half a pixel to compare.
  const tanX = camera.fovScale, tanY = (camera.fovScale * H) / W;
  const near = 1000; // past the basis camera's 10-cell start
  const viewProjection = mul(translate(1 / W, 1 / H), mul(perspective(tanX, tanY, near, 1e6), viewOf(camera)));
  const matrix = await shot({ inverseViewProjection: invert(viewProjection), sunDirection: camera.sunDirection });
  let worst = 0, total = 0;
  for (let i = 0; i < basis.length; i++) {
    worst = Math.max(worst, Math.abs(basis[i] - matrix[i]));
    total += Math.abs(basis[i] - matrix[i]);
  }
  assert.ok(total / basis.length < 0.5 && worst <= 16, `an equivalent perspective matrix renders the same image (mean ${total / basis.length}, worst ${worst})`);

  const ortho = await shot({ inverseViewProjection: invert(mul(orthographic(8000, 4500, 1, 1e5), viewOf(camera))), sunDirection: camera.sunDirection });
  let lit = 0, changed = 0;
  for (let i = 3; i < ortho.length; i += 4) lit += ortho[i] > 0 ? 1 : 0;
  for (let i = 0; i < ortho.length; i++) changed += ortho[i] !== basis[i] ? 1 : 0;
  assert.ok(lit > 500 && changed > 1000, `an orthographic view renders (${lit} pixels)`);
  assert.throws(() => renderer.render({ inverseViewProjection: [1, 0, 0], sunDirection: [0, -1, 0] }, scene.render, device.createTexture({ size: [4, 4], format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING })), (e) => e.code === "invalid_argument");
  renderer.destroy();
  sim.destroy();
});

test("composites with a host's depth, in HDR and premultiplied", async () => {
  const scene = dcgrid.describeScene("Open plume", 64, { grid: "uniform" });
  const sim = dcgrid.create(device, scene.desc);
  sim.applyScene("Open plume");
  const renderer = sim.createRenderer();
  await renderer.whenReady();
  for (let i = 0; i < 20; i++) sim.step();
  await sim.idle();
  const W = 160, H = 90;
  const basis = orbitCamera(sceneOrbit(scene.view));
  const near = 100, far = 1e5;
  const viewProjection = mul(perspective(basis.fovScale, (basis.fovScale * H) / W, near, far), viewOf(basis));
  const camera = { inverseViewProjection: invert(viewProjection), sunDirection: basis.sunDirection };
  const read = async (texture, bytesPerPixel) => {
    const row = Math.ceil((bytesPerPixel * W) / 256) * 256;
    const buffer = device.createBuffer({ size: row * H, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: row }, [W, H]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const bytes = new Uint8Array(buffer.getMappedRange()).slice();
    const out = new Uint8Array(bytesPerPixel * W * H);
    for (let y = 0; y < H; y++) out.set(bytes.subarray(y * row, y * row + bytesPerPixel * W), y * bytesPerPixel * W);
    return out;
  };
  const target = (format) => device.createTexture({ size: [W, H], format, usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
  // A depth buffer cleared to a value, as if the host drew a wall at that depth
  const depthAt = (value) => {
    const texture = device.createTexture({ size: [W, H], format: "depth32float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    const encoder = device.createCommandEncoder();
    encoder.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: texture.createView(), depthClearValue: value, depthLoadOp: "clear", depthStoreOp: "store" } }).end();
    device.queue.submit([encoder.finish()]);
    return texture;
  };
  const shot = async (settings, options = {}) => {
    const t = target("rgba8unorm");
    renderer.render(camera, { ...scene.render, ...settings }, t, options);
    return read(t, 4);
  };
  const plain = await shot({});
  const coverage = (px) => px.reduce((n, x, i) => n + (i % 4 === 3 && x > 0 ? 1 : 0), 0);
  assert.deepEqual(await shot({}, { depth: depthAt(1) }), plain, "a depth buffer at the far plane hides nothing");
  assert.equal(coverage(await shot({}, { depth: depthAt(0) })), 0, "one at the near plane hides everything");
  // A wall through the orbit's target: half the plume in front of it
  const z = sceneOrbit(scene.view).distance;
  const wall = await shot({ solids: false }, { depth: depthAt((far / (far - near)) * (1 - near / z)) });
  assert.ok(coverage(wall) > 0 && coverage(wall) < coverage(await shot({ solids: false })), "a wall in between hides what is behind it");

  // Depth output: clip depth of the first hit, 1 where nothing is hit
  const depthOut = target("r32float");
  renderer.render(camera, scene.render, target("rgba8unorm"), { depthOut });
  const depth = new Float32Array((await read(depthOut, 4)).buffer);
  const hits = depth.filter((d) => d < 1);
  assert.ok(hits.length > 1000 && hits.every((d) => d > 0) && depth.some((d) => d === 1), `depth written (${hits.length} hits)`);

  // HDR: a glow brighter than 1 survives in rgba16float
  const hdr = target("rgba16float");
  renderer.render(camera, { ...scene.render, solids: false, emissionField: "density", emissionOpacity: 1, emissionRamp: [[0, 0, 0, 0], [8, 4, 1, 0.001]] }, hdr);
  const halves = new Uint16Array((await read(hdr, 8)).buffer);
  const half = (h) => (h & 0x7c00) === 0x7c00 ? Infinity : (h >> 15 ? -1 : 1) * (h & 0x7c00 ? 2 ** (((h >> 10) & 31) - 15) * (1 + (h & 1023) / 1024) : 2 ** -14 * ((h & 1023) / 1024));
  let brightest = 0;
  for (let i = 0; i < halves.length; i += 4) brightest = Math.max(brightest, half(halves[i]));
  assert.ok(brightest > 1.5, `HDR keeps values above 1 (${brightest})`);

  const pre = await shot({ premultiplied: true });
  assert.ok(pre.every((x, i) => i % 4 === 3 || x <= pre[i - (i % 4) + 3] + 1), "premultiplied colors stay below alpha");
  assert.throws(() => renderer.render(basis, scene.render, target("rgba8unorm"), { depth: depthAt(1) }), (e) => e.code === "invalid_argument");
  renderer.destroy();
  sim.destroy();
});

test("renders two simulations into one image, nearest in front", async () => {
  const n = 17, ball = new Float32Array(n ** 3);
  for (let z = 0; z < n; z++)
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++) ball[(z * n + y) * n + x] = Math.hypot(x / (n - 1) - 0.5, y / (n - 1) - 0.5, z / (n - 1) - 0.5) < 0.3 ? 1 : 0;
  const make = async () => {
    const sim = dcgrid.create(device, { size: [32, 32, 32], cellSize: 1, grid: "uniform", dt: 0.1 });
    await sim.whenReady();
    await sim.setFields({ density: { size: [n, n, n], data: ball } });
    const renderer = sim.createRenderer();
    await renderer.whenReady();
    return { sim, renderer };
  };
  const a = await make(), b = await make();
  const W = 32, H = 32;
  const target = device.createTexture({ size: [W, H], format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
  const camera = { eye: [16, 16, -60], right: [1, 0, 0], up: [0, 1, 0], forward: [0, 0, 1], fovScale: 0.3, sunDirection: [0, 1, 0] };
  const base = { solids: false, ambient: 1 };
  const center = async (bz) => {
    dcgrid.renderMulti(
      [
        { renderer: a.renderer, settings: { ...base, smokeColor: [1, 0, 0] } },
        { renderer: b.renderer, settings: { ...base, smokeColor: [0, 0, 1], domainPosition: [0, 0, bz] } },
      ],
      camera,
      target,
    );
    const buffer = device.createBuffer({ size: 256 * H, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture: target }, { buffer, bytesPerRow: 256 }, [W, H]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const px = new Uint8Array(buffer.getMappedRange()).slice((H / 2) * 256 + 4 * (W / 2), (H / 2) * 256 + 4 * (W / 2) + 4);
    return px;
  };
  const front = await center(20), back = await center(-20);
  assert.ok(front[0] > front[2], `red in front (${front})`);
  assert.ok(back[2] > back[0], `blue in front (${back})`);
  // Debug views slice each domain
  const slices = async (channel) => {
    dcgrid.renderMulti(
      [
        { renderer: a.renderer, settings: { ...base, channel } },
        { renderer: b.renderer, settings: { ...base, channel, domainPosition: [40, 0, 0] } },
      ],
      { ...camera, eye: [36, 16, -90] },
      target,
    );
    const buffer = device.createBuffer({ size: 256 * H, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture: target }, { buffer, bytesPerRow: 256 }, [W, H]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const px = new Uint8Array(buffer.getMappedRange());
    // Opaque pixels in the left and the right half of the middle row
    let left = 0, right = 0;
    for (let x = 0; x < W; x++) if (px[(H / 2) * 256 + 4 * x + 3] === 255) x < W / 2 ? left++ : right++;
    return [left, right];
  };
  const [left, right] = await slices("fluidity");
  assert.ok(left > 2 && right > 2, `both domains' slices show (${left}, ${right})`);
  for (const x of [a, b]) {
    x.renderer.destroy();
    x.sim.destroy();
  }
});

test("renders a preset scene", async () => {
  const scene = dcgrid.describeScene(1, 64, { maxBlocks: 4000 });
  const sim = dcgrid.create(device, scene.desc);
  sim.applyScene(1);
  const renderer = sim.createRenderer();
  await renderer.whenReady();
  for (let i = 0; i < 10; i++) sim.step();
  const target = device.createTexture({ size: [160, 90], format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
  renderer.render(
    { eye: [5000, 3000, 25000], right: [1, 0, 0], up: [0, 1, 0], forward: [0, 0, -1], fovScale: 0.77, sunDirection: [0.3, -0.8, 0.5] },
    scene.render,
    target,
  );
  const buffer = device.createBuffer({ size: 768 * 90, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture: target }, { buffer, bytesPerRow: 768 }, [160, 90]);
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const px = new Uint8Array(buffer.getMappedRange());
  let lit = 0;
  for (let y = 0; y < 90; y++)
    for (let x = 0; x < 160; x++) {
      const i = y * 768 + 4 * x;
      lit += px[i] + px[i + 1] + px[i + 2] > 0 ? 1 : 0;
    }
  assert.ok(lit > 1000, `rendered pixels (${lit})`);
  renderer.destroy();
  sim.destroy();
});

