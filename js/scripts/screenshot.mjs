// Renders docs/images/clouds-over-mountains.png (the npm README image) on Dawn for Node: the clouds scene
// in the default view cross-fading into the resolution view (cell size as checkerboards). Needs a GPU
// and a build of the package:
//   node scripts/screenshot.mjs ../docs/images/clouds-over-mountains.png [steps] [resolution]
import { deflateSync, crc32 } from "node:zlib";
import { writeFileSync } from "node:fs";
import { create, globals } from "webgpu";
import { DCGrid, orbitCamera, sceneOrbit } from "../dist/index.js";

const [out, steps = "300", res = "256"] = process.argv.slice(2);
Object.assign(globalThis, globals);
const gpu = (globalThis.keep = create([]));
const device = await DCGrid.requestDevice(await gpu.requestAdapter());
const dcgrid = await DCGrid.load();
const NAME = "Clouds over mountains";
const scene = dcgrid.describeScene(NAME, Number(res), { maxBlocks: 40000 });
const sim = dcgrid.create(device, scene.desc);
sim.applyScene(NAME);
const renderer = sim.createRenderer();
await renderer.whenReady();
for (let i = 0; i < Number(steps); i++) {
  while (sim.stepsInFlight >= 2) { sim.poll(); await new Promise((r) => setTimeout(r, 1)); }
  sim.step();
  if (i % 50 === 0) console.log("step", i);
}
await sim.idle();

const W = 1600, H = 800;
const orbit = sceneOrbit(scene.view); orbit.distance *= 0.8; const camera = orbitCamera(orbit);
async function shot(settings) {
  const target = device.createTexture({ size: [W, H], format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
  for (;;) { sim.poll(); if (!renderer.busy) break; await new Promise((r) => setTimeout(r, 1)); }
  renderer.render(camera, { ...scene.render, antialiasing: 3, shadowSamples: 64, ...settings }, target);
  const buffer = device.createBuffer({ size: W * H * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: target }, { buffer, bytesPerRow: W * 4 }, [W, H]);
  device.queue.submit([enc.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const px = new Uint8Array(buffer.getMappedRange()).slice();
  buffer.unmap();
  // Over the background color, as a canvas would show it
  const bg = (settings.backgroundColor ?? scene.render.backgroundColor).map((c) => c * 255);
  for (let i = 0; i < px.length; i += 4) {
    const a = px[i + 3] / 255;
    for (let c = 0; c < 3; c++) px[i + c] = Math.round(px[i + c] * a + bg[c] * (1 - a));
    px[i + 3] = 255;
  }
  return px;
}
const left = await shot({ channel: "fluid", shadows: true });
const right = await shot({ channel: "cell_size", shadows: false });

// The render on the left, the resolution view on the right, blended across the middle third
const FW = W;
const raw = Buffer.alloc((FW * 3 + 1) * H);
const fade = (x) => {
  const t = Math.min(1, Math.max(0, (x / (W - 1) - 1 / 3) * 3));
  return t * t * (3 - 2 * t);
};
for (let y = 0; y < H; y++) {
  const row = y * (FW * 3 + 1);
  raw[row] = 0;
  for (let x = 0; x < W; x++) {
    const t = fade(x), i = (y * W + x) * 4;
    for (let c = 0; c < 3; c++) raw[row + 1 + 3 * x + c] = Math.round(left[i + c] * (1 - t) + right[i + c] * t);
  }
}
const chunk = (type, data) => {
  const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
  const td = Buffer.concat([Buffer.from(type), data]);
  const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(td) >>> 0);
  return Buffer.concat([len, td, crc]);
};
const ihdr = Buffer.alloc(13);
ihdr.writeUInt32BE(FW, 0); ihdr.writeUInt32BE(H, 4); ihdr[8] = 8; ihdr[9] = 2;
writeFileSync(out, Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", ihdr), chunk("IDAT", deflateSync(raw, { level: 9 })), chunk("IEND", Buffer.alloc(0))]));
console.log("wrote", out, sim.stats().blocks, "blocks");
renderer.destroy(); sim.destroy();
