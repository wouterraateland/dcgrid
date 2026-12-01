// Renders a thumbnail of every scene in the demo's menu into public/thumbnails/<slug>.png, on Dawn for
// Node (the `webgpu` package): each preset or showcase scene runs for a while, then one frame is
// drawn from its starting camera. Run after building the package (../js) when scenes change:
//
//   node scripts/thumbnails.ts [slug ...]
import { writeFileSync } from "node:fs";
import { deflateSync, crc32 } from "node:zlib";
import { create, globals } from "webgpu";
import { DCGrid, orbitCamera, sceneOrbit, type Camera, type RenderLayer } from "dcgrid";
import { catalog } from "../src/catalog.ts";

Object.assign(globalThis, globals);
// Dawn for Node frees its instance when it is garbage collected, even while a device still uses it
const gpu = ((globalThis as Record<string, unknown>).dcgridGpu = create([]));
const adapter = await gpu.requestAdapter();
if (!adapter) throw new Error("No WebGPU adapter");
const device = await DCGrid.requestDevice(adapter);
const dcgrid = await DCGrid.load();

const W = 320, H = 200;
/** Steps before the picture, per preset (the default is 150). */
const PRESET_STEPS: Record<string, number> = { "wildfire": 400, "clouds-over-mountains": 400 };
/** Frames before the picture, per showcase scene (the default is 240). */
const SHOWCASE_FRAMES: Record<string, number> = { "smoke-through-a-knot": 700, "spinning-propeller": 1400, "smoke-ring": 90 };

const target = device.createTexture({ size: [W, H], format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
const tick = () => new Promise((resolve) => setTimeout(resolve, 1));

/** The render over black, as RGB rows. */
async function draw(layers: RenderLayer[], camera: Camera): Promise<Uint8Array> {
  if (layers.length > 1) dcgrid.renderMulti(layers, camera, target);
  else layers[0].renderer.render(camera, layers[0].settings, target);
  const buffer = device.createBuffer({ size: 4 * W * H, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture: target }, { buffer, bytesPerRow: 4 * W }, [W, H]);
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const rgba = new Uint8Array(buffer.getMappedRange());
  const rgb = new Uint8Array(3 * W * H);
  for (let i = 0; i < W * H; i++) for (let c = 0; c < 3; c++) rgb[3 * i + c] = Math.round((rgba[4 * i + c] * rgba[4 * i + 3]) / 255);
  buffer.unmap();
  buffer.destroy();
  return rgb;
}

/** An 8-bit RGB PNG. */
function png(rgb: Uint8Array): Buffer {
  const raw = Buffer.alloc((3 * W + 1) * H);
  for (let y = 0; y < H; y++) Buffer.from(rgb.buffer, 3 * W * y, 3 * W).copy(raw, (3 * W + 1) * y + 1);
  const chunk = (type: string, data: Buffer) => {
    const length = Buffer.alloc(4);
    length.writeUInt32BE(data.length);
    const body = Buffer.concat([Buffer.from(type, "ascii"), data]);
    const crc = Buffer.alloc(4);
    crc.writeUInt32BE(crc32(body));
    return Buffer.concat([length, body, crc]);
  };
  const header = Buffer.alloc(13);
  header.writeUInt32BE(W, 0);
  header.writeUInt32BE(H, 4);
  header.set([8, 2, 0, 0, 0], 8);
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk("IHDR", header),
    chunk("IDAT", deflateSync(raw, { level: 9 })),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

const only = process.argv.slice(2);
for (const entry of catalog(dcgrid.scenes)) {
  if (only.length && !only.includes(entry.slug)) continue;
  const t0 = performance.now();
  let rgb: Uint8Array;
  if (entry.showcase) {
    const running = await entry.showcase.start(dcgrid, device);
    let layers: RenderLayer[] = [];
    const frames = SHOWCASE_FRAMES[entry.slug] ?? 240;
    for (let i = 0; i < frames; i++) {
      layers = running.frame(i / 60, true);
      // One step per frame, as a browser at 60 frames a second would keep up with
      await Promise.all(layers.map((l) => l.renderer.simulation.idle()));
      await tick();
    }
    for (const l of layers) await l.renderer.simulation.idle();
    rgb = await draw(running.frame(frames / 60, false), orbitCamera(running.orbit, { fov: running.fov, sunDirection: running.sun }));
    running.destroy();
  } else {
    // As the demo shows it, at a smaller finest level
    const scene = dcgrid.describeScene(entry.preset!, 128, { grid: "adaptive", maxBlocks: 20000 });
    const sim = dcgrid.create(device, scene.desc);
    await sim.whenReady();
    sim.applyScene(entry.preset!);
    const renderer = sim.createRenderer();
    await renderer.whenReady();
    const steps = PRESET_STEPS[entry.slug] ?? 150;
    for (let i = 0; i < steps; i++) {
      sim.step();
      if (i % 2 === 1) await sim.idle();
    }
    await sim.idle();
    const settings = { ...dcgrid.defaults().render, ...scene.render, shadowSamples: 32 };
    rgb = await draw([{ renderer, settings }], orbitCamera(sceneOrbit(scene.view)));
    renderer.destroy();
    sim.destroy();
  }
  writeFileSync(new URL(`../public/thumbnails/${entry.slug}.png`, import.meta.url), png(rgb));
  console.log(`${entry.slug}: ${Math.round(performance.now() - t0)} ms`);
}
process.exit(0);
