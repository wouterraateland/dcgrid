// Scenes that show what the dcgrid package can do beyond a preset scene: glowing fields and lights,
// several placed simulations in one image, initial conditions, and checkpoints. Every scene draws
// into a texture (dcgrid.renderMulti for several simulations) that is copied into the canvas.
import { DCGrid } from "dcgrid";

import { SCENES, type Running } from "./scenes";

const device = await DCGrid.requestDevice();
const dcgrid = await DCGrid.load();

const canvas = document.querySelector("canvas")!;
const context = canvas.getContext("webgpu")!;
// rgba8unorm like the render target, so a copy moves the image; premultiplied over the page's background
context.configure({ device, format: "rgba8unorm", usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT, alphaMode: "premultiplied" });

const $ = (id: string) => document.getElementById(id)!;
let target = null as GPUTexture | null;
/** Raymarched at this fraction of the device pixels. */
const SCALE = 0.6;

function resize() {
  const w = Math.max(1, Math.round(canvas.clientWidth * devicePixelRatio * SCALE));
  const h = Math.max(1, Math.round(canvas.clientHeight * devicePixelRatio * SCALE));
  if (target && target.width === w && target.height === h) return;
  canvas.width = w;
  canvas.height = h;
  target?.destroy();
  target = device.createTexture({ size: [w, h], format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
}

let running = null as Running | null;
let starting = 0;

async function select(id: string) {
  const scene = SCENES.find((s) => s.id === id) ?? SCENES[0];
  location.hash = scene.id;
  for (const b of Array.from($("scenes").children)) b.setAttribute("aria-pressed", String(b.getAttribute("data-id") === scene.id));
  $("title").textContent = scene.title;
  $("text").textContent = scene.text;
  $("actions").replaceChildren();
  $("status").textContent = "Starting…";
  const token = ++starting;
  running?.destroy();
  running = null;
  const next = await scene.start(dcgrid, device);
  if (token !== starting) return next.destroy();
  running = next;
  for (const a of next.actions ?? []) {
    const b = document.createElement("button");
    b.textContent = a.label;
    b.onclick = () => void a.run();
    $("actions").append(b);
  }
}

for (const s of SCENES) {
  const b = document.createElement("button");
  b.textContent = s.title;
  b.dataset.id = s.id;
  b.onclick = () => void select(s.id);
  $("scenes").append(b);
}
void select(location.hash.slice(1));

const t0 = performance.now();
let shown: Running | null = null;
for (;;) {
  await new Promise(requestAnimationFrame);
  resize();
  if (!running || !target) {
    // Clear the last scene's image while the next one starts
    if (shown) {
      const encoder = device.createCommandEncoder();
      encoder.beginRenderPass({ colorAttachments: [{ view: context.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store" }] }).end();
      device.queue.submit([encoder.finish()]);
      shown = null;
    }
    continue;
  }
  try {
    const { layers, camera } = running.frame((performance.now() - t0) / 1000);
    $("status").textContent = running.status?.() ?? "";
    // Skip a frame while a simulation is resetting or a render is still running
    if (layers.some((l) => l.renderer.busy || !l.renderer.ready || !l.renderer.simulation.ready)) continue;
    // Several simulations go through renderMulti; one through its renderer (which also draws the debug views)
    if (layers.length > 1) dcgrid.renderMulti(layers, camera, target);
    else layers[0].renderer.render(camera, layers[0].settings, target);
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToTexture({ texture: target }, { texture: context.getCurrentTexture() }, [target.width, target.height]);
    device.queue.submit([encoder.finish()]);
    shown = running;
  } catch (e) {
    $("status").textContent = String(e);
  }
}
