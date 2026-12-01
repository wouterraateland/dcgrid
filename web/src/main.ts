// The browser demo on the dcgrid package (js/): camera, input, the settings panel and the frame loop.
import { Pane, type BladeApi } from "tweakpane";
import * as EssentialsPlugin from "@tweakpane/plugin-essentials";
import type { ButtonGridApi } from "@tweakpane/plugin-essentials";
import { DCGrid, type Camera, type Criterion, type RenderChannel, type RenderSettings, type Renderer, type SceneInfo, type Simulation, type Vec3 } from "dcgrid";
import blitCode from "../../lib/shaders/blit.wgsl?raw";

type GridType = "adaptive" | "uniform";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const settings = {
  scene: 0,
  grid: "adaptive" as GridType,
  uniformRes: 128,
  dcgridRes: 256,
  dcgridBlocks: 40000,
  renderScale: 0.5,
  criterion: "vorticity" as Criterion,
  solids: true,
  // Step settings the panel changes (reset from the scene when it changes)
  dt: 3,
  wind: 0,
  emission: 0,
};

async function initDevice(): Promise<GPUDevice> {
  if (!navigator.gpu) throw new Error("WebGPU is not available in this browser.");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("No WebGPU adapter found.");
  const device = await adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
      // The adaptive grid binds 9 storage buffers (most adapters support 10 or more)
      maxStorageBuffersPerShaderStage: Math.min(10, adapter.limits.maxStorageBuffersPerShaderStage),
    },
  });
  device.lost.then((info) => console.error("WebGPU device lost:", info.message));
  device.addEventListener("uncapturederror", (e) => console.error((e as GPUUncapturedErrorEvent).error.message));
  return device;
}

// ------------------------------------------------------------------ camera

const camera = { target: [0, 0, 0] as Vec3, distance: 1, yaw: 0, pitch: 0 };

/** Frames the scene's domain like loadScene in the original main.cpp. */
function frameScene(view: SceneInfo["view"]) {
  const domain = view.shape.map((s) => s * 10000) as Vec3; // meters
  camera.target = [domain[0] / 2, domain[1] / 2, domain[2] / 2];
  camera.distance = (view.zoom * Math.max(domain[0], domain[1])) / Math.sin((50 * Math.PI) / 180);
  camera.yaw = view.yaw;
  camera.pitch = view.pitch;
}

// Directional light: pitch -2.5, yaw -2.1 (main.cpp), pointing towards the sun
const SUN_DIR: Vec3 = (() => {
  const p = -2.5,
    y = -2.1;
  return [-Math.cos(p) * Math.cos(y), -Math.sin(p), -Math.cos(p) * Math.sin(y)];
})();

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const normalize = (a: Vec3): Vec3 => {
  const l = Math.hypot(...a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};

function cameraState(): Camera {
  const cp = Math.cos(camera.pitch);
  const offset: Vec3 = [cp * Math.sin(camera.yaw), Math.sin(camera.pitch), cp * Math.cos(camera.yaw)];
  const eye = camera.target.map((t, i) => t + camera.distance * offset[i]) as Vec3;
  const forward = normalize(sub(camera.target, eye));
  const right = normalize(cross(forward, [0, 1, 0]));
  const up = cross(right, forward);
  return { eye, right, up, forward, sunDirection: SUN_DIR, fovScale: Math.sin((50 * Math.PI) / 180) };
}

// ------------------------------------------------------------------ app

async function main() {
  const [device, dcgrid] = await Promise.all([initDevice(), DCGrid.load()]);
  const canvas = $<HTMLCanvasElement>("canvas");
  const context = canvas.getContext("webgpu")!;
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: "opaque" });

  const render: RenderSettings = { ...dcgrid.defaults().render, shadowSamples: 32 };

  // Blit of the raymarched image over the background color
  const blitModule = device.createShaderModule({ code: blitCode });
  const blitPipeline = device.createRenderPipeline({
    layout: "auto",
    vertex: { module: blitModule, entryPoint: "vs" },
    fragment: { module: blitModule, entryPoint: "fs", targets: [{ format }] },
    primitive: { topology: "triangle-list" },
  });
  const sampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
  const backgroundBuffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

  let outTexture: GPUTexture | null = null;
  let blitBindGroup: GPUBindGroup;
  let rendered = false;

  function resize() {
    const dpr = Math.min(window.devicePixelRatio, 2);
    // Assigning the size clears the canvas, so only do it when it changes
    const cw = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const ch = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== cw) canvas.width = cw;
    if (canvas.height !== ch) canvas.height = ch;
    const w = Math.max(1, Math.floor(canvas.width * settings.renderScale));
    const h = Math.max(1, Math.floor(canvas.height * settings.renderScale));
    if (outTexture && outTexture.width === w && outTexture.height === h) return;
    outTexture?.destroy();
    outTexture = device.createTexture({
      size: [w, h],
      format: "rgba8unorm",
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    blitBindGroup = device.createBindGroup({
      layout: blitPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: outTexture.createView() },
        { binding: 1, resource: sampler },
        { binding: 2, resource: { buffer: backgroundBuffer } },
      ],
    });
    rendered = false;
    dirty = true;
  }

  // ---------------------------------------------------------------- simulation lifecycle

  let sim: Simulation | null = null;
  let renderer: Renderer | null = null;
  let paused = false;
  let iteration = 0;
  /** Steps submitted and not yet seen finished; the next step is recorded while one still runs. */
  let submitted = 0;
  let stepsPerSecond = 0;
  let lastStepEnd = 0;
  let dirty = true;

  const isWeather = (scene: number) => !!dcgrid.describeScene(scene, 64).desc.weather;

  function buildSimulation() {
    renderer?.destroy();
    sim?.destroy();
    renderer = sim = null;
    submitted = iteration = lastStepEnd = 0;
    rendered = false;
    dirty = true;
    try {
      const resolution = settings.grid === "uniform" ? settings.uniformRes : settings.dcgridRes;
      const scene = dcgrid.describeScene(settings.scene, resolution, {
        grid: settings.grid,
        maxBlocks: settings.dcgridBlocks,
        criterion: settings.criterion,
      });
      sim = dcgrid.create(device, scene.desc);
      applyScene();
      applyStepSettings();
      renderer = sim.createRenderer();
    } catch (e) {
      showError(e);
    }
  }

  /** Uploads the scene's solids and inflow maps (from the current step parameters). */
  function applyScene() {
    if (!sim) return;
    sim.applyScene(settings.scene);
    if (!settings.solids) sim.setSolids(null);
    dirty = true;
  }

  /** Copies the panel's step settings into the simulation (emission rebuilds the inflow maps). */
  function applyStepSettings() {
    if (!sim) return;
    const p = sim.getStepParams();
    let emissionChanged = false;
    for (const face of Object.values(p.faces)) {
      if (face.type !== "inflow") continue;
      const v = Math.hypot(...face.velocity);
      if (v > 0 && Math.abs(v - settings.emission) > 1e-3) {
        face.velocity = face.velocity.map((c) => (c * settings.emission) / v) as Vec3;
        emissionChanged = true;
      }
    }
    sim.setStepParams({ dt: settings.dt, criterion: settings.criterion, wind: [settings.wind, p.wind[1]], faces: p.faces });
    if (emissionChanged) applyScene();
  }

  function resetSimulation() {
    if (!sim) return;
    sim.reset().catch(showError);
    submitted = iteration = lastStepEnd = 0;
    dirty = true;
  }

  // ---------------------------------------------------------------- panel

  let hasInflow = false;
  const pane = new Pane({ container: $("pane"), title: "DCGrid", expanded: !matchMedia("(max-width: 600px)").matches });
  pane.registerPlugin(EssentialsPlugin);
  // Anything changed in the panel needs a new render; changes that rebuild the simulation also set it
  pane.on("change", () => (dirty = true));

  /** Set while the panel is refreshed from code, so refreshed values are not handled as edits. */
  let syncing = false;
  const syncPanel = () => {
    syncing = true;
    try {
      pane.refresh();
      syncVisibility();
    } finally {
      syncing = false;
    }
  };
  /** Wraps a change handler so it only runs for edits made in the panel. */
  const onEdit =
    <T>(handler: (value: T) => void) =>
    (ev: { value: T }) => {
      if (!syncing) handler(ev.value);
    };

  const transport = pane.addBlade({
    view: "buttongrid",
    size: [3, 1],
    cells: (x: number) => ({ title: ["Pause", "Step", "Reset"][x] }),
  }) as ButtonGridApi;
  const setPaused = (p: boolean) => {
    paused = p;
    transport.cell(0, 0)!.title = paused ? "Run" : "Pause";
  };
  transport.on("click", (ev) => {
    const [x] = ev.index;
    if (x === 0) setPaused(!paused);
    else if (x === 1) {
      setPaused(true);
      if (sim?.ready && submitted === 0) {
        sim.step();
        submitted++;
      }
    } else resetSimulation();
  });

  const sceneBinding = pane.addBinding(settings, "scene", {
    label: "Scene",
    options: Object.fromEntries(dcgrid.scenes.map((name, i) => [name, i])),
  });
  sceneBinding.on("change", onEdit((id: number) => selectScene(id)));

  const gridBinding = pane.addBinding(settings, "grid", {
    label: "Grid",
    options: { "DCGrid (adaptive)": "adaptive", Uniform: "uniform" },
  });
  gridBinding.on("change", onEdit(() => buildSimulation()));

  const criterionBinding = pane.addBinding(settings, "criterion", {
    label: "Adaptivity",
    options: { Vorticity: "vorticity", "Smoke density": "density", "Static (distance to focus)": "static" },
  });
  criterionBinding.on("change", onEdit(() => applyStepSettings()));

  // Stats, read by Tweakpane's monitors a few times per second
  const stats = { iteration: 0, stepsPerSecond: 0, rendersPerSecond: 0, info: "" };
  const statsFolder = pane.addFolder({ title: "Stats" });
  statsFolder.addBinding(stats, "iteration", { label: "Iteration", readonly: true, format: (v: number) => v.toFixed(0) });
  statsFolder.addBinding(stats, "stepsPerSecond", { label: "Steps/s", readonly: true, view: "graph", min: 0, max: 60 });
  statsFolder.addBinding(stats, "rendersPerSecond", { label: "Renders/s", readonly: true, format: (v: number) => v.toFixed(0) });
  // A multiline monitor has a fixed row count, so it is recreated when the number of lines changes
  let infoMonitor: BladeApi | null = null;
  let infoRows = 0;
  const setInfo = (lines: string[]) => {
    stats.info = lines.join("\n");
    if (lines.length === infoRows) return;
    infoMonitor?.dispose();
    infoRows = lines.length;
    infoMonitor = statsFolder.addBinding(stats, "info", { label: "Grid", readonly: true, multiline: true, rows: infoRows });
  };

  const general = pane.addFolder({ title: "General" });
  general.addBinding(settings, "solids", { label: "Solids" }).on("change", onEdit(() => applyScene()));
  const stepSetting = <K extends "dt" | "wind" | "emission">(key: K, label: string, max: number, unit: string, min = 0) => {
    const binding = general.addBinding(settings, key, { label, min, max, step: 1, format: (v: number) => `${v.toFixed(0)} ${unit}` });
    binding.on("change", onEdit(() => applyStepSettings()));
    return binding;
  };
  stepSetting("dt", "Timestep", 60, "s", 1);
  stepSetting("wind", "Wind", 20, "m/s");
  const emissionBinding = stepSetting("emission", "Emission", 500, "m/s");

  const gridSize = pane.addFolder({ title: "Grid size (rebuilds)", expanded: false });
  const sizeSetting = (key: "uniformRes" | "dcgridRes" | "dcgridBlocks", label: string, options: Record<string, number>) => {
    const binding = gridSize.addBinding(settings, key, { label, options });
    binding.on("change", onEdit(() => buildSimulation()));
    return binding;
  };
  const uniformResBinding = sizeSetting("uniformRes", "Resolution", { "64 × 128 × 64": 64, "128 × 256 × 128": 128, "192 × 384 × 192": 192 });
  const dcgridResBinding = sizeSetting("dcgridRes", "Finest level", { "128 × 256 × 128": 128, "256 × 512 × 256": 256, "512 × 1024 × 512": 512 });
  const blocksBinding = sizeSetting("dcgridBlocks", "Block budget", { "20,000 (1.3M cells)": 20000, "40,000 (2.6M cells)": 40000, "80,000 (5.1M cells)": 80000 });

  const rendering = pane.addFolder({ title: "Rendering" });
  // Same order as the 1–5 keys
  const CHANNELS: [RenderChannel, string][] = [
    ["fluid", "Default"],
    ["density", "Density"],
    ["velocity", "Velocity"],
    ["fluidity", "Fluidity"],
    ["cell_size", "Resolution"],
  ];
  /** Shadows only make sense on the default view, so switching views turns them on or off (as in the native app). */
  const setChannel = (channel: RenderChannel) => {
    render.channel = channel;
    render.shadows = channel === "fluid";
    syncPanel();
  };
  rendering
    .addBinding(render, "channel", {
      label: "View",
      options: Object.fromEntries(CHANNELS.map(([value, label], i) => [`${label} (${i + 1})`, value])),
    })
    .on("change", onEdit((c: RenderChannel) => setChannel(c)));
  rendering.addBinding(render, "solids", { label: "Solids" });
  rendering.addBinding(render, "shadows", { label: "Shadows" });
  rendering.addBinding(render, "precise", { label: "Trilinear" });
  rendering.addBinding(render, "antialiasing", { label: "AA", min: 1, max: 8, step: 1, format: (v: number) => `${v}×${v}` });
  rendering.addBinding(render, "shadowSamples", { label: "Shadow samples", min: 4, max: 100, step: 1 });
  rendering
    .addBinding(settings, "renderScale", { label: "Render scale", min: 0.25, max: 1, step: 0.05, format: (v: number) => `${Math.round(v * 100)}%` })
    .on("change", () => resize());

  // Tweakpane edits {r, g, b} objects in place; these read and write the render settings' arrays
  const colors = pane.addFolder({ title: "Colors", expanded: false });
  const COLORS = { backgroundColor: "Background", smokeColor: "Smoke", solidColor: "Solids", floorColor: "Floor" } as const;
  for (const [key, label] of Object.entries(COLORS) as [keyof typeof COLORS, string][]) {
    const channel = (i: number) => ({
      get: () => render[key][i],
      set: (v: number) => (render[key][i] = v),
      enumerable: true,
    });
    const rgb = Object.defineProperties({} as { r: number; g: number; b: number }, { r: channel(0), g: channel(1), b: channel(2) });
    colors.addBinding({ rgb }, "rgb", { label, color: { type: "float" } });
  }

  function syncVisibility() {
    const uniform = settings.grid === "uniform";
    // Weather scenes need DCGrid's terrain surface buffer
    gridBinding.disabled = isWeather(settings.scene);
    criterionBinding.hidden = uniform;
    uniformResBinding.hidden = !uniform;
    dcgridResBinding.hidden = blocksBinding.hidden = uniform;
    emissionBinding.hidden = !hasInflow;
  }

  function selectScene(id: number) {
    settings.scene = id;
    const scene = dcgrid.describeScene(id, 64);
    if (scene.desc.weather) settings.grid = "adaptive";
    settings.dt = scene.desc.dt;
    settings.wind = scene.desc.weather?.wind[0] ?? 0;
    const inflow = Object.values(scene.desc.faces).find((f) => f?.type === "inflow");
    hasInflow = !!inflow?.velocity;
    settings.emission = inflow?.velocity ? Math.hypot(...inflow.velocity) : 0;
    Object.assign(render, {
      solidColor: scene.render.solidColor,
      solidColorTop: scene.render.solidColorTop,
      solidColorHeight: scene.render.solidColorHeight,
      sunColor: scene.render.sunColor,
      ambientColor: scene.render.ambientColor,
    });
    syncPanel();
    frameScene(scene.view);
    buildSimulation();
  }

  // ---------------------------------------------------------------- keyboard

  const MOVE_KEYS = new Set(["KeyW", "KeyA", "KeyS", "KeyD"]);
  /** Physical keys held down (KeyboardEvent.code, so WASD keeps its position on other layouts). */
  const keys = new Set<string>();
  const isTyping = (t: EventTarget | null) =>
    t instanceof Element && !!t.closest('input:not([type="checkbox"]):not([type="radio"]), textarea, select, [contenteditable]');

  window.addEventListener("keydown", (e) => {
    // Leave browser shortcuts (⌘1, Ctrl+R, …) and typing in panel fields alone
    if (e.metaKey || e.ctrlKey || e.altKey || isTyping(e.target)) return;
    if (MOVE_KEYS.has(e.code)) {
      keys.add(e.code);
      return;
    }
    if (e.repeat) return;
    // Space and Enter on a focused button or summary already activate it
    if ((e.code === "Space" || e.code === "Enter") && e.target instanceof Element && e.target.closest("button, summary")) return;
    const digit = /^Digit([1-5])$/.exec(e.code);
    if (e.code === "Space") {
      e.preventDefault();
      setPaused(!paused);
    } else if (e.code === "KeyR" || e.code === "KeyH") resetSimulation();
    else if (e.code === "KeyN" && !isWeather(settings.scene)) {
      settings.grid = settings.grid === "adaptive" ? "uniform" : "adaptive";
      syncPanel();
      buildSimulation();
    } else if (e.code === "KeyT") {
      render.solids = !render.solids;
      syncPanel();
      dirty = true;
    } else if (digit) {
      setChannel(CHANNELS[Number(digit[1]) - 1][0]);
      dirty = true;
    }
  });
  window.addEventListener("keyup", (e) => keys.delete(e.code));
  window.addEventListener("blur", () => keys.clear());

  /** Moves the camera with the held WASD keys; returns whether it moved. */
  function moveCamera(dtSec: number) {
    if (keys.size === 0) return false;
    const cam = cameraState();
    const speed = camera.distance * 0.6 * dtSec;
    const flat = normalize([cam.forward[0], 0, cam.forward[2]]);
    if (keys.has("KeyW")) moveTarget(flat, speed);
    if (keys.has("KeyS")) moveTarget(flat, -speed);
    if (keys.has("KeyD")) moveTarget(cam.right, speed);
    if (keys.has("KeyA")) moveTarget(cam.right, -speed);
    return true;
  }

  // ---------------------------------------------------------------- pointer

  const moveTarget = (dir: Vec3, s: number) => dir.forEach((c, i) => (camera.target[i] += c * s));
  const zoom = (factor: number) => {
    camera.distance = Math.max(1000, Math.min(200000, camera.distance * factor));
    dirty = true;
  };
  /** Moves the target with the image, so the point under the cursor stays under it. */
  const pan = (dx: number, dy: number) => {
    const cam = cameraState();
    const metersPerPixel = (2 * camera.distance * cam.fovScale) / Math.max(canvas.clientWidth, canvas.clientHeight);
    moveTarget(cam.right, -dx * metersPerPixel);
    moveTarget(cam.up, dy * metersPerPixel);
    dirty = true;
  };
  const orbit = (dx: number, dy: number) => {
    camera.yaw -= dx * 0.005;
    camera.pitch = Math.max(-1.5, Math.min(1.5, camera.pitch + dy * 0.005));
    dirty = true;
  };

  /** Active pointers on the canvas: one orbits (or pans with the right button or Shift), two pinch and pan. */
  const pointers = new Map<number, { x: number; y: number }>();
  const pinchState = () => {
    const [a, b] = [...pointers.values()];
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, d: Math.hypot(a.x - b.x, a.y - b.y) };
  };
  canvas.addEventListener("pointerdown", (e) => {
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    const last = pointers.get(e.pointerId);
    if (!last) return;
    if (pointers.size === 2) {
      const before = pinchState();
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      const after = pinchState();
      if (after.d > 0) zoom(before.d / after.d);
      pan(after.x - before.x, after.y - before.y);
      return;
    }
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pointers.size !== 1) return;
    const dx = e.clientX - last.x;
    const dy = e.clientY - last.y;
    if (e.buttons & 2 || e.shiftKey) pan(dx, dy);
    else orbit(dx, dy);
  });
  const release = (e: PointerEvent) => pointers.delete(e.pointerId);
  canvas.addEventListener("pointerup", release);
  canvas.addEventListener("pointercancel", release);
  canvas.addEventListener("lostpointercapture", release);
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      // Firefox reports mouse wheels in lines
      const pixels = e.deltaY * (e.deltaMode === WheelEvent.DOM_DELTA_LINE ? 16 : e.deltaMode === WheelEvent.DOM_DELTA_PAGE ? canvas.clientHeight : 1);
      zoom(Math.exp(pixels * 0.001));
    },
    { passive: false },
  );

  // ---------------------------------------------------------------- loop

  let renderFps = 0;
  let lastRender = 0;
  let lastFrame = performance.now();
  let debugSuspended = false;

  function frame(now: number) {
    const dtSec = Math.min(0.1, (now - lastFrame) / 1000);
    lastFrame = now;
    if (moveCamera(dtSec)) dirty = true;
    resize();

    try {
      sim?.poll();
      const error = sim?.error;
      if (error) {
        showError(error);
        renderer?.destroy();
        sim?.destroy();
        renderer = sim = null;
      }
      if (sim?.ready && !debugSuspended) {
        for (const inFlight = sim.stepsInFlight; submitted > inFlight; submitted--) {
          iteration++;
          dirty = true;
          if (lastStepEnd) stepsPerSecond = stepsPerSecond * 0.9 + (1000 / Math.max(1, now - lastStepEnd)) * 0.1;
          lastStepEnd = now;
        }
        // Keep a second step queued so the GPU does not idle while the next one is recorded
        if (!paused && submitted < 2) {
          sim.step();
          submitted++;
        }
        // Only raymarch when something changed, and keep at most one raymarch in flight so the queue
        // never backs up behind rendering
        if (dirty && renderer?.ready && !renderer.busy) {
          dirty = false;
          renderer.render(cameraState(), render, outTexture!);
          rendered = true;
          renderFps = renderFps * 0.9 + (1000 / Math.max(1, now - lastRender)) * 0.1;
          lastRender = now;
        }
      }
    } catch (e) {
      showError(e);
    }

    device.queue.writeBuffer(backgroundBuffer, 0, new Float32Array([...render.backgroundColor, 1]));
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: context.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 1] }],
    });
    if (rendered) {
      pass.setPipeline(blitPipeline);
      pass.setBindGroup(0, blitBindGroup);
      pass.draw(3);
    }
    pass.end();
    device.queue.submit([encoder.finish()]);

    updateStats();
    requestAnimationFrame(frame);
  }

  function updateStats() {
    if (!sim || !sim.ready || !renderer?.ready) {
      setInfo([sim ? "Building simulation…" : "No simulation"]);
      return;
    }
    const s = sim.stats();
    stats.iteration = iteration;
    stats.stepsPerSecond = paused ? 0 : stepsPerSecond;
    stats.rendersPerSecond = renderFps;
    const lines: string[] = [];
    if (s.grid === "uniform") {
      lines.push(`Cells: ${s.size.join("×")}`, `= ${(s.cells / 1e6).toFixed(2)}M`, `Multigrid levels: ${s.levels}`);
    } else {
      lines.push(
        `Finest: ${s.size.join("×")}`,
        `Blocks: ${s.blocks} (${(s.cells / 1e6).toFixed(2)}M)`,
        `Moved/refined: ${s.moved} / ${s.refined}`,
        ...s.levelBlocks.map((b, l) => `L${l} (${1 << l}×): ${b} / ${s.levelMaxBlocks[l]}`),
      );
    }
    setInfo(lines);
  }

  if (import.meta.env.DEV) {
    // Debug hook for profiling from the console
    Object.assign(window, {
      __dcgrid: {
        device,
        dcgrid,
        render,
        settings,
        camera,
        get sim() {
          return sim;
        },
        get renderer() {
          return renderer;
        },
        setPaused,
        /** Re-renders after changing render or camera settings from the console. */
        invalidate: () => (dirty = true),
        suspend: (v: boolean) => (debugSuspended = v),
      },
    });
  }

  selectScene(settings.scene);
  requestAnimationFrame(frame);
}

function showError(e: unknown) {
  console.error(e);
  const el = $("error");
  el.hidden = false;
  el.textContent = e instanceof Error ? e.message : String(e);
}

main().catch(showError);
