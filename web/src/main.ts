// The browser demo on the dcgrid package (js/): the scene menu, camera, input, the settings panel, the
// frame loop and the settings in the URL. Preset scenes run here with the panel's settings; showcase
// scenes (showcase.ts) run their own simulations, with the demo's camera and transport.
import { Pane, type BladeApi } from "tweakpane";
import * as EssentialsPlugin from "@tweakpane/plugin-essentials";
import type { ButtonGridApi } from "@tweakpane/plugin-essentials";
import { DCGrid, DCGridError, orbitCamera, sceneOrbit, type Criterion, type Limits, type Orbit, type RenderChannel, type RenderSettings, type Renderer, type Simulation, type Vec3 } from "dcgrid";
import wasmUrl from "dcgrid/dcgrid.wasm?url";
import { catalog, thumbnailUrl, type CatalogEntry } from "./catalog.ts";
import type { Param, Running, ShowcaseScene } from "./showcase.ts";
import { DeviceLostError, DownloadError, Loading, setEnvironment, showError as showErrorDialog } from "./status.ts";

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

const camera: Orbit = { target: [0, 0, 0], distance: 1, yaw: 0, pitch: 0 };

const normalize = (a: Vec3): Vec3 => {
  const l = Math.hypot(...a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};

// ------------------------------------------------------------------ startup

const loading = new Loading();
/** Errors before the first frame end the start; later ones leave the demo running where they can. */
let started = false;

function showError(e: unknown) {
  if (!started) loading.fail();
  showErrorDialog(e, { phase: started ? "run" : "start", smaller: smallerGrid() });
}

/** Reloads with the smallest grid sizes (the GPU may have run out of memory), or undefined if they are in use. */
function smallerGrid(): (() => void) | undefined {
  const SMALLEST = { uniformRes: "64", dcgridRes: "128", dcgridBlocks: "20000" };
  const params = new URLSearchParams(location.hash.slice(1));
  if (Object.entries(SMALLEST).every(([k, v]) => params.get(k) === v)) return undefined;
  return () => {
    for (const [k, v] of Object.entries(SMALLEST)) params.set(k, v);
    location.hash = params.toString();
    location.reload();
  };
}

/** Downloads dcgrid.wasm, reporting progress to the loading screen. */
async function downloadWasm(): Promise<ArrayBuffer> {
  let response: Response;
  try {
    response = await fetch(wasmUrl);
  } catch (e) {
    throw new DownloadError(`Could not download ${wasmUrl}: ${e instanceof Error ? e.message : e}`);
  }
  if (!response.ok) throw new DownloadError(`Downloading ${wasmUrl} failed: HTTP ${response.status}`);
  // Content-Length counts compressed bytes, the stream yields decompressed ones
  const encoding = response.headers.get("content-encoding");
  const total = encoding && encoding !== "identity" ? 0 : Number(response.headers.get("content-length")) || 0;
  if (!response.body) return response.arrayBuffer();
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    loading.downloaded(received, total);
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const c of chunks) {
    bytes.set(c, offset);
    offset += c.byteLength;
  }
  return bytes.buffer;
}

/** The adapter's description, for error reports. */
let adapterInfo: GPUAdapterInfo | null = null;

async function requestDevice(): Promise<GPUDevice> {
  if (!navigator.gpu) throw new DCGridError("WebGPU is not available", "unsupported");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new DCGridError("No WebGPU adapter found", "unsupported");
  adapterInfo = adapter.info ?? null;
  return DCGrid.requestDevice(adapter);
}

// ------------------------------------------------------------------ app

async function main() {
  loading.start("download");
  const devicePromise = requestDevice();
  // Reported when the download has failed first
  devicePromise.catch(() => {});
  const dcgrid = await DCGrid.load({ wasm: await downloadWasm() });
  loading.start("gpu");
  const device = await devicePromise;
  loading.start("build");
  device.lost.then((info) => {
    if (info.reason !== "destroyed") showError(new DeviceLostError(`WebGPU device lost: ${info.message || "no reason given"}`));
  });
  device.addEventListener("uncapturederror", (e) => console.error((e as GPUUncapturedErrorEvent).error.message));
  setEnvironment(() => {
    const L = device.limits;
    const info = adapterInfo;
    return [
      `GPU: ${info ? [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(" / ") || "(not disclosed)" : "(unknown)"}`,
      `Limits: maxBufferSize ${L.maxBufferSize}, maxStorageBufferBindingSize ${L.maxStorageBufferBindingSize}, maxStorageBuffersPerShaderStage ${L.maxStorageBuffersPerShaderStage}`,
      `Settings: scene ${current.title}, ${settings.grid} grid, ` +
        (settings.grid === "uniform" ? `resolution ${settings.uniformRes}` : `finest level ${settings.dcgridRes}, ${settings.dcgridBlocks} blocks`),
      `Startup: ${Math.round(performance.now())} ms after page load`,
    ];
  });
  const canvas = $<HTMLCanvasElement>("canvas");
  const context = canvas.getContext("webgpu")!;
  context.configure({ device, format: navigator.gpu.getPreferredCanvasFormat(), alphaMode: "opaque" });

  const render: RenderSettings = { ...dcgrid.defaults().render, shadowSamples: 32 };

  /** Sizes the canvas to its element; the canvas keeps the last render until the next one. */
  function resize() {
    const dpr = Math.min(window.devicePixelRatio, 2);
    // Assigning the size clears the canvas, so only do it when it changes
    const cw = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const ch = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width === cw && canvas.height === ch) return;
    canvas.width = cw;
    canvas.height = ch;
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
  /** Inflow directions of the current scene, which the emission speed scales. */
  let inflowDirections: Partial<Record<string, Vec3>> = {};

  const isWeather = (scene: number) => !!dcgrid.describeScene(scene, 64).desc.weather;

  // ---------------------------------------------------------------- scenes

  const entries = catalog(dcgrid.scenes);
  let current: CatalogEntry = entries[0];
  /** The running showcase scene (null while it starts), with the scene it belongs to. */
  let showcase: { scene: ShowcaseScene; running: Running | null } | null = null;
  let showcaseToken = 0;
  /** A step requested while paused (the Step button) for a showcase scene. */
  let stepOnce = false;
  /** The camera distance a scene starts at; zoom stays within a range around it. */
  let zoomBase = 20000;

  const menu = $("scene-menu");
  const menuButton = $("scene-button");
  const setMenuOpen = (open: boolean) => {
    menu.hidden = !open;
    menuButton.setAttribute("aria-expanded", String(open));
    if (open) menu.querySelector<HTMLElement>('[aria-current="true"]')?.focus();
  };
  menuButton.addEventListener("click", () => setMenuOpen(menu.hidden));
  document.addEventListener("pointerdown", (e) => {
    if (!menu.hidden && e.target instanceof Node && !$("nav").contains(e.target)) setMenuOpen(false);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !menu.hidden) {
      setMenuOpen(false);
      menuButton.focus();
    }
  });
  for (const [group, list] of [
    ["Presets", entries.filter((e) => e.preset !== undefined)],
    ["Showcase", entries.filter((e) => e.showcase)],
  ] as const) {
    const heading = document.createElement("div");
    heading.className = "scene-group";
    heading.textContent = group;
    const grid = document.createElement("div");
    grid.className = "scene-grid";
    for (const entry of list) {
      const card = document.createElement("button");
      card.className = "scene-card";
      card.dataset.slug = entry.slug;
      card.title = entry.text;
      const img = document.createElement("img");
      img.src = thumbnailUrl(entry);
      img.alt = "";
      img.loading = "lazy";
      const name = document.createElement("span");
      name.textContent = entry.title;
      card.append(img, name);
      card.addEventListener("click", () => {
        setMenuOpen(false);
        selectEntry(entry);
        scheduleUrlUpdate();
      });
      grid.append(card);
    }
    menu.append(heading, grid);
  }

  /** Shows an entry in the menu button and the info box. */
  function showEntry(entry: CatalogEntry) {
    current = entry;
    $<HTMLImageElement>("scene-thumb").src = thumbnailUrl(entry);
    $("scene-title").textContent = entry.title;
    $("scene-text").textContent = entry.text;
    $("scene-actions").replaceChildren();
    $("scene-status").textContent = "";
    for (const card of menu.querySelectorAll<HTMLElement>(".scene-card"))
      card.setAttribute("aria-current", String(card.dataset.slug === entry.slug));
  }

  /**
   * Build progress of the current scene (null when built): in the scene box, and on the loading
   * screen while the demo starts.
   */
  let progressShown: string | null = null;
  function setProgress(fraction: number | null, label = "") {
    const box = $("scene-progress");
    box.hidden = fraction === null;
    const key = fraction === null ? null : `${fraction.toFixed(3)} ${label}`;
    if (key === progressShown) return;
    progressShown = key;
    if (fraction === null) return;
    box.style.setProperty("--progress", String(fraction));
    $("scene-progress-label").textContent = label;
    if (!started) loading.buildProgress(fraction, label);
  }

  function selectEntry(entry: CatalogEntry, params: Record<string, string> = {}) {
    showEntry(entry);
    if (entry.showcase) {
      startShowcase(entry.showcase, params);
      return;
    }
    stopShowcase();
    syncPanel();
    selectScene(entry.preset!);
  }

  function stopShowcase() {
    showcaseToken++;
    showcase?.running?.destroy();
    showcase = null;
  }

  /** Starts a showcase scene in place of the preset simulation; `params` may move its camera (from the URL). */
  function startShowcase(scene: ShowcaseScene, params: Record<string, string> = {}) {
    stopShowcase();
    renderer?.destroy();
    sim?.destroy();
    renderer = sim = null;
    limits = null;
    const token = showcaseToken;
    showcase = { scene, running: null };
    // Clear the last scene's image while this one builds
    const encoder = device.createCommandEncoder();
    encoder.beginRenderPass({ colorAttachments: [{ view: context.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 1] }] }).end();
    device.queue.submit([encoder.finish()]);
    iteration = stepsPerSecond = 0;
    showcaseSteps = { count: 0, at: 0 };
    setSceneParams(null);
    setProgress(0, "Compiling the simulation");
    syncPanel();
    scene
      .start(dcgrid, device, (done, total, label) => {
        if (token === showcaseToken) setProgress(done / total, label);
      })
      .then((running) => {
        if (token !== showcaseToken) return running.destroy();
        showcase = { scene, running };
        setProgress(null);
        Object.assign(camera, { ...running.orbit, target: [...running.orbit.target] as Vec3 });
        zoomBase = camera.distance;
        sceneDefaults = encodeState();
        applyEncoded(params, (key) => key === "camera");
        setSceneParams(running.params ?? null);
        syncPanel();
        dirty = true;
      })
      .catch(showError);
  }
  /** What the device and the current size allow. */
  let limits: Limits | null = null;

  function buildSimulation() {
    renderer?.destroy();
    sim?.destroy();
    renderer = sim = null;
    submitted = iteration = lastStepEnd = 0;
    dirty = true;
    try {
      const resolution = settings.grid === "uniform" ? settings.uniformRes : settings.dcgridRes;
      const scene = dcgrid.describeScene(settings.scene, resolution, {
        grid: settings.grid,
        maxBlocks: settings.dcgridBlocks,
        criterion: settings.criterion,
      });
      limits = dcgrid.queryLimits(device, scene.desc);
      sim = dcgrid.create(device, scene.desc);
      applyScene();
      applyStepSettings();
      renderer = sim.createRenderer();
    } catch (e) {
      showError(e);
    }
  }

  /** Uploads the scene's solids and inflow maps. */
  function applyScene() {
    if (!sim) return;
    sim.applyScene(settings.scene);
    if (!settings.solids) sim.setSolids(null);
    dirty = true;
  }

  /** Copies the panel's step settings into the simulation (the scene's inflow maps follow the emission). */
  function applyStepSettings() {
    if (!sim) return;
    const p = sim.getStepParams();
    for (const [name, face] of Object.entries(p.faces)) {
      const dir = inflowDirections[name];
      if (face.type === "inflow" && dir) face.velocity = dir.map((c) => c * settings.emission) as Vec3;
    }
    sim.setStepParams({ dt: settings.dt, criterion: settings.criterion, wind: [settings.wind, p.wind[1]], faces: p.faces });
  }

  function resetSimulation() {
    if (showcase) {
      showcase.running?.reset().catch(showError);
      return;
    }
    if (!sim) return;
    sim.reset().catch(showError);
    submitted = iteration = lastStepEnd = 0;
    dirty = true;
  }

  // ---------------------------------------------------------------- panel

  let hasInflow = false;
  const pane = new Pane({ container: $("pane"), title: "DCGrid", expanded: !matchMedia("(max-width: 600px)").matches });
  pane.registerPlugin(EssentialsPlugin);
  /** The stats monitors, whose updates also reach the pane's change event. */
  const monitors = new Set<unknown>();
  // Anything changed in the panel needs a new render; changes that rebuild the simulation also set it
  pane.on("change", (ev) => {
    if (monitors.has(ev.target)) return;
    dirty = true;
    scheduleUrlUpdate();
  });
  const cameraMoved = () => {
    dirty = true;
    scheduleUrlUpdate();
  };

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
      if (showcase) stepOnce = true;
      else if (sim?.ready && submitted === 0) {
        sim.step();
        submitted++;
      }
    } else resetSimulation();
  });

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
  monitors.add(statsFolder.addBinding(stats, "iteration", { label: "Iteration", readonly: true, format: (v: number) => v.toFixed(0) }));
  monitors.add(statsFolder.addBinding(stats, "stepsPerSecond", { label: "Steps/s", readonly: true, view: "graph", min: 0, max: 60 }));
  monitors.add(statsFolder.addBinding(stats, "rendersPerSecond", { label: "Renders/s", readonly: true, format: (v: number) => v.toFixed(0) }));
  // A multiline monitor has a fixed row count, so it is recreated when the number of lines changes
  let infoMonitor: BladeApi | null = null;
  let infoRows = 0;
  const setInfo = (lines: string[]) => {
    stats.info = lines.join("\n");
    if (lines.length === infoRows) return;
    if (infoMonitor) {
      monitors.delete(infoMonitor);
      infoMonitor.dispose();
    }
    infoRows = lines.length;
    infoMonitor = statsFolder.addBinding(stats, "info", { label: "Grid", readonly: true, multiline: true, rows: infoRows });
    monitors.add(infoMonitor);
  };

  // A showcase scene's own settings, rebuilt for each scene
  let sceneFolder: ReturnType<typeof pane.addFolder> | null = null;
  function setSceneParams(params: Param[] | null) {
    sceneFolder?.dispose();
    sceneFolder = null;
    if (!params?.length) return;
    sceneFolder = pane.addFolder({ title: "Scene settings", index: 2 });
    for (const param of params) {
      const target = { value: param.value };
      const digits = param.step && param.step < 1 ? Math.max(0, -Math.floor(Math.log10(param.step))) : 0;
      sceneFolder
        .addBinding(target, "value", {
          label: param.label,
          min: param.min,
          max: param.max,
          step: param.step,
          format: (v: number) => `${v.toFixed(digits)}${param.unit ? ` ${param.unit}` : ""}`,
        })
        .on("change", (ev) => {
          param.value = ev.value;
          param.apply(ev.value);
          dirty = true;
        });
    }
  }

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
  const viewBinding = rendering.addBinding(render, "channel", {
    label: "View",
    options: Object.fromEntries(CHANNELS.map(([value, label], i) => [`${label} (${i + 1})`, value])),
  });
  viewBinding.on("change", onEdit((c: RenderChannel) => setChannel(c)));
  const sliceAxis = rendering.addBinding(render, "sliceAxis", { label: "Slice axis", options: { x: "x", y: "y", z: "z" } });
  const slicePosition = rendering.addBinding(render, "slicePosition", { label: "Slice", min: 0, max: 1, step: 0.01 });
  /** Rendering settings of preset scenes only (the render scale applies to all). */
  const renderingPresetBindings: BladeApi[] = [
    viewBinding,
    rendering.addBinding(render, "solids", { label: "Solids" }),
    rendering.addBinding(render, "shadows", { label: "Shadows" }),
    rendering.addBinding(render, "precise", { label: "Trilinear" }),
    rendering.addBinding(render, "antialiasing", { label: "AA", min: 1, max: 8, step: 1, format: (v: number) => `${v}×${v}` }),
    rendering.addBinding(render, "shadowSamples", { label: "Shadow samples", min: 4, max: 100, step: 1 }),
    rendering.addBinding(render, "raymarchStep", { label: "Raymarch step", options: { "½ cell": 0, "1 cell": 1, "2 cells": 2 } }),
    rendering.addBinding(render, "sampleLightVolume", { label: "From light volume" }),
    rendering.addBinding(render, "lightResolution", { label: "Light volume", options: { "64³": 64, "128³": 0, "256³": 256, "512³": 512 } }),
  ];
  rendering
    .addBinding(settings, "renderScale", { label: "Render scale", min: 0.25, max: 1, step: 0.05, format: (v: number) => `${Math.round(v * 100)}%` });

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
    // Showcase scenes bring their own simulations and render settings
    // Showcase scenes take the rendering settings and views, not the grid, step and color ones
    const preset = !showcase;
    gridBinding.hidden = criterionBinding.hidden = !preset;
    general.hidden = gridSize.hidden = colors.hidden = !preset;
    sliceAxis.hidden = slicePosition.hidden = render.channel === "fluid";
    if (!preset) return;
    const uniform = settings.grid === "uniform";
    // Weather scenes need DCGrid's terrain surface buffer
    gridBinding.disabled = isWeather(settings.scene);
    criterionBinding.hidden = uniform;
    uniformResBinding.hidden = !uniform;
    dcgridResBinding.hidden = blocksBinding.hidden = uniform;
    emissionBinding.hidden = !hasInflow;
    sliceAxis.hidden = slicePosition.hidden = render.channel === "fluid";
  }

  function selectScene(id: number) {
    settings.scene = id;
    const scene = dcgrid.describeScene(id, 64);
    if (scene.desc.weather) settings.grid = "adaptive";
    settings.dt = scene.desc.dt;
    settings.wind = scene.desc.weather?.wind[0] ?? 0;
    inflowDirections = {};
    settings.emission = 0;
    for (const [name, face] of Object.entries(scene.desc.faces)) {
      const speed = face?.type === "inflow" && face.velocity ? Math.hypot(...face.velocity) : 0;
      if (speed === 0) continue;
      inflowDirections[name] = face!.velocity!.map((c) => c / speed) as Vec3;
      settings.emission = speed;
    }
    hasInflow = Object.keys(inflowDirections).length > 0;
    Object.assign(render, {
      solidColor: scene.render.solidColor,
      solidColorTop: scene.render.solidColorTop,
      solidColorHeight: scene.render.solidColorHeight,
      sunColor: scene.render.sunColor,
      ambientColor: scene.render.ambientColor,
    });
    syncPanel();
    Object.assign(camera, sceneOrbit(scene.view));
    zoomBase = camera.distance;
    sceneDefaults = encodeState();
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
    else if (e.code === "KeyN" && !showcase && !isWeather(settings.scene)) {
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
    const cam = orbitCamera(camera);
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
    camera.distance = Math.max(zoomBase / 20, Math.min(zoomBase * 10, camera.distance * factor));
    cameraMoved();
  };
  /** Moves the target with the image, so the point under the cursor stays under it. */
  const pan = (dx: number, dy: number) => {
    const cam = orbitCamera(camera);
    const metersPerPixel = (2 * camera.distance * cam.fovScale) / Math.max(canvas.clientWidth, canvas.clientHeight);
    moveTarget(cam.right, -dx * metersPerPixel);
    moveTarget(cam.up, dy * metersPerPixel);
    cameraMoved();
  };
  const orbit = (dx: number, dy: number) => {
    camera.yaw -= dx * 0.005;
    camera.pitch = Math.max(-1.5, Math.min(1.5, camera.pitch + dy * 0.005));
    cameraMoved();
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

  // ---------------------------------------------------------------- URL state

  // The hash holds the scene and every setting that differs from its default, so a view can be shared:
  // #scene=Open+plume&grid=uniform&render.channel=density&camera=…
  const CHANNEL_VALUES: string[] = CHANNELS.map(([c]) => c);
  const S = settings as unknown as Record<string, unknown>;
  const R = render as unknown as Record<string, unknown>;
  const STATE: Record<string, { obj: Record<string, unknown>; values?: string[]; scene?: boolean }> = {
    grid: { obj: S, values: ["adaptive", "uniform"] },
    criterion: { obj: S, values: ["vorticity", "density", "static"] },
    uniformRes: { obj: S },
    dcgridRes: { obj: S },
    dcgridBlocks: { obj: S },
    renderScale: { obj: S },
    solids: { obj: S },
    dt: { obj: S, scene: true },
    wind: { obj: S, scene: true },
    emission: { obj: S, scene: true },
    "render.channel": { obj: R, values: CHANNEL_VALUES },
    "render.solids": { obj: R },
    "render.shadows": { obj: R },
    "render.precise": { obj: R },
    "render.antialiasing": { obj: R },
    "render.shadowSamples": { obj: R },
    "render.raymarchStep": { obj: R },
    "render.sampleLightVolume": { obj: R },
    "render.backgroundColor": { obj: R },
    "render.smokeColor": { obj: R },
    "render.solidColor": { obj: R, scene: true },
    "render.floorColor": { obj: R },
  };
  const field = (key: string) => key.replace(/^render\./, "");

  const toHex = (c: Vec3) => c.map((x) => Math.round(Math.max(0, Math.min(1, x)) * 255).toString(16).padStart(2, "0")).join("");
  const round = (v: number, digits: number) => String(Number(v.toFixed(digits)));
  const encode = (v: unknown) =>
    typeof v === "boolean" ? (v ? "1" : "0") : typeof v === "number" ? round(v, 4) : Array.isArray(v) ? toHex(v as Vec3) : String(v);
  /** Decodes `text` like `current`, or returns undefined if it does not parse. */
  const decode = (text: string, current: unknown, values?: string[]): unknown => {
    if (typeof current === "boolean") return text === "1" ? true : text === "0" ? false : undefined;
    if (typeof current === "number") return text !== "" && Number.isFinite(Number(text)) ? Number(text) : undefined;
    if (Array.isArray(current)) return /^[0-9a-f]{6}$/i.test(text) ? [0, 2, 4].map((i) => parseInt(text.slice(i, i + 2), 16) / 255) : undefined;
    return !values || values.includes(text) ? text : undefined;
  };

  function encodeState(): Record<string, string> {
    const out: Record<string, string> = {};
    for (const [key, { obj }] of Object.entries(STATE)) out[key] = encode(obj[field(key)]);
    // Meters: whole ones for the kilometer-sized presets, millimeters for small scenes
    const digits = zoomBase < 100 ? 3 : 0;
    out.camera = [...camera.target.map((t) => round(t, digits)), round(camera.distance, digits), round(camera.yaw, 3), round(camera.pitch, 3)].join(",");
    return out;
  }
  /** Values before any edit; sceneDefaults has those of the current scene (step settings, camera). */
  const appDefaults = encodeState();
  let sceneDefaults = appDefaults;
  const isSceneKey = (key: string) => key === "camera" || !!STATE[key]?.scene;

  /** Sets the state keys `filter` accepts from `values`, skipping ones that do not parse. */
  function applyEncoded(values: Record<string, string>, filter: (key: string) => boolean) {
    for (const [key, text] of Object.entries(values)) {
      if (!filter(key)) continue;
      if (key === "camera") {
        const v = text.split(",").map(Number);
        if (v.length === 6 && v.every(Number.isFinite))
          Object.assign(camera, { target: v.slice(0, 3) as Vec3, distance: v[3], yaw: v[4], pitch: v[5] });
        continue;
      }
      const spec = STATE[key];
      if (!spec) continue;
      const value = decode(text, spec.obj[field(key)], spec.values);
      if (value !== undefined) spec.obj[field(key)] = value;
    }
  }

  let urlTimer = 0;
  let writtenHash = "";
  function scheduleUrlUpdate() {
    clearTimeout(urlTimer);
    urlTimer = window.setTimeout(() => {
      const params = new URLSearchParams({ scene: current.title });
      for (const [key, value] of Object.entries(encodeState()))
        if (value !== (isSceneKey(key) ? sceneDefaults : appDefaults)[key]) params.set(key, value);
      writtenHash = "#" + params.toString();
      history.replaceState(null, "", writtenHash);
    }, 300);
  }

  /** Loads the scene and settings in the URL hash (settings it does not name take their defaults). */
  function loadUrl() {
    const params = Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
    let entry = entries[0];
    if (params.scene) {
      const wanted = params.scene.toLowerCase();
      const found = entries.find((e) => e.title.toLowerCase() === wanted || e.slug === wanted || e.preset === Number(params.scene));
      if (found) entry = found;
      else console.warn(`Unknown scene in the URL: ${params.scene}`);
    }
    applyEncoded(appDefaults, (key) => !isSceneKey(key));
    applyEncoded(params, (key) => !isSceneKey(key));
    if (entry.showcase) {
      selectEntry(entry, params);
      syncPanel();
      return;
    }
    selectEntry(entry);
    applyEncoded(params, isSceneKey);
    applyStepSettings();
    syncPanel();
    dirty = true;
  }
  window.addEventListener("hashchange", () => {
    if (location.hash !== writtenHash) loadUrl();
  });

  // ---------------------------------------------------------------- loop

  let renderFps = 0;
  let lastRender = 0;
  let lastFrame = performance.now();
  let debugSuspended = false;

  /** The panel's rendering settings that apply to showcase scenes (and Solids, which can only hide them). */
  const renderOverrides = (): Partial<RenderSettings> => ({
    channel: render.channel,
    shadows: render.shadows,
    precise: render.precise,
    antialiasing: render.antialiasing,
    shadowSamples: render.shadowSamples,
    raymarchStep: render.raymarchStep,
    sampleLightVolume: render.sampleLightVolume,
    lightResolution: render.lightResolution,
    sliceAxis: render.sliceAxis,
    slicePosition: render.slicePosition,
  });

  /** After the first render: the loading screen goes once the GPU has drawn it. */
  function markStarted() {
    if (started) return;
    started = true;
    loading.start("render");
    device.queue.onSubmittedWorkDone().then(() => loading.hide());
  }

  function frame(now: number) {
    const dtSec = Math.min(0.1, (now - lastFrame) / 1000);
    lastFrame = now;
    if (moveCamera(dtSec)) cameraMoved();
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
      const running = showcase?.running;
      if (running && !debugSuspended) {
        const step = !paused || stepOnce;
        stepOnce = false;
        // The panel's rendering settings and view apply over the scene's own
        const layers = running
          .frame(now / 1000, step)
          .map((l) => ({ ...l, settings: { ...l.settings, ...renderOverrides(), solids: l.settings.solids !== false && render.solids } }));
        // Showcase scenes animate every frame; skip a frame while two renders run or a simulation resets
        if (!layers.some((l) => l.renderer.inFlight >= 2 || !l.renderer.ready || !l.renderer.simulation.ready)) {
          const view = orbitCamera(camera, { fov: running.fov, sunDirection: running.sun });
          if (layers.length > 1) dcgrid.renderMulti(layers, view, context, { scale: settings.renderScale });
          else layers[0].renderer.render(view, layers[0].settings, context, { scale: settings.renderScale });
          markStarted();
          renderFps = renderFps * 0.9 + (1000 / Math.max(1, now - lastRender)) * 0.1;
          lastRender = now;
        }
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
        // Only raymarch when something changed, and keep at most two raymarches in flight: the queue
        // never backs up behind rendering, and one finishing just after a display refresh does not
        // skip the next frame (nor hold Firefox, which reports finished work late, to its pace)
        if (dirty && renderer?.ready && renderer.inFlight < 2) {
          dirty = false;
          renderer.render(orbitCamera(camera), render, context, { scale: settings.renderScale });
          markStarted();
          renderFps = renderFps * 0.9 + (1000 / Math.max(1, now - lastRender)) * 0.1;
          lastRender = now;
        }
      }
    } catch (e) {
      showError(e);
    }

    updateStats();
    requestAnimationFrame(frame);
  }

  let showcaseSteps = { count: 0, at: 0 };
  function updateStats() {
    // Showcase scenes: the first simulation's steps and grid
    const shown = showcase ? (showcase.running?.simulations[0] ?? null) : sim;
    if (showcase) {
      $("scene-status").textContent = showcase.running?.status?.() ?? "";
      if (shown?.ready) {
        const steps = shown.stats().steps;
        const now = performance.now();
        // Measured over half-second windows (several steps land in some frames and none in others)
        if (now - showcaseSteps.at >= 500) {
          if (showcaseSteps.at) stepsPerSecond = (Math.max(0, steps - showcaseSteps.count) * 1000) / (now - showcaseSteps.at);
          showcaseSteps = { count: steps, at: now };
        }
        iteration = steps;
      }
    } else if (sim && !sim.ready) {
      setProgress(0.25, "Compiling the simulation's shaders");
    } else if (sim && renderer && !renderer.ready) {
      setProgress(0.75, "Compiling the renderer's shaders");
    } else if (progressShown !== null && !showcase) {
      setProgress(null);
    }
    if (!shown || !shown.ready || (!showcase && !renderer?.ready)) {
      setInfo([shown || showcase ? "Building simulation…" : "No simulation"]);
      return;
    }
    const s = shown.stats();
    stats.iteration = iteration;
    stats.stepsPerSecond = paused ? 0 : stepsPerSecond;
    stats.rendersPerSecond = renderFps;
    const lines: string[] = [];
    if (showcase && showcase.running!.simulations.length > 1)
      lines.push(`${showcase.running!.simulations.length} simulations; the first:`);
    if (s.grid === "uniform") {
      lines.push(`Cells: ${s.size.join("×")}`, `= ${(s.cells / 1e6).toFixed(2)}M`, `Multigrid levels: ${s.levels}`);
      if (limits) lines.push(`Device max: ${(limits.maxCells / 1e6).toFixed(0)}M cells`);
    } else {
      lines.push(
        `Finest: ${s.size.join("×")}`,
        `Blocks: ${s.blocks} (${(s.cells / 1e6).toFixed(2)}M)`,
        `Moved/refined: ${s.moved} / ${s.refined}`,
        ...s.levelBlocks.map((b, l) => `L${l} (${1 << l}×): ${b} / ${s.levelMaxBlocks[l]}`),
      );
      if (limits) {
        lines.push(`Device max: ${limits.maxBlocks.toLocaleString("en")} blocks`);
        if (limits.levels < limits.maxLevels)
          lines.push(`⚠ Size allows ${limits.levels} of ${limits.maxLevels} levels (pad to ${limits.paddedSize.join("×")})`);
      }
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

  loadUrl();
  requestAnimationFrame(frame);
}

main().catch(showError);
