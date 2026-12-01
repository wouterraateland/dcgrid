// The browser demo on the dcgrid package (js/): camera, input, the settings panel and the frame loop.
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

  // ---------------------------------------------------------------- UI

  const playButton = $<HTMLButtonElement>("play");
  const setPaused = (p: boolean) => {
    paused = p;
    playButton.textContent = paused ? "Run" : "Pause";
  };
  playButton.onclick = () => setPaused(!paused);
  $<HTMLButtonElement>("step").onclick = () => {
    setPaused(true);
    if (sim?.ready && submitted === 0) {
      sim.step();
      submitted++;
    }
  };
  $<HTMLButtonElement>("reset").onclick = () => resetSimulation();

  const sceneSelect = $<HTMLSelectElement>("scene");
  sceneSelect.innerHTML = dcgrid.scenes.map((name, i) => `<option value="${i}">${name}</option>`).join("");
  const selectScene = (id: number) => {
    settings.scene = id;
    sceneSelect.value = String(id);
    const scene = dcgrid.describeScene(id, 64);
    settings.dt = scene.desc.dt;
    settings.wind = scene.desc.weather?.wind[0] ?? 0;
    const inflow = Object.values(scene.desc.faces).find((f) => f?.type === "inflow");
    settings.emission = inflow?.velocity ? Math.hypot(...inflow.velocity) : 0;
    Object.assign(render, {
      solidColor: scene.render.solidColor,
      solidColorTop: scene.render.solidColorTop,
      solidColorHeight: scene.render.solidColorHeight,
      sunColor: scene.render.sunColor,
      ambientColor: scene.render.ambientColor,
    });
    syncGridType();
    syncEmission();
    syncDt();
    syncWind();
    syncColors();
    frameScene(scene.view);
    buildSimulation();
  };
  sceneSelect.onchange = () => selectScene(Number(sceneSelect.value));

  const criterionSelect = $<HTMLSelectElement>("criterion");
  criterionSelect.value = settings.criterion;
  criterionSelect.onchange = () => {
    settings.criterion = criterionSelect.value as Criterion;
    applyStepSettings();
  };

  const gridType = $<HTMLSelectElement>("gridType");
  // Weather scenes need DCGrid's terrain surface buffer
  const syncGridType = () => {
    const weather = isWeather(settings.scene);
    if (weather) settings.grid = "adaptive";
    gridType.value = settings.grid;
    (gridType.querySelector('option[value="uniform"]') as HTMLOptionElement).disabled = weather;
  };
  gridType.onchange = () => {
    settings.grid = gridType.value as GridType;
    buildSimulation();
  };

  const bindSelect = (id: string, key: "uniformRes" | "dcgridRes" | "dcgridBlocks", rebuildFor: GridType) => {
    const el = $<HTMLSelectElement>(id);
    el.value = String(settings[key]);
    el.onchange = () => {
      settings[key] = Number(el.value);
      if (settings.grid === rebuildFor) buildSimulation();
    };
  };
  bindSelect("uniformRes", "uniformRes", "uniform");
  bindSelect("dcgridRes", "dcgridRes", "adaptive");
  bindSelect("dcgridBlocks", "dcgridBlocks", "adaptive");

  const bindCheck = (id: string, get: () => boolean, set: (v: boolean) => void) => {
    const el = $<HTMLInputElement>(id);
    el.checked = get();
    el.onchange = () => set(el.checked);
    return () => (el.checked = get());
  };
  bindCheck(
    "solids",
    () => settings.solids,
    (v) => {
      settings.solids = v;
      applyScene();
    },
  );
  const syncRenderSolids = bindCheck("renderSolids", () => render.solids, (v) => (render.solids = v));
  const syncShadows = bindCheck("renderShadows", () => render.shadows, (v) => (render.shadows = v));
  bindCheck("renderPrecise", () => render.precise, (v) => (render.precise = v));

  const bindRange = (id: string, get: () => number, set: (v: number) => void, fmt: (v: number) => string) => {
    const el = $<HTMLInputElement>(id);
    const out = $<HTMLOutputElement>(`${id}Out`);
    el.value = String(get());
    out.textContent = fmt(get());
    el.oninput = () => {
      set(Number(el.value));
      out.textContent = fmt(get());
    };
    return () => {
      el.value = String(get());
      out.textContent = fmt(get());
    };
  };
  const step = (set: (v: number) => void) => (v: number) => {
    set(v);
    applyStepSettings();
  };
  const syncDt = bindRange("dt", () => settings.dt, step((v) => (settings.dt = Math.max(0.1, v))), (v) => `${v.toFixed(0)}s`);
  const syncWind = bindRange("wind", () => settings.wind, step((v) => (settings.wind = v)), (v) => `${v.toFixed(0)} m/s`);
  const syncEmission = bindRange("emission", () => settings.emission, step((v) => (settings.emission = v)), (v) => `${v.toFixed(0)} m/s`);
  bindRange("aa", () => render.antialiasing, (v) => (render.antialiasing = v), (v) => `${v}×${v}`);
  bindRange("shadowSamples", () => render.shadowSamples, (v) => (render.shadowSamples = v), (v) => `${v}`);
  bindRange(
    "renderScale",
    () => settings.renderScale,
    (v) => {
      settings.renderScale = v;
      resize();
    },
    (v) => `${Math.round(v * 100)}%`,
  );

  const channelInputs = Array.from(document.querySelectorAll<HTMLInputElement>('input[name="channel"]'));
  const syncChannel = () => channelInputs.forEach((el) => (el.checked = el.value === render.channel));
  channelInputs.forEach((el) => (el.onchange = () => (render.channel = el.value as RenderChannel)));
  syncChannel();

  const toHex = (c: Vec3) => "#" + c.map((x) => Math.round(Math.min(1, x) * 255).toString(16).padStart(2, "0")).join("");
  const fromHex = (h: string): Vec3 => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255) as Vec3;
  const colorKeys = ["backgroundColor", "smokeColor", "solidColor", "floorColor"] as const;
  const syncColors = () => colorKeys.forEach((key) => ($<HTMLInputElement>(key).value = toHex(render[key])));
  for (const key of colorKeys) $<HTMLInputElement>(key).oninput = (e) => (render[key] = fromHex((e.target as HTMLInputElement).value));

  // Keyboard
  const keys = new Set<string>();
  const setChannel = (c: RenderChannel, shadows: boolean) => {
    render.channel = c;
    render.shadows = shadows;
    syncChannel();
    syncShadows();
  };
  window.addEventListener("keydown", (e) => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
    const k = e.key.toLowerCase();
    keys.add(k);
    if (k === " ") {
      e.preventDefault();
      setPaused(!paused);
    } else if (k === "h") resetSimulation();
    else if (k === "n" && !isWeather(settings.scene)) {
      settings.grid = settings.grid === "adaptive" ? "uniform" : "adaptive";
      gridType.value = settings.grid;
      buildSimulation();
    } else if (k === "t") {
      render.solids = !render.solids;
      syncRenderSolids();
    } else if (k === "1") setChannel("fluid", true);
    else if (k === "2") setChannel("density", false);
    else if (k === "3") setChannel("velocity", false);
    else if (k === "4") setChannel("fluidity", false);
    else if (k === "5") setChannel("cell_size", false);
  });
  window.addEventListener("keyup", (e) => keys.delete(e.key.toLowerCase()));
  window.addEventListener("blur", () => keys.clear());

  // Mouse orbit and zoom
  let drag: { x: number; y: number } | null = null;
  canvas.addEventListener("pointerdown", (e) => {
    drag = { x: e.clientX, y: e.clientY };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    camera.yaw -= (e.clientX - drag.x) * 0.005;
    camera.pitch = Math.max(-1.5, Math.min(1.5, camera.pitch + (e.clientY - drag.y) * 0.005));
    drag = { x: e.clientX, y: e.clientY };
  });
  canvas.addEventListener("pointerup", () => (drag = null));
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      camera.distance = Math.max(1000, Math.min(200000, camera.distance * Math.exp(e.deltaY * 0.001)));
    },
    { passive: false },
  );

  function moveCamera(dtSec: number) {
    const cam = cameraState();
    const speed = camera.distance * 0.6 * dtSec;
    const move = (dir: Vec3, s: number) => dir.forEach((c, i) => (camera.target[i] += c * s));
    const flat = normalize([cam.forward[0], 0, cam.forward[2]]);
    if (keys.has("w")) move(flat, speed);
    if (keys.has("s")) move(flat, -speed);
    if (keys.has("d")) move(cam.right, speed);
    if (keys.has("a")) move(cam.right, -speed);
  }

  // ---------------------------------------------------------------- loop

  const statsEl = $("stats");
  let renderFps = 0;
  let lastRender = 0;
  let lastFrame = performance.now();
  let lastKey = "";
  let debugSuspended = false;

  function frame(now: number) {
    const dtSec = Math.min(0.1, (now - lastFrame) / 1000);
    lastFrame = now;
    moveCamera(dtSec);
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
        const key = JSON.stringify([camera, render, outTexture!.width, outTexture!.height]);
        if (key !== lastKey) {
          lastKey = key;
          dirty = true;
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
      statsEl.textContent = sim ? "Building simulation…" : "";
      return;
    }
    const s = sim.stats();
    const lines = [
      s.grid === "adaptive" ? "DCGrid (adaptive)" : "Uniform grid",
      `Iteration ${iteration}${paused ? " (paused)" : ""}`,
      `${renderFps.toFixed(0)} renders/s · ${paused ? 0 : stepsPerSecond.toFixed(1)} steps/s`,
    ];
    if (s.grid === "uniform") {
      lines.push(`Cells: ${s.size.join("×")} = ${(s.cells / 1e6).toFixed(2)}M`, `Multigrid levels: ${s.levels}`);
    } else {
      lines.push(
        `Domain: ${s.size.join("×")} (finest level)`,
        `Blocks: ${s.blocks} (${(s.cells / 1e6).toFixed(2)}M cells)`,
        `Last moved / refined: ${s.moved} / ${s.refined} blocks`,
        ...s.levelBlocks.map((b, l) => `L${l} (${1 << l}×): ${b} / ${s.levelMaxBlocks[l]} blocks`),
      );
    }
    statsEl.textContent = lines.join("\n");
  }

  if (import.meta.env.DEV) {
    // Debug hook for profiling from the console
    Object.assign(window, {
      __dcgrid: {
        device,
        dcgrid,
        render,
        settings,
        get sim() {
          return sim;
        },
        get renderer() {
          return renderer;
        },
        setPaused,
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
