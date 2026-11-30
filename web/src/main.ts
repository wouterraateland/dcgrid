// Port of main.cpp, simulation.cpp and simulation_ui.cpp
import { DCGridSimulation } from "./dcgrid";
import { initDevice } from "./gpu";
import { Criterion, defaultParams, packParams, RenderChannel, SCENES, setDomain, type CameraState, type SimParams, type Vec3 } from "./params";
import blitCode from "./shaders/blit.wgsl?raw";
import { createRenderLayouts, type FluidSimulation } from "./simulation";
import { UniformGridSimulation } from "./uniformgrid";

type GridType = "dcgrid" | "uniform";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const settings = {
  scene: 0,
  gridType: "dcgrid" as GridType,
  uniformRes: 128,
  dcgridRes: 256,
  dcgridBlocks: 40000,
  renderScale: 0.5,
};

const params: SimParams = defaultParams();
params.enableAdditionalSolids = true;
params.shadowSamples = 32;

// ------------------------------------------------------------------ camera

const camera = { target: [0, 0, 0] as Vec3, distance: 1, yaw: 0, pitch: 0 };

/** Frames the scene's domain like loadScene in main.cpp. */
function resetCamera() {
  const scene = SCENES[settings.scene];
  const domain = scene.shape(1).map((s) => s * 10000) as Vec3; // meters
  camera.target = [domain[0] / 2, domain[1] / 2, domain[2] / 2];
  camera.distance = (scene.camera.zoom * Math.max(domain[0], domain[1])) / Math.sin((50 * Math.PI) / 180);
  camera.yaw = scene.camera.yaw;
  camera.pitch = scene.camera.pitch;
}
resetCamera();

// Directional light: pitch -2.5, yaw -2.1 (main.cpp), pointing towards the sun
const SUN_DIR: Vec3 = (() => {
  const p = -2.5,
    y = -2.1;
  const view = [Math.cos(p) * Math.cos(y), Math.sin(p), Math.cos(p) * Math.sin(y)];
  return view.map((c) => -c) as Vec3;
})();

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const normalize = (a: Vec3): Vec3 => {
  const l = Math.hypot(...a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};

function cameraState(width: number, height: number): CameraState {
  const cp = Math.cos(camera.pitch);
  const offset: Vec3 = [cp * Math.sin(camera.yaw), Math.sin(camera.pitch), cp * Math.cos(camera.yaw)];
  const eye: Vec3 = [
    camera.target[0] + camera.distance * offset[0],
    camera.target[1] + camera.distance * offset[1],
    camera.target[2] + camera.distance * offset[2],
  ];
  const forward = normalize(sub(camera.target, eye));
  const right = normalize(cross(forward, [0, 1, 0]));
  const up = cross(right, forward);
  return { eye, right, up, forward, sunDir: SUN_DIR, resolution: [width, height], fovScale: Math.sin((50 * Math.PI) / 180) };
}

// ------------------------------------------------------------------ app

async function main() {
  const device = await initDevice();
  const canvas = $<HTMLCanvasElement>("canvas");
  const context = canvas.getContext("webgpu")!;
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: "opaque" });

  const layouts = createRenderLayouts(device);

  // Blit pipeline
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
  let outView: GPUTextureView;
  let blitBindGroup: GPUBindGroup;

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
    outView = outTexture.createView();
    blitBindGroup = device.createBindGroup({
      layout: blitPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: outTexture.createView() },
        { binding: 1, resource: sampler },
        { binding: 2, resource: { buffer: backgroundBuffer } },
      ],
    });
  }
  window.addEventListener("resize", resize);
  resize();

  // ---------------------------------------------------------------- simulation lifecycle

  let sim: FluidSimulation | null = null;
  let paused = false;
  let iteration = 0;
  let stepping: Promise<void> | null = null;
  let building = false;
  let stepsPerSecond = 0;
  let lastStepEnd = 0;

  async function buildSimulation() {
    building = true;
    setStatus("Building simulation…");
    await stepping;
    const old = sim;
    sim = null;
    old?.destroy();
    try {
      let s: FluidSimulation;
      if (settings.gridType === "uniform") {
        setDomain(params, SCENES[settings.scene], settings.uniformRes);
        s = await UniformGridSimulation.create(device, params, layouts);
      } else {
        setDomain(params, SCENES[settings.scene], settings.dcgridRes);
        s = await DCGridSimulation.create(device, params, settings.dcgridBlocks, layouts);
      }
      writeParams(s);
      await s.reset();
      sim = s;
      iteration = 0;
      dirty = true;
    } catch (e) {
      showError(e);
    }
    building = false;
  }

  function writeParams(s: FluidSimulation) {
    const cam = cameraState(outTexture!.width, outTexture!.height);
    device.queue.writeBuffer(s.paramsBuffer, 0, packParams(params, cam, s.tables));
  }

  function runStep() {
    if (!sim || stepping || building) return;
    const s = sim;
    stepping = s
      .step()
      .then(() => {
        iteration++;
        dirty = true;
        const now = performance.now();
        if (lastStepEnd) stepsPerSecond = stepsPerSecond * 0.9 + (1000 / Math.max(1, now - lastStepEnd)) * 0.1;
        lastStepEnd = now;
      })
      .catch(showError)
      .finally(() => (stepping = null));
  }

  async function resetSimulation() {
    if (!sim || building) return;
    building = true;
    await stepping;
    writeParams(sim);
    await sim.reset();
    iteration = 0;
    lastStepEnd = 0;
    dirty = true;
    building = false;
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
    runStep();
  };
  $<HTMLButtonElement>("reset").onclick = () => resetSimulation();

  const sceneSelect = $<HTMLSelectElement>("scene");
  sceneSelect.innerHTML = SCENES.map((sc) => `<option value="${sc.id}">${sc.name}</option>`).join("");
  sceneSelect.value = String(settings.scene);
  const selectScene = (id: number) => {
    settings.scene = id;
    sceneSelect.value = String(id);
    const scene = SCENES[id];
    params.enableAdditionalSolids = scene.solids;
    params.velocityEmissionRate = scene.emissionVelocity;
    params.dt = scene.weather?.dt ?? 3;
    if (scene.weather) params.windX = scene.weather.wind[0];
    syncGridType();
    syncSolids();
    syncEmission();
    syncDt();
    syncWind();
    resetCamera();
    buildSimulation();
  };
  sceneSelect.onchange = () => selectScene(Number(sceneSelect.value));

  const criterionSelect = $<HTMLSelectElement>("criterion");
  criterionSelect.value = String(params.criterion);
  criterionSelect.onchange = () => (params.criterion = Number(criterionSelect.value) as Criterion);

  const gridType = $<HTMLSelectElement>("gridType");
  // Weather scenes need DCGrid's terrain surface buffer
  const syncGridType = () => {
    const weather = !!SCENES[settings.scene].weather;
    if (weather) settings.gridType = "dcgrid";
    gridType.value = settings.gridType;
    (gridType.querySelector('option[value="uniform"]') as HTMLOptionElement).disabled = weather;
  };
  syncGridType();
  gridType.onchange = () => {
    settings.gridType = gridType.value as GridType;
    buildSimulation();
  };

  const bindSelect = (id: string, key: "uniformRes" | "dcgridRes" | "dcgridBlocks", rebuildFor: GridType) => {
    const el = $<HTMLSelectElement>(id);
    el.value = String(settings[key]);
    el.onchange = () => {
      settings[key] = Number(el.value);
      if (settings.gridType === rebuildFor) buildSimulation();
    };
  };
  bindSelect("uniformRes", "uniformRes", "uniform");
  bindSelect("dcgridRes", "dcgridRes", "dcgrid");
  bindSelect("dcgridBlocks", "dcgridBlocks", "dcgrid");

  const bindCheck = (id: string, get: () => boolean, set: (v: boolean) => void) => {
    const el = $<HTMLInputElement>(id);
    el.checked = get();
    el.onchange = () => set(el.checked);
    return () => (el.checked = get());
  };
  const syncSolids = bindCheck("solids", () => params.enableAdditionalSolids, (v) => (params.enableAdditionalSolids = v));
  const syncRenderSolids = bindCheck("renderSolids", () => params.renderSolids, (v) => (params.renderSolids = v));
  const syncShadows = bindCheck("renderShadows", () => params.renderShadows, (v) => (params.renderShadows = v));
  bindCheck("renderPrecise", () => params.renderPrecise, (v) => (params.renderPrecise = v));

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
  const syncDt = bindRange("dt", () => params.dt, (v) => (params.dt = v), (v) => `${v.toFixed(0)}s`);
  const syncWind = bindRange("wind", () => params.windX, (v) => (params.windX = v), (v) => `${v.toFixed(0)} m/s`);
  const syncEmission = bindRange("emission", () => params.velocityEmissionRate, (v) => (params.velocityEmissionRate = v), (v) => `${v.toFixed(0)} m/s`);
  bindRange("aa", () => params.aaSamples, (v) => (params.aaSamples = v), (v) => `${v}×${v}`);
  bindRange("shadowSamples", () => params.shadowSamples, (v) => (params.shadowSamples = v), (v) => `${v}`);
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
  const syncChannel = () => channelInputs.forEach((el) => (el.checked = Number(el.value) === params.renderChannel));
  channelInputs.forEach((el) => (el.onchange = () => (params.renderChannel = Number(el.value))));
  syncChannel();

  const toHex = (c: Vec3) => "#" + c.map((x) => Math.round(x * 255).toString(16).padStart(2, "0")).join("");
  const fromHex = (h: string): Vec3 => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255) as Vec3;
  for (const key of ["backgroundColor", "smokeColor", "sceneColor", "floorColor"] as const) {
    const el = $<HTMLInputElement>(key);
    el.value = toHex(params[key]);
    el.oninput = () => (params[key] = fromHex(el.value));
  }

  // Keyboard (Simulation::handleInput)
  const keys = new Set<string>();
  const setChannel = (c: RenderChannel, shadows: boolean) => {
    params.renderChannel = c;
    params.renderShadows = shadows;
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
    else if (k === "n" && !SCENES[settings.scene].weather) {
      settings.gridType = settings.gridType === "dcgrid" ? "uniform" : "dcgrid";
      gridType.value = settings.gridType;
      buildSimulation();
    } else if (k === "t") {
      params.renderSolids = !params.renderSolids;
      syncRenderSolids();
    } else if (k === "1") setChannel(RenderChannel.Fluid, true);
    else if (k === "2") setChannel(RenderChannel.Density, false);
    else if (k === "3") setChannel(RenderChannel.Velocity, false);
    else if (k === "4") setChannel(RenderChannel.Fluidity, false);
    else if (k === "5") setChannel(RenderChannel.Resolution, false);
  });
  window.addEventListener("keyup", (e) => keys.delete(e.key.toLowerCase()));
  window.addEventListener("blur", () => keys.clear());
  syncSolids();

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
    const cam = cameraState(1, 1);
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
  let statusText = "";
  function setStatus(s: string) {
    statusText = s;
  }
  let rendering = false;
  let debugSuspended = false;
  let dirty = true;
  let presentPending = false;
  let lastViewKey = "";
  let renderFps = 0;
  let lastPresent = performance.now();
  let lightKey = "";
  let lastFrame = performance.now();

  function frame(now: number) {
    const dtSec = Math.min(0.1, (now - lastFrame) / 1000);
    lastFrame = now;
    moveCamera(dtSec);
    resize();

    if (sim && !building) {
      // Settings that affect lighting invalidate the light volume
      const key = JSON.stringify(params);
      if (key !== lightKey) {
        lightKey = key;
        sim.invalidateLight();
        dirty = true;
      }
      const viewKey = JSON.stringify([camera, canvas.width, canvas.height, outTexture!.width]);
      if (viewKey !== lastViewKey) {
        lastViewKey = viewKey;
        dirty = true;
      }
    }
    if (sim && !building && !debugSuspended) {
      if (!paused && !stepping) {
        writeParams(sim);
        runStep();
      }
      // Only raymarch when something changed (a step, the camera or a setting), and keep at most one
      // raymarch in flight so the queue never backs up behind rendering
      if (dirty && !rendering) {
        dirty = false;
        rendering = true;
        writeParams(sim);
        sim.render(outView, outTexture!.width, outTexture!.height);
        device.queue.onSubmittedWorkDone().then(() => {
          rendering = false;
          presentPending = true;
        });
      }
    }

    // Nothing new to show: leave the canvas as it is and let the GPU idle
    if (!presentPending && !building) {
      updateStats();
      requestAnimationFrame(frame);
      return;
    }
    presentPending = false;
    const nowPresent = performance.now();
    renderFps = renderFps * 0.9 + (1000 / Math.max(1, nowPresent - lastPresent)) * 0.1;
    lastPresent = nowPresent;
    device.queue.writeBuffer(backgroundBuffer, 0, new Float32Array([...params.backgroundColor, 1]));

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: context.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 1] }],
    });
    if (sim && !building) {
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
    const lines =
      building || !sim
        ? [statusText]
        : [
            `${sim.name}`,
            `Iteration ${iteration}${paused ? " (paused)" : ""}`,
            `${renderFps.toFixed(0)} renders/s · ${paused ? 0 : stepsPerSecond.toFixed(1)} steps/s`,
            ...sim.stats(),
          ];
    statsEl.textContent = lines.join("\n");
  }

  if (import.meta.env.DEV) {
    // Debug hook for profiling from the console
    Object.assign(window, {
      __dcgrid: {
        device,
        params,
        get sim() {
          return sim;
        },
        setPaused,
        suspend: (v: boolean) => (debugSuspended = v),
        render: () => sim?.render(outView, outTexture!.width, outTexture!.height),
      },
    });
  }

  await buildSimulation();
  requestAnimationFrame(frame);
}

function showError(e: unknown) {
  console.error(e);
  const el = $("error");
  el.hidden = false;
  el.textContent = e instanceof Error ? e.message : String(e);
}

main().catch(showError);
