// The showcase's scenes. Each starts its simulations and returns, per frame, the layers to draw (one
// or more simulations, placed in one world) and the camera.
import type { Camera, DCGrid, RenderLayer, RenderSettings, Renderer, Simulation, Vec3, Volume } from "dcgrid";
import { orbitCamera, sceneOrbit } from "dcgrid";

export interface Running {
  /** Steps the simulations and returns what to draw. */
  frame(time: number): { layers: RenderLayer[]; camera: Camera };
  /** Buttons shown under the scene's text. */
  actions?: { label: string; run(): void | Promise<void> }[];
  status?(): string;
  destroy(): void;
}

export interface Scene {
  id: string;
  title: string;
  text: string;
  start(dcgrid: DCGrid, device: GPUDevice): Promise<Running>;
}

/** A simulation with its renderer, both ready. */
interface Part {
  sim: Simulation;
  renderer: Renderer;
}

async function part(dcgrid: DCGrid, device: GPUDevice, desc: Parameters<DCGrid["create"]>[1]): Promise<Part> {
  const sim = dcgrid.create(device, desc);
  await sim.whenReady();
  const renderer = sim.createRenderer();
  await renderer.whenReady();
  return { sim, renderer };
}

/** Keeps up to two steps of each simulation queued. */
function stepAll(parts: Part[]) {
  for (const p of parts) {
    p.sim.poll();
    if (p.sim.ready && p.sim.stepsInFlight < 2) p.sim.step();
  }
}

function destroyAll(parts: Part[]) {
  for (const p of parts) {
    p.renderer.destroy();
    p.sim.destroy();
  }
}

/** A scalar volume of n³ voxels: `value` inside a ball of radius r (fraction of the box), smoothed at its edge. */
function ball(n: number, r: number, value: number): Volume {
  const data = new Float32Array(n ** 3);
  for (let z = 0; z < n; z++)
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++) {
        const d = Math.hypot(x / (n - 1) - 0.5, y / (n - 1) - 0.5, z / (n - 1) - 0.5);
        data[(z * n + y) * n + x] = value * Math.min(1, Math.max(0, (r - d) / (0.15 * r)));
      }
  return { size: [n, n, n], data };
}

/** Smooth noise in [-1, 1] for flicker. */
const wobble = (t: number, seed: number) => 0.5 * Math.sin(t * 7.1 + seed) + 0.3 * Math.sin(t * 13.7 + 2 * seed) + 0.2 * Math.sin(t * 23.3 + 3 * seed);

// ------------------------------------------------------------------ campfire

const campfire: Scene = {
  id: "campfire",
  title: "Campfire",
  text:
    "A temperature field (an extra scalar with buoyancy) lifts the smoke and glows through a color ramp; " +
    "a flickering point light at the embers lights the smoke from inside, and placed sources move with the flames.",
  async start(dcgrid, device) {
    const cell = 0.05;
    const size: Vec3 = [48, 80, 48];
    const w = size[0] * cell;
    const p = await part(dcgrid, device, {
      size,
      cellSize: cell,
      grid: "uniform",
      dt: 1 / 60,
      advection: "maccormack",
      faces: { "+y": { type: "outflow" }, "-x": { type: "outflow" }, "+x": { type: "outflow" }, "-z": { type: "outflow" }, "+z": { type: "outflow" } },
      densityDissipation: 0.25,
      vorticityConfinement: 0.4,
      scalarCount: 1,
      scalars: [{ dissipation: 1.2, buoyancy: 0.12 }],
    });
    const embers: Vec3 = [w / 2, 0.12, w / 2];
    const flame = ball(9, 0.5, 1);
    const heat: Volume = { ...flame, data: flame.data.map((v) => v * 900) };
    const smoke: Volume = { ...flame, data: flame.data.map((v) => v * 12) };
    p.sim.setSource(0, smoke, { center: embers, size: [0.45, 0.2, 0.45] }, "density");
    p.sim.setSource(1, heat, { center: embers, size: [0.5, 0.22, 0.5] }, "scalar0");
    const settings: Partial<RenderSettings> = {
      solids: true,
      floor: true,
      floorPattern: "plain",
      floorColor: [0.16, 0.13, 0.11],
      smokeColor: [0.32, 0.32, 0.34],
      ambient: 0.12,
      emissionField: "scalar0",
      emissionOpacity: 0.03,
      emissionRamp: [
        [0, 0, 0, 15],
        [1.4, 0.28, 0.04, 45],
        [3, 1.3, 0.3, 90],
        [5, 4, 2.6, 160],
      ],
      premultiplied: true,
    };
    const orbit = { target: [w / 2, 1.2, w / 2] as Vec3, distance: 4.2, yaw: 0.6, pitch: 0.15 };
    return {
      frame(t) {
        // The flames sway: the sources move a little, and the light flickers with them
        const sway: Vec3 = [embers[0] + 0.05 * wobble(t, 1), embers[1], embers[2] + 0.05 * wobble(t, 2)];
        p.sim.placeSource(1, { center: sway, size: [0.5, 0.22, 0.5] });
        stepAll([p]);
        orbit.yaw += 0.0015;
        const flicker = 1.6 + 0.5 * wobble(t, 3);
        return {
          layers: [
            {
              renderer: p.renderer,
              settings: {
                ...settings,
                lights: [{ type: "point", position: [sway[0], 0.35, sway[2]], color: [1, 0.55, 0.22], intensity: flicker, range: 0.8 }],
              },
            },
          ],
          camera: orbitCamera(orbit, { fov: 60, sunDirection: [0.3, 0.35, 0.89] }),
        };
      },
      destroy: () => destroyAll([p]),
    };
  },
};

// ------------------------------------------------------------------ two domains

const domains: Scene = {
  id: "domains",
  title: "Two domains, one image",
  text:
    "Two simulations, each placed in the world with its own position and rotation, render into one image: " +
    "their smoke is ordered front to back where the domains overlap, and each shadows the other from the sun.",
  async start(dcgrid, device) {
    const scene = dcgrid.describeScene("Open plume", 64, { grid: "uniform" });
    const a = await part(dcgrid, device, scene.desc);
    const b = await part(dcgrid, device, scene.desc);
    for (const p of [a, b]) p.sim.applyScene("Open plume");
    // Run both a while first (b for less long, so the plumes differ)
    for (let i = 0; i < 60; i++) {
      a.sim.step();
      if (i < 40) b.sim.step();
    }
    await Promise.all([a.sim.idle(), b.sim.idle()]);
    const size = scene.desc.size[0] * scene.desc.cellSize;
    const orbit = sceneOrbit(scene.view);
    orbit.distance *= 1.7;
    orbit.target = [size * 0.65, size * 0.75, size * 0.7];
    // b turned a quarter about y (about its origin corner), raised and moved aside
    const turn = Math.PI / 4;
    return {
      frame() {
        stepAll([a, b]);
        orbit.yaw += 0.002;
        return {
          layers: [
            { renderer: a.renderer, settings: { ...scene.render, smokeColor: [1, 0.62, 0.5], premultiplied: true } },
            {
              renderer: b.renderer,
              settings: {
                ...scene.render,
                floor: false,
                smokeColor: [0.5, 0.72, 1],
                domainPosition: [size * 0.45, size * 0.35, size * 0.8],
                domainRotation: [0, Math.sin(turn), 0, Math.cos(turn)],
              },
            },
          ],
          camera: orbitCamera(orbit),
        };
      },
      destroy: () => destroyAll([a, b]),
    };
  },
};

// ------------------------------------------------------------------ smoke ring

/** A torus of smoke with the velocity of a vortex ring around it, over a box of n³ voxels. */
function vortexRing(n: number, box: number, center: Vec3, R: number, core: number, strength: number) {
  const density = new Float32Array(n ** 3);
  const velocity = new Float32Array(4 * n ** 3);
  for (let z = 0; z < n; z++)
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++) {
        const i = (z * n + y) * n + x;
        const q: Vec3 = [(x / (n - 1)) * box - center[0], (y / (n - 1)) * box - center[1], (z / (n - 1)) * box - center[2]];
        const rho = Math.hypot(q[0], q[2]) || 1e-6;
        // In the plane through the axis: offset from the core circle
        const d0 = rho - R,
          d1 = q[1];
        const r2 = d0 * d0 + d1 * d1;
        density[i] = r2 < core * core ? 3 * (1 - r2 / (core * core)) : 0;
        // Swirl about the core, up through the middle of the ring
        const k = strength / (r2 + core * core);
        const vRho = k * d1,
          vY = -k * d0;
        velocity[4 * i] = (vRho * q[0]) / rho;
        velocity[4 * i + 1] = vY;
        velocity[4 * i + 2] = (vRho * q[2]) / rho;
      }
  return { density: { size: [n, n, n] as Vec3, data: density }, velocity: { size: [n, n, n] as Vec3, data: velocity, channels: 4 } };
}

const ring: Scene = {
  id: "ring",
  title: "Smoke ring",
  text:
    "Initial conditions: a torus of smoke with a vortex ring's velocity, set directly into the fields. " +
    "The adaptive grid refines where they are nonzero before the first step and then follows the ring; show the cells to see it.",
  async start(dcgrid, device) {
    const cell = 0.05;
    const n = 96;
    const box = n * cell;
    const p = await part(dcgrid, device, {
      size: [n, n, n],
      cellSize: cell,
      maxBlocks: 6000,
      dt: 1 / 60,
      criterionWeights: { density: 1, vorticity: 0.05 },
      densityScale: 0.05,
      advection: "maccormack",
      faces: { "+y": { type: "outflow" } },
      densityDissipation: 0.02,
    });
    const fields = vortexRing(65, box, [box / 2, box * 0.25, box / 2], 0.8, 0.22, 1.6);
    const start = async () => {
      await p.sim.reset();
      await p.sim.setFields(fields);
    };
    await start();
    let cells = false;
    const orbit = { target: [box / 2, box * 0.5, box / 2] as Vec3, distance: 8, yaw: 0.3, pitch: 0.3 };
    let steps = 0;
    const running: Running = {
      frame() {
        if (p.sim.ready && steps > 420) {
          steps = 0;
          void start();
        }
        if (p.sim.ready && p.sim.stepsInFlight < 2) {
          p.sim.step();
          steps++;
        }
        p.sim.poll();
        orbit.yaw += 0.002;
        return {
          layers: [
            {
              renderer: p.renderer,
              settings: {
                channel: cells ? "cell_size" : "fluid",
                shadows: !cells,
                sliceAxis: "z",
                slicePosition: 0.5,
                smokeColor: [0.85, 0.86, 0.9],
                smokePhase: true,
                solids: false,
                premultiplied: true,
              },
            },
          ],
          camera: orbitCamera(orbit, { fov: 60 }),
        };
      },
      actions: [
        { label: "Show cells", run: () => void (cells = !cells) },
        { label: "Restart", run: () => void ((steps = 0), start()) },
      ],
      status: () => {
        const s = p.sim.stats();
        return `${s.blocks.toLocaleString()} blocks, ${s.levelBlocks.map((b) => b.toLocaleString()).join(" / ")} per level`;
      },
      destroy: () => destroyAll([p]),
    };
    return running;
  },
};

// ------------------------------------------------------------------ branching

const branching: Scene = {
  id: "branching",
  title: "Branching from a checkpoint",
  text:
    "One plume is simulated for a while and its state saved. Three simulations load that state and continue, " +
    "each with its own crosswind (calm, breeze, gale); every few seconds they branch from the checkpoint again.",
  async start(dcgrid, device) {
    const scene = dcgrid.describeScene("Open plume", 64, { grid: "uniform" });
    const winds = [0, 20, 45];
    // The run to save and the three branches compile in parallel
    const [base, ...parts] = await Promise.all([0, ...winds].map(() => part(dcgrid, device, scene.desc)));
    base.sim.applyScene("Open plume");
    for (let i = 0; i < 40; i++) base.sim.step();
    const state = await base.sim.saveState();
    destroyAll([base]);
    parts.forEach((p, i) => {
      p.sim.applyScene("Open plume");
      const still = { velocity: [0, 0, 0] as Vec3, density: 0, scalars: [0, 0, 0, 0] };
      if (winds[i] > 0)
        p.sim.setStepParams({
          faces: { ...p.sim.getStepParams().faces, "-x": { ...still, type: "inflow", velocity: [winds[i], 0, 0] }, "+x": { ...still, type: "outflow" } },
        });
    });
    const branch = async () => {
      await Promise.all(parts.map((p) => p.sim.loadState(state)));
    };
    await branch();
    let since = 0,
      branching = false;
    const size = scene.desc.size[0] * scene.desc.cellSize;
    const gap = size * 1.3;
    const orbit = sceneOrbit(scene.view);
    orbit.target = [gap + size / 2, size * 0.6, size / 2];
    orbit.distance *= 2.3;
    orbit.yaw = 0.15;
    const colors: Vec3[] = [
      [0.95, 0.95, 0.95],
      [0.75, 0.88, 1],
      [0.55, 0.7, 1],
    ];
    return {
      frame() {
        if (!branching && since > 240) {
          branching = true;
          void branch().then(() => ((since = 0), (branching = false)));
        }
        if (!branching && parts.every((p) => p.sim.ready && p.sim.stepsInFlight < 2)) {
          for (const p of parts) p.sim.step();
          since++;
        }
        for (const p of parts) p.sim.poll();
        return {
          layers: parts.map((p, i) => ({
            renderer: p.renderer,
            settings: { ...scene.render, floor: i === 0, smokeColor: colors[i], domainPosition: [i * gap, 0, 0] as Vec3, premultiplied: true },
          })),
          camera: orbitCamera(orbit),
        };
      },
      status: () => `${since} steps since the checkpoint (${(state.byteLength / 1e6).toFixed(1)} MB)`,
      destroy: () => destroyAll(parts),
    };
  },
};

export const SCENES: Scene[] = [campfire, domains, ring, branching];
