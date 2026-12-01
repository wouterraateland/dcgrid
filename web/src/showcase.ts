// The demo's showcase scenes, beyond the preset ones: each starts its own simulations and returns,
// per frame, the layers to draw (one or more simulations placed in one world). The demo's camera
// starts at the scene's orbit, and its pause and step controls decide when the scene steps.
import type { DCGrid, Orbit, RenderLayer, RenderSettings, Renderer, Simulation, Vec3, Volume } from "dcgrid";
import { sceneOrbit } from "dcgrid";

export interface Running {
  /** Where the camera starts, its field of view in degrees and the direction towards the sun. */
  orbit: Orbit;
  fov?: number;
  sun?: Vec3;
  /** Steps the simulations (when `step`) and returns what to draw. */
  frame(time: number, step: boolean): RenderLayer[];
  /** Buttons shown under the scene's text. */
  actions?: { label: string; run(): void | Promise<void> }[];
  status?(): string;
  destroy(): void;
}

export interface ShowcaseScene {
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

/** Keeps up to two steps of each simulation queued (when stepping). */
function stepAll(parts: Part[], step: boolean) {
  for (const p of parts) {
    p.sim.poll();
    if (step && p.sim.ready && p.sim.stepsInFlight < 2) p.sim.step();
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

const campfire: ShowcaseScene = {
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
    };
    return {
      orbit: { target: [w / 2, 1.2, w / 2], distance: 4.2, yaw: 0.6, pitch: 0.15 },
      fov: 60,
      sun: [0.3, 0.35, 0.89],
      frame(t, step) {
        // The flames sway: the sources move a little, and the light flickers with them
        const sway: Vec3 = [embers[0] + 0.05 * wobble(t, 1), embers[1], embers[2] + 0.05 * wobble(t, 2)];
        p.sim.placeSource(1, { center: sway, size: [0.5, 0.22, 0.5] });
        stepAll([p], step);
        const flicker = 1.6 + 0.5 * wobble(t, 3);
        return [
          {
            renderer: p.renderer,
            settings: {
              ...settings,
              lights: [{ type: "point", position: [sway[0], 0.35, sway[2]], color: [1, 0.55, 0.22], intensity: flicker, range: 0.8 }],
            },
          },
        ];
      },
      destroy: () => destroyAll([p]),
    };
  },
};

// ------------------------------------------------------------------ two domains

const domains: ShowcaseScene = {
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
      orbit,
      frame(_, step) {
        stepAll([a, b], step);
        return [
          { renderer: a.renderer, settings: { ...scene.render, smokeColor: [1, 0.62, 0.5] } },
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
        ];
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

const ring: ShowcaseScene = {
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
    const fields = vortexRing(65, box, [box / 2, box * 0.18, box / 2], 0.8, 0.22, 0.6);
    const start = async () => {
      await p.sim.reset();
      await p.sim.setFields(fields);
    };
    await start();
    let cells = false;
    let steps = 0;
    const running: Running = {
      orbit: { target: [box / 2, box * 0.55, box / 2], distance: 5.5, yaw: 0.3, pitch: 0.5 },
      fov: 60,
      frame(_, step) {
        // Start over once the ring has risen through the domain
        if (p.sim.ready && steps > 270) {
          steps = 0;
          void start();
        }
        if (step && p.sim.ready && p.sim.stepsInFlight < 2) {
          p.sim.step();
          steps++;
        }
        p.sim.poll();
        return [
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
            },
          },
        ];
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

const branching: ShowcaseScene = {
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
      orbit,
      frame(_, step) {
        if (!branching && since > 240) {
          branching = true;
          void branch().then(() => ((since = 0), (branching = false)));
        }
        if (step && !branching && parts.every((p) => p.sim.ready && p.sim.stepsInFlight < 2)) {
          for (const p of parts) p.sim.step();
          since++;
        }
        for (const p of parts) p.sim.poll();
        return parts.map((p, i) => ({
          renderer: p.renderer,
          settings: { ...scene.render, floor: i === 0, smokeColor: colors[i], domainPosition: [i * gap, 0, 0] as Vec3 },
        }));
      },
      status: () => `${since} steps since the checkpoint (${(state.byteLength / 1e6).toFixed(1)} MB)`,
      destroy: () => destroyAll(parts),
    };
  },
};

// ------------------------------------------------------------------ solids from signed distances

/**
 * A signed distance volume in meters (negative inside) of n³ voxels over a cube of `side` meters
 * centered at the origin, from a distance function of a point in that cube.
 */
function sdfVolume(n: number, side: number, distance: (x: number, y: number, z: number) => number): Volume {
  const data = new Float32Array(n ** 3);
  for (let k = 0; k < n; k++)
    for (let j = 0; j < n; j++)
      for (let i = 0; i < n; i++)
        data[(k * n + j) * n + i] = distance((i / (n - 1) - 0.5) * side, (j / (n - 1) - 0.5) * side, (k / (n - 1) - 0.5) * side);
  return { size: [n, n, n], data };
}

/** Points along a trefoil knot of about `scale` meters radius, in the xy plane (z its depth). */
function trefoil(samples: number, scale: number): Vec3[] {
  const points: Vec3[] = [];
  for (let i = 0; i < samples; i++) {
    const t = (2 * Math.PI * i) / samples;
    points.push([
      (scale / 3) * (Math.sin(t) + 2 * Math.sin(2 * t)),
      (scale / 3) * (Math.cos(t) - 2 * Math.cos(2 * t)),
      (scale / 3) * -Math.sin(3 * t),
    ]);
  }
  return points;
}

// ------------------------------------------------------------------ knot

const knot: ShowcaseScene = {
  id: "knot",
  title: "Smoke through a knot",
  text:
    "A trefoil knot, a signed distance volume computed in the page and placed as a solid, stands in a rising " +
    "stream. Smoke from a line of sources below wraps around the tube and sheds vortices off its loops.",
  async start(dcgrid, device) {
    const cell = 0.05;
    const size: Vec3 = [80, 112, 80];
    const w = size[0] * cell;
    const outflow = { type: "outflow" as const };
    const p = await part(dcgrid, device, {
      size,
      cellSize: cell,
      grid: "uniform",
      dt: 1 / 60,
      advection: "maccormack",
      vorticityConfinement: 0.3,
      densityDissipation: 0.15,
      faces: { "-y": { type: "inflow", velocity: [0, 1.2, 0] }, "+y": outflow, "-x": outflow, "+x": outflow, "-z": outflow, "+z": outflow },
    });
    // The knot's tube: the distance to the closest point of the curve, less its radius
    const curve = trefoil(360, 0.8);
    const tube = 0.13;
    const side = 2.2;
    const sdf = sdfVolume(72, side, (x, y, z) => {
      let d2 = Infinity;
      for (const c of curve) d2 = Math.min(d2, (x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2);
      return Math.sqrt(d2) - tube;
    });
    const center: Vec3 = [w / 2, 2.6, w / 2];
    // Tipped back a little, so the stream meets the loops at different angles
    const tilt = -0.35;
    p.sim.setSolid(0, sdf, { center, size: [side, side, side], rotation: [Math.sin(tilt / 2), 0, 0, Math.cos(tilt / 2)] });
    // Smoke from four sources in a row under the knot
    const puff = ball(7, 0.5, 25);
    for (let i = 0; i < 4; i++) p.sim.setSource(i, puff, { center: [w / 2 + (i - 1.5) * 0.4, 0.5, w / 2], size: [0.3, 0.3, 0.3] }, "density");
    const settings: Partial<RenderSettings> = {
      solidColor: [0.85, 0.62, 0.25],
      solidColorTop: [0.95, 0.8, 0.45],
      solidColorHeight: 1,
      smokeColor: [0.8, 0.84, 0.9],
      floorPattern: "plain",
      floorColor: [0.35, 0.36, 0.38],
      ambient: 0.45,
    };
    return {
      orbit: { target: [w / 2, 2.6, w / 2], distance: 6.5, yaw: 0.5, pitch: 0.15 },
      sun: [0.4, 0.8, 0.45],
      fov: 60,
      frame(_, step) {
        stepAll([p], step);
        return [{ renderer: p.renderer, settings }];
      },
      destroy: () => destroyAll([p]),
    };
  },
};

// ------------------------------------------------------------------ propeller

/** A box's signed distance at p (half extents h), all in its own frame. */
function boxDistance(p: Vec3, h: Vec3) {
  const q = p.map((v, i) => Math.abs(v) - h[i]);
  return Math.hypot(...q.map((v) => Math.max(v, 0))) + Math.min(Math.max(q[0], q[1], q[2]), 0);
}

const propeller: ShowcaseScene = {
  id: "propeller",
  title: "Spinning propeller",
  text:
    "A three-bladed propeller turns about its axis: a moving solid whose angular velocity the simulation " +
    "pushes the air with, re-placed every step. Its pitched blades draw smoke in and blow it out downstream in a twisting jet.",
  async start(dcgrid, device) {
    const cell = 0.05;
    const size: Vec3 = [112, 64, 64];
    const dims = size.map((s) => s * cell) as Vec3;
    const outflow = { type: "outflow" as const };
    const dt = 1 / 90;
    const p = await part(dcgrid, device, {
      size,
      cellSize: cell,
      grid: "uniform",
      dt,
      advection: "maccormack",
      vorticityConfinement: 0.2,
      densityDissipation: 0.2,
      faces: { "+y": outflow, "-x": outflow, "+x": outflow, "-z": outflow, "+z": outflow },
    });
    // Blades along the radius (y), pitched 30° about it, around a hub; the axis is x
    const radius = 0.75;
    const pitch = Math.PI / 6;
    const side = 2 * radius + 0.1;
    const sdf = sdfVolume(72, side, (x, y, z) => {
      let d = Math.hypot(y, z) - 0.12;
      d = Math.max(d, Math.abs(x) - 0.14);
      for (let b = 0; b < 3; b++) {
        // Into the blade's frame: turn about x to the blade, then undo its pitch about the radius
        const a = (2 * Math.PI * b) / 3;
        const ry = Math.cos(a) * y + Math.sin(a) * z;
        const rz = -Math.sin(a) * y + Math.cos(a) * z;
        const bx = Math.cos(pitch) * x - Math.sin(pitch) * rz;
        const bz = Math.sin(pitch) * x + Math.cos(pitch) * rz;
        d = Math.min(d, boxDistance([bx, ry - radius / 2 - 0.05, bz], [0.025, radius / 2, 0.11]) - 0.01);
      }
      return d;
    });
    const center: Vec3 = [1.4, dims[1] / 2, dims[2] / 2];
    const spin = 7; // rad/s about +x
    let angle = 0;
    const place = () =>
      p.sim.placeSolid(0, {
        center,
        size: [side, side, side],
        rotation: [Math.sin(angle / 2), 0, 0, Math.cos(angle / 2)],
        angularVelocity: [spin, 0, 0],
      });
    p.sim.setSolid(0, sdf, { center, size: [side, side, side], angularVelocity: [spin, 0, 0] });
    // Smoke upstream of the propeller, which draws it in and blows it out the other side
    const puff = ball(9, 0.5, 20);
    p.sim.setSource(0, puff, { center: [0.45, center[1], center[2]], size: [0.25, 1.1, 1.1] }, "density");
    const settings: Partial<RenderSettings> = {
      solidColor: [0.75, 0.2, 0.18],
      smokeColor: [0.85, 0.87, 0.9],
      floorPattern: "checkerboard",
      ambient: 0.4,
    };
    return {
      orbit: { target: [dims[0] / 2, dims[1] / 2, dims[2] / 2], distance: 6, yaw: 0.9, pitch: 0.2 },
      sun: [0.4, 0.8, 0.45],
      fov: 60,
      frame(_, step) {
        p.sim.poll();
        if (step && p.sim.ready && p.sim.stepsInFlight < 2) {
          // The solid turns with the simulation's time
          angle = (angle + spin * dt) % (2 * Math.PI);
          place();
          p.sim.step();
        }
        return [{ renderer: p.renderer, settings }];
      },
      destroy: () => destroyAll([p]),
    };
  },
};

export const SHOWCASE: ShowcaseScene[] = [campfire, knot, propeller, domains, ring, branching];
