// The demo's showcase scenes, beyond the preset ones (all on the adaptive grid, with block budgets
// below a full grid so that the resolution view shows where it refines): each starts its own simulations and returns,
// per frame, the layers to draw (one or more simulations placed in one world). The demo's camera
// starts at the scene's orbit; its pause, step and reset controls, its rendering settings and views,
// and the scene's own parameters (Running.params) drive it.
import type { DCGrid, Orbit, RenderLayer, RenderSettings, Renderer, Simulation, SimulationDesc, Vec3, Volume } from "dcgrid";
import { sceneOrbit } from "dcgrid";

/** A setting of a showcase scene, shown in the panel. */
export interface Param {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  unit?: string;
  /** Takes a new value (at once, or at the next reset where noted in the label). */
  apply(value: number): void;
}

export interface Running {
  /** Where the camera starts, its field of view in degrees and the direction towards the sun. */
  orbit: Orbit;
  fov?: number;
  sun?: Vec3;
  /** The scene's simulations (the first one's stats show in the panel). */
  simulations: Simulation[];
  /** Steps the simulations (when `step`) and returns what to draw. */
  frame(time: number, step: boolean): RenderLayer[];
  /** Back to the scene's start without rebuilding. */
  reset(): Promise<void>;
  params?: Param[];
  status?(): string;
  destroy(): void;
}

/** Build progress: steps done of the total, and what is running now. */
export type Progress = (done: number, total: number, label: string) => void;

export interface ShowcaseScene {
  id: string;
  title: string;
  text: string;
  start(dcgrid: DCGrid, device: GPUDevice, progress?: Progress): Promise<Running>;
}

/** A simulation with its renderer, both ready. */
interface Part {
  sim: Simulation;
  renderer: Renderer;
}

/**
 * Counts build steps for a scene that builds `parts` simulations (two steps each: the simulation's
 * pipelines, then the renderer's) and `extra` steps of its own.
 */
function tracker(progress: Progress | undefined, parts: number, extra = 0) {
  const total = 2 * parts + extra;
  let done = 0;
  const label = () =>
    done < 2 * parts ? `Compiling shaders (${done + 1} of ${2 * parts})` : done < total ? "Preparing the scene" : "Starting";
  progress?.(0, total, label());
  return () => {
    done++;
    progress?.(done, total, label());
  };
}

async function part(dcgrid: DCGrid, device: GPUDevice, desc: SimulationDesc, step: () => void): Promise<Part> {
  const sim = dcgrid.create(device, desc);
  await sim.whenReady();
  step();
  const renderer = sim.createRenderer();
  await renderer.whenReady();
  step();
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

const scaled = (v: Volume, k: number): Volume => ({ ...v, data: v.data.map((x) => x * k) });
const outflow = { type: "outflow" as const };

// ------------------------------------------------------------------ campfire

const campfire: ShowcaseScene = {
  id: "campfire",
  title: "Campfire",
  text:
    "A temperature field (an extra scalar with buoyancy) lifts the smoke and glows through a color ramp; " +
    "a flickering point light at the embers lights the smoke from inside, and placed sources move with the flames.",
  async start(dcgrid, device, progress) {
    const step = tracker(progress, 1);
    const cell = 0.05;
    const size: Vec3 = [48, 80, 48];
    const w = size[0] * cell;
    const p = await part(
      dcgrid,
      device,
      {
        size,
        cellSize: cell,
        grid: "adaptive",
        maxBlocks: 1800,
        criterionWeights: { density: 1, vorticity: 0.05 },
        densityScale: 0.05,
        dt: 1 / 60,
        advection: "maccormack",
        faces: { "+y": outflow, "-x": outflow, "+x": outflow, "-z": outflow, "+z": outflow },
        densityDissipation: 0.25,
        vorticityConfinement: 0.4,
        scalarCount: 1,
        scalars: [{ dissipation: 1.2, buoyancy: 0.12 }],
      },
      step,
    );
    const embers: Vec3 = [w / 2, 0.12, w / 2];
    const flame = ball(9, 0.5, 1);
    const knobs = { heat: 900, smoke: 12, light: 1.6 };
    const setSmoke = () => p.sim.setSource(0, scaled(flame, knobs.smoke), { center: embers, size: [0.45, 0.2, 0.45] }, "density");
    const setHeat = () => p.sim.setSource(1, scaled(flame, knobs.heat), { center: embers, size: [0.5, 0.22, 0.5] }, "scalar0");
    setSmoke();
    setHeat();
    const settings: Partial<RenderSettings> = {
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
      simulations: [p.sim],
      frame(t, stepping) {
        // The flames sway: the heat source moves a little, and the light flickers with it
        const sway: Vec3 = [embers[0] + 0.05 * wobble(t, 1), embers[1], embers[2] + 0.05 * wobble(t, 2)];
        p.sim.placeSource(1, { center: sway, size: [0.5, 0.22, 0.5] });
        stepAll([p], stepping);
        const flicker = knobs.light * (1 + 0.3 * wobble(t, 3));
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
      reset: () => p.sim.reset(),
      params: [
        { label: "Heat", value: knobs.heat, min: 0, max: 2000, step: 10, unit: "K/s", apply: (v) => ((knobs.heat = v), setHeat()) },
        { label: "Smoke", value: knobs.smoke, min: 0, max: 40, step: 0.5, unit: "/s", apply: (v) => ((knobs.smoke = v), setSmoke()) },
        { label: "Buoyancy", value: 0.12, min: 0, max: 0.4, step: 0.01, apply: (v) => p.sim.setStepParams({ scalars: [{ dissipation: 1.2, buoyancy: v }] }) },
        { label: "Glow light", value: knobs.light, min: 0, max: 5, step: 0.1, apply: (v) => (knobs.light = v) },
      ],
      destroy: () => destroyAll([p]),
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

/** A unit quaternion for a rotation by `angle` radians about the x axis. */
const aboutX = (angle: number): [number, number, number, number] => [Math.sin(angle / 2), 0, 0, Math.cos(angle / 2)];

// ------------------------------------------------------------------ knot

const knot: ShowcaseScene = {
  id: "knot",
  title: "Smoke through a knot",
  text:
    "A trefoil knot, a signed distance volume computed in the page and placed as a solid, stands in a rising " +
    "stream. Smoke from a line of sources below wraps around the tube and sheds vortices off its loops.",
  async start(dcgrid, device, progress) {
    const step = tracker(progress, 1, 1);
    const cell = 0.05;
    const size: Vec3 = [80, 112, 80];
    const w = size[0] * cell;
    const stream = (speed: number) => ({ "-y": { type: "inflow" as const, velocity: [0, speed, 0] as Vec3 }, "+y": outflow, "-x": outflow, "+x": outflow, "-z": outflow, "+z": outflow });
    const p = await part(
      dcgrid,
      device,
      {
        size,
        cellSize: cell,
        grid: "adaptive",
        maxBlocks: 6000,
        criterionWeights: { density: 1, vorticity: 0.05 },
        densityScale: 0.05,
        dt: 1 / 60,
        advection: "maccormack",
        vorticityConfinement: 0.3,
        densityDissipation: 0.15,
        faces: stream(1.2),
      },
      step,
    );
    // The knot's tube: the distance to the closest point of the curve, less its radius
    const curve = trefoil(360, 0.8);
    const side = 2.2;
    const sdf = sdfVolume(72, side, (x, y, z) => {
      let d2 = Infinity;
      for (const c of curve) d2 = Math.min(d2, (x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2);
      return Math.sqrt(d2) - 0.13;
    });
    step();
    const center: Vec3 = [w / 2, 2.6, w / 2];
    // Tipped back a little, so the stream meets the loops at different angles
    let tilt = -20;
    const placeKnot = () => p.sim.placeSolid(0, { center, size: [side, side, side], rotation: aboutX((tilt * Math.PI) / 180) });
    p.sim.setSolid(0, sdf, { center, size: [side, side, side], rotation: aboutX((tilt * Math.PI) / 180) });
    // Smoke from four sources in a row under the knot
    let rate = 25;
    const puff = ball(7, 0.5, 1);
    const setSmoke = () => {
      for (let i = 0; i < 4; i++) p.sim.setSource(i, scaled(puff, rate), { center: [w / 2 + (i - 1.5) * 0.4, 0.5, w / 2], size: [0.3, 0.3, 0.3] }, "density");
    };
    setSmoke();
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
      fov: 60,
      sun: [0.4, 0.8, 0.45],
      simulations: [p.sim],
      frame(_, stepping) {
        stepAll([p], stepping);
        return [{ renderer: p.renderer, settings }];
      },
      reset: () => p.sim.reset(),
      params: [
        {
          label: "Stream",
          value: 1.2,
          min: 0,
          max: 4,
          step: 0.1,
          unit: "m/s",
          apply: (v) => {
            const faces = p.sim.getStepParams().faces;
            faces["-y"].velocity = [0, v, 0];
            p.sim.setStepParams({ faces });
          },
        },
        { label: "Smoke", value: rate, min: 0, max: 80, step: 1, unit: "/s", apply: (v) => ((rate = v), setSmoke()) },
        { label: "Tilt", value: tilt, min: -90, max: 90, step: 1, unit: "°", apply: (v) => ((tilt = v), placeKnot()) },
      ],
      destroy: () => destroyAll([p]),
    };
  },
};

// ------------------------------------------------------------------ propeller

/** Steps the propeller scene runs before it shows (and after a reset), so the smoke is flowing. */
const WARM_UP = 300;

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
    "pushes the air with, re-placed every step. The blades are only a few cells thick, so a velocity source " +
    "in their disk (an actuator disk, scaled with the spin) adds the thrust they would give on a finer grid; " +
    "smoke is drawn in and blown downstream, and the grid refines along the jet.",
  async start(dcgrid, device, progress) {
    const step = tracker(progress, 1, 2);
    const cell = 0.05;
    const size: Vec3 = [112, 64, 64];
    const dims = size.map((s) => s * cell) as Vec3;
    const dt = 1 / 90;
    const p = await part(
      dcgrid,
      device,
      {
        size,
        cellSize: cell,
        grid: "adaptive",
        maxBlocks: 2200,
        criterionWeights: { density: 1, vorticity: 0.05 },
        densityScale: 0.05,
        dt,
        advection: "maccormack",
        vorticityConfinement: 0.2,
        densityDissipation: 0.2,
        faces: { "+y": outflow, "-x": outflow, "+x": outflow, "-z": outflow, "+z": outflow },
      },
      step,
    );
    // Blades along the radius (y), pitched 40° about it, around a hub; the axis is x, and turning
    // about +x the blades push the air towards +x
    const radius = 0.75;
    const pitch = -Math.PI / 4.5;
    const side = 2 * radius + 0.1;
    const sdf = sdfVolume(72, side, (x, y, z) => {
      let d = Math.max(Math.hypot(y, z) - 0.12, Math.abs(x) - 0.14);
      for (let b = 0; b < 3; b++) {
        // Into the blade's frame: turn about x to the blade, then undo its pitch about the radius
        const a = (2 * Math.PI * b) / 3;
        const ry = Math.cos(a) * y + Math.sin(a) * z;
        const rz = -Math.sin(a) * y + Math.cos(a) * z;
        const bx = Math.cos(pitch) * x - Math.sin(pitch) * rz;
        const bz = Math.sin(pitch) * x + Math.cos(pitch) * rz;
        d = Math.min(d, boxDistance([bx, ry - radius / 2 - 0.05, bz], [0.04, radius / 2, 0.18]) - 0.01);
      }
      return d;
    });
    step();
    const center: Vec3 = [1.4, dims[1] / 2, dims[2] / 2];
    let spin = 14; // rad/s about +x
    let angle = 0;
    const place = () => p.sim.placeSolid(0, { center, size: [side, side, side], rotation: aboutX(angle), angularVelocity: [spin, 0, 0] });
    p.sim.setSolid(0, sdf, { center, size: [side, side, side], angularVelocity: [spin, 0, 0] });
    // Smoke upstream of the propeller, which draws it in and blows it out the other side
    let rate = 10;
    const puff = ball(9, 0.5, 1);
    const setSmoke = () => p.sim.setSource(0, scaled(puff, rate), { center: [0.45, center[1], center[2]], size: [0.25, 1.1, 1.1] }, "density");
    setSmoke();
    // The actuator disk: acceleration along +x through the blades' disk, in proportion to the spin
    const disk = (() => {
      const n = 9;
      const data = new Float32Array(4 * n ** 3);
      for (let z = 0; z < n; z++)
        for (let y = 0; y < n; y++)
          for (let x = 0; x < n; x++) {
            const r = Math.hypot(y / (n - 1) - 0.5, z / (n - 1) - 0.5);
            data[4 * ((z * n + y) * n + x)] = r < 0.45 ? 1 : 0;
          }
      return { size: [n, n, n] as Vec3, data, channels: 4 };
    })();
    const setThrust = () => p.sim.setSource(1, scaled(disk, 3 * spin), { center, size: [0.3, 2 * radius, 2 * radius] });
    setThrust();
    const settings: Partial<RenderSettings> = { solidColor: [0.75, 0.2, 0.18], smokeColor: [0.85, 0.87, 0.9], ambient: 0.4 };
    /** One step, with the propeller turned to the simulation's time. */
    const turn = () => {
      angle = (angle + spin * dt) % (2 * Math.PI);
      place();
      p.sim.step();
    };
    // Start with the smoke already blown through (WARM_UP steps while the scene is prepared)
    const warmUp = async () => {
      for (let i = 0; i < WARM_UP; i++) {
        turn();
        if (i % 4 === 3) await p.sim.idle();
      }
      await p.sim.idle();
    };
    await warmUp();
    step();
    return {
      orbit: { target: [dims[0] / 2, dims[1] / 2, dims[2] / 2], distance: 6, yaw: 0.9, pitch: 0.2 },
      fov: 60,
      sun: [0.4, 0.8, 0.45],
      simulations: [p.sim],
      frame(_, stepping) {
        p.sim.poll();
        if (stepping && p.sim.ready && p.sim.stepsInFlight < 2) turn();
        return [{ renderer: p.renderer, settings }];
      },
      async reset() {
        angle = 0;
        place();
        await p.sim.reset();
        await warmUp();
      },
      params: [
        {
          label: "Spin",
          value: Math.round((spin * 60) / (2 * Math.PI)),
          min: -150,
          max: 150,
          step: 1,
          unit: "rpm",
          apply: (v) => {
            spin = (v * 2 * Math.PI) / 60;
            place();
            setThrust();
          },
        },
        { label: "Smoke", value: rate, min: 0, max: 60, step: 1, unit: "/s", apply: (v) => ((rate = v), setSmoke()) },
      ],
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
  async start(dcgrid, device, progress) {
    const step = tracker(progress, 2, 1);
    const scene = dcgrid.describeScene("Open plume", 64, { grid: "adaptive", maxBlocks: 2500 });
    const [a, b] = await Promise.all([part(dcgrid, device, scene.desc, step), part(dcgrid, device, scene.desc, step)]);
    const warmUp = async () => {
      for (const p of [a, b]) p.sim.applyScene("Open plume");
      // Run both a while first (b for less long, so the plumes differ)
      for (let i = 0; i < 60; i++) {
        a.sim.step();
        if (i < 40) b.sim.step();
      }
      await Promise.all([a.sim.idle(), b.sim.idle()]);
    };
    await warmUp();
    step();
    const size = scene.desc.size[0] * scene.desc.cellSize;
    const orbit = sceneOrbit(scene.view);
    orbit.distance *= 1.7;
    orbit.target = [size * 0.65, size * 0.75, size * 0.7];
    // b turned about y (about its origin corner), raised and moved aside
    const place = { turn: 90, height: 0.35 };
    return {
      orbit,
      simulations: [a.sim, b.sim],
      frame(_, stepping) {
        stepAll([a, b], stepping);
        const turn = (place.turn * Math.PI) / 360;
        return [
          { renderer: a.renderer, settings: { ...scene.render, smokeColor: [1, 0.62, 0.5] } },
          {
            renderer: b.renderer,
            settings: {
              ...scene.render,
              floor: false,
              smokeColor: [0.5, 0.72, 1],
              domainPosition: [size * 0.45, size * place.height, size * 0.8],
              domainRotation: [0, Math.sin(turn), 0, Math.cos(turn)],
            },
          },
        ];
      },
      async reset() {
        await Promise.all([a.sim.reset(), b.sim.reset()]);
        await warmUp();
      },
      params: [
        { label: "Blue turn", value: place.turn, min: -180, max: 180, step: 1, unit: "°", apply: (v) => (place.turn = v) },
        { label: "Blue height", value: place.height, min: 0, max: 1, step: 0.01, apply: (v) => (place.height = v) },
      ],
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
    "The adaptive grid refines where they are nonzero before the first step and then follows the ring; " +
    "the resolution view (5) shows its cells.",
  async start(dcgrid, device, progress) {
    const step = tracker(progress, 1, 1);
    const cell = 0.05;
    const n = 96;
    const box = n * cell;
    const p = await part(
      dcgrid,
      device,
      {
        size: [n, n, n],
        cellSize: cell,
        maxBlocks: 6000,
        dt: 1 / 60,
        criterionWeights: { density: 1, vorticity: 0.05 },
        densityScale: 0.05,
        advection: "maccormack",
        faces: { "+y": outflow },
        densityDissipation: 0.02,
      },
      step,
    );
    const shape = { radius: 0.8, strength: 0.6 };
    const start = async () => {
      await p.sim.reset();
      await p.sim.setFields(vortexRing(65, box, [box / 2, box * 0.18, box / 2], shape.radius, 0.22, shape.strength));
    };
    await start();
    step();
    let steps = 0;
    return {
      orbit: { target: [box / 2, box * 0.55, box / 2], distance: 5.5, yaw: 0.3, pitch: 0.5 },
      fov: 60,
      simulations: [p.sim],
      frame(_, stepping) {
        // Start over once the ring has risen through the domain
        if (p.sim.ready && steps > 270) {
          steps = 0;
          void start();
        }
        if (stepping && p.sim.ready && p.sim.stepsInFlight < 2) {
          p.sim.step();
          steps++;
        }
        p.sim.poll();
        return [{ renderer: p.renderer, settings: { smokeColor: [0.85, 0.86, 0.9], smokePhase: true, solids: false } }];
      },
      async reset() {
        steps = 0;
        await start();
      },
      params: [
        { label: "Radius (reset)", value: shape.radius, min: 0.3, max: 1.6, step: 0.05, unit: "m", apply: (v) => (shape.radius = v) },
        { label: "Swirl (reset)", value: shape.strength, min: 0.1, max: 2, step: 0.05, apply: (v) => (shape.strength = v) },
      ],
      status: () => {
        const s = p.sim.stats();
        return `${s.blocks.toLocaleString("en")} blocks: ${s.levelBlocks.map((b) => b.toLocaleString("en")).join(" / ")} per level`;
      },
      destroy: () => destroyAll([p]),
    };
  },
};

// ------------------------------------------------------------------ branching

const branching: ShowcaseScene = {
  id: "branching",
  title: "Branching from a checkpoint",
  text:
    "One plume is simulated for a while and its state saved. Three simulations load that state and continue, " +
    "each with its own crosswind (calm, breeze, gale); every few seconds they branch from the checkpoint again.",
  async start(dcgrid, device, progress) {
    const step = tracker(progress, 4, 1);
    const scene = dcgrid.describeScene("Open plume", 64, { grid: "adaptive", maxBlocks: 2500 });
    const winds = [0, 20, 45];
    // The run to save and the three branches compile in parallel
    const [base, ...parts] = await Promise.all([0, ...winds].map(() => part(dcgrid, device, scene.desc, step)));
    base.sim.applyScene("Open plume");
    for (let i = 0; i < 40; i++) base.sim.step();
    const state = await base.sim.saveState();
    destroyAll([base]);
    step();
    const still = { velocity: [0, 0, 0] as Vec3, density: 0, scalars: [0, 0, 0, 0] };
    const setWind = (i: number) => {
      const p = parts[i];
      const faces = p.sim.getStepParams().faces;
      faces["-x"] = winds[i] > 0 ? { ...still, type: "inflow", velocity: [winds[i], 0, 0] } : { ...still, type: "no_slip" };
      faces["+x"] = winds[i] > 0 ? { ...still, type: "outflow" } : { ...still, type: "no_slip" };
      p.sim.setStepParams({ faces });
    };
    parts.forEach((p, i) => {
      p.sim.applyScene("Open plume");
      setWind(i);
    });
    const branch = () => Promise.all(parts.map((p) => p.sim.loadState(state))).then(() => undefined);
    await branch();
    let since = 0,
      branching = false,
      every = 240;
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
    const rebranch = async () => {
      branching = true;
      await branch();
      since = 0;
      branching = false;
    };
    return {
      orbit,
      simulations: parts.map((p) => p.sim),
      frame(_, stepping) {
        if (!branching && since > every) void rebranch();
        if (stepping && !branching && parts.every((p) => p.sim.ready && p.sim.stepsInFlight < 2)) {
          for (const p of parts) p.sim.step();
          since++;
        }
        for (const p of parts) p.sim.poll();
        return parts.map((p, i) => ({
          renderer: p.renderer,
          settings: { ...scene.render, floor: i === 0, smokeColor: colors[i], domainPosition: [i * gap, 0, 0] as Vec3 },
        }));
      },
      reset: rebranch,
      params: [
        ...winds.map((w, i) => ({
          label: ["Wind, left", "Wind, middle", "Wind, right"][i],
          value: w,
          min: 0,
          max: 100,
          step: 1,
          unit: "m/s",
          apply: (v: number) => ((winds[i] = v), setWind(i)),
        })),
        { label: "Steps per branch", value: every, min: 60, max: 1000, step: 10, apply: (v) => (every = v) },
      ],
      status: () => `${since} steps since the checkpoint (${(state.byteLength / 1e6).toFixed(1)} MB)`,
      destroy: () => destroyAll(parts),
    };
  },
};

export const SHOWCASE: ShowcaseScene[] = [campfire, knot, propeller, domains, ring, branching];
