// Batch generation: many simulations with randomized scenes, their fields written to disk for
// training data or offline rendering. Runs the dcgrid package in Node on Dawn (the `webgpu` package).
//
//   node src/main.ts --runs 16 --steps 200 --every 20 --res 64 --format npy --out out
//   node src/main.ts --scenes scenes.json --steps 200 --out out    (scenes written elsewhere)
//
// Each run gets its own directory with meta.json (its scenario: the seed and every parameter, in the
// shape --scenes takes, so a run can be repeated or edited) and, every `every` steps, its fields as
// NumPy arrays or one OpenVDB file.
//
// Runs are reproducible: each step waits for the one before, so the adaptive grid applies its
// refinement scores on the same steps every time, and `concurrent` simulations keep the GPU busy
// meanwhile. --overlap keeps two steps of a simulation in flight instead, which can be faster but
// lets GPU timing decide when the grid adapts: the same seed then gives slightly different fields.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { create, globals } from "webgpu";

import { DCGrid, type Field, type Simulation, type SimulationDesc, type StepParams, type Vec3 } from "dcgrid";

const { values: args } = parseArgs({
  options: {
    runs: { type: "string", default: "8" },
    kinds: { type: "string", default: "plume,weather" },
    scenes: { type: "string" },
    steps: { type: "string", default: "200" },
    every: { type: "string", default: "20" },
    res: { type: "string", default: "64" },
    fields: { type: "string" },
    format: { type: "string", default: "npy" },
    concurrent: { type: "string", default: "2" },
    overlap: { type: "boolean", default: false },
    seed: { type: "string", default: "1" },
    out: { type: "string", default: "out" },
  },
});
const steps = Number(args.steps), every = Number(args.every), res = Number(args.res);
const concurrent = Math.max(1, Number(args.concurrent)), baseSeed = Number(args.seed);
const format = args.format;
if (!["npy", "vdb", "both"].includes(format)) throw new Error("--format is npy, vdb or both");

// ---------------------------------------------------------------- device

Object.assign(globalThis, globals);
// Dawn for Node frees its instance when this object is garbage collected, even while a device uses it
const gpu = ((globalThis as Record<string, unknown>).dcgridGpu = create([])) as GPU;
const adapter = await gpu.requestAdapter();
if (!adapter) throw new Error("No WebGPU adapter");
const device = await DCGrid.requestDevice(adapter);
const dcgrid = await DCGrid.load();

// ---------------------------------------------------------------- scenarios

/**
 * One run, as meta.json records it and --scenes takes it (positions and sizes in meters, in the
 * domain's frame with y up).
 */
interface Scenario {
  seed: number;
  /** "plume": smoke past obstacles in a crosswind. "weather": a preset weather scene (`preset`). */
  kind: "plume" | "weather";
  desc: SimulationDesc;
  /** Weather: the preset whose terrain and faces the run uses. */
  preset?: string;
  /** Settings applied after the scene, such as the weather's wind (StepParams). */
  stepParams?: Partial<StepParams>;
  /**
   * Plume: smoke enters through an inflow disk in the floor or from a source ball. `heat` (kelvin
   * per second, needs scalarCount 1) warms the air there, which the temperature's buoyancy lifts.
   */
  emitter?: { kind: "inflow" | "source"; center: Vec3; radius: number; rate: number; heat: number };
  /** Spheres; a velocity moves them (they bounce off the domain's sides). */
  obstacles?: { center: Vec3; radius: number; velocity: Vec3 }[];
  /** Fields written every `every` steps. */
  fields: Field[];
}

/** Deterministic random numbers per run (mulberry32), so a seed reproduces a run. */
function random(seed: number) {
  let a = seed >>> 0;
  const next = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return { next, range: (lo: number, hi: number) => lo + (hi - lo) * next(), int: (lo: number, hi: number) => Math.floor(lo + (hi - lo + 1) * next()) };
}

/**
 * A plume of smoke rising through a box of side `res` cells (6.4 km), past up to three spheres (some
 * moving), in a crosswind through the x faces. Half the plumes carry heat in a temperature field;
 * buoyancy, confinement, dissipation and advection vary too.
 */
function plume(seed: number): Scenario {
  const r = random(seed);
  const cellSize = 6400 / res;
  const size: Vec3 = [res, res, res];
  const extent = size.map((n) => n * cellSize) as Vec3;
  const wind = r.range(0, 40) * (r.next() < 0.5 ? -1 : 1);
  const faces: SimulationDesc["faces"] = { "+y": { type: "outflow" } };
  // The crosswind enters through one x face and leaves through the other
  faces[wind >= 0 ? "-x" : "+x"] = { type: "inflow", velocity: [wind, 0, 0], density: 0 };
  faces[wind >= 0 ? "+x" : "-x"] = { type: "outflow" };
  const hot = r.next() < 0.5;
  const emitter = {
    kind: r.next() < 0.5 ? ("inflow" as const) : ("source" as const),
    center: [r.range(0.3, 0.7) * extent[0], r.range(0.1, 0.25) * extent[1], r.range(0.3, 0.7) * extent[2]] as Vec3,
    radius: r.range(0.04, 0.1) * extent[0],
    rate: r.range(0.5, 2),
    heat: hot ? r.range(1, 5) : 0,
  };
  const obstacles: NonNullable<Scenario["obstacles"]> = [];
  for (let i = r.int(0, 3); i > 0; i--) {
    const moving = r.next() < 0.5;
    obstacles.push({
      center: [r.range(0.2, 0.8) * extent[0], r.range(0.35, 0.8) * extent[1], r.range(0.2, 0.8) * extent[2]],
      radius: r.range(0.06, 0.15) * extent[0],
      velocity: moving ? [r.range(-30, 30), r.range(-10, 10), r.range(-30, 30)] : [0, 0, 0],
    });
  }
  return {
    seed,
    kind: "plume",
    emitter,
    obstacles,
    fields: hot ? ["density", "velocity", "scalar0"] : ["density", "velocity"],
    desc: {
      size,
      cellSize,
      grid: "adaptive",
      // Half the cells of a full grid: the adaptive grid puts them where the smoke is
      maxBlocks: Math.ceil((res * res * res) / 64 / 2),
      criterion: "density",
      faces,
      densityBuoyancy: r.range(2, 8),
      vorticityConfinement: r.range(0, 4),
      densityDissipation: r.range(0, 0.01),
      advection: r.next() < 0.5 ? "semi_lagrangian" : "maccormack",
      // scalar0: the air's temperature above ambient in kelvin, lifting it by `buoyancy` m/s² per kelvin
      scalarCount: hot ? 1 : 0,
      scalars: hot ? [{ buoyancy: r.range(0.02, 0.1), dissipation: r.range(0, 0.02) }] : [],
    },
  };
}

/** A weather preset (wildfire on a hill, clouds over mountains) with its wind, heat and humidity varied. */
function weather(seed: number): Scenario {
  const r = random(seed);
  const preset = r.next() < 0.5 ? "Wildfire" : "Clouds over mountains";
  const { desc } = dcgrid.describeScene(preset, res);
  const angle = r.range(0, 2 * Math.PI), speed = r.range(1, 8);
  const wind: [number, number] = [speed * Math.cos(angle), speed * Math.sin(angle)];
  // Half the blocks of a full grid at the finest level
  const cells = desc.size[0] * desc.size[1] * desc.size[2];
  return {
    seed,
    kind: "weather",
    preset,
    desc: {
      ...desc,
      maxBlocks: Math.ceil(cells / 64 / 2),
      weather: {
        ...desc.weather!,
        wind,
        ignite: preset === "Wildfire" || r.next() < 0.3,
        emitHeat: r.range(1, 5),
        emitRelativeHumidity: preset === "Wildfire" ? r.range(0.05, 0.3) : r.range(0.5, 0.9),
      },
    },
    stepParams: { wind },
    fields: ["density", "velocity", "temperature", "vapor", "cloud", "rain"],
  };
}

/** A sphere's signed distance in meters over a box twice its radius, 17 voxels a side. */
function sphereVolume(radius: number) {
  const n = 17, data = new Float32Array(n * n * n);
  for (let z = 0; z < n; z++)
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++) {
        const p = [x, y, z].map((i) => (i / (n - 1) - 0.5) * 2 * radius);
        data[(z * n + y) * n + x] = Math.hypot(p[0], p[1], p[2]) - radius;
      }
  return { size: [n, n, n] as Vec3, data };
}

/** A ball of `rate` (fading over its outer fifth) for a source. */
function ballVolume(rate: number) {
  const n = 9, data = new Float32Array(n * n * n);
  for (let z = 0; z < n; z++)
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++) {
        const d = Math.hypot(...[x, y, z].map((i) => i / (n - 1) - 0.5)) * 2;
        data[(z * n + y) * n + x] = rate * Math.min(1, Math.max(0, (1 - d) * 5));
      }
  return { size: [n, n, n] as Vec3, data };
}

/** Sets up a scenario's scene; returns what to do before each step (moving obstacles). */
function applyScenario(sim: Simulation, s: Scenario): () => void {
  if (s.preset) sim.applyScene(s.preset);
  if (s.stepParams) sim.setStepParams(s.stepParams);
  const { emitter } = s;
  if (emitter) {
    const d = 2 * emitter.radius;
    const ball = { center: emitter.center, size: [d, d, d] as Vec3 };
    if (emitter.kind === "source") {
      sim.setSource(0, ballVolume(emitter.rate * 1e-3), ball);
    } else {
      // An inflow disk in the floor: per cell of the face, velocity (xyz) and density, still air around it
      const [gx, , gz] = s.desc.size;
      const map = new Float32Array(4 * gx * gz);
      const cell = s.desc.cellSize;
      for (let z = 0; z < gz; z++)
        for (let x = 0; x < gx; x++)
          if (Math.hypot((x + 0.5) * cell - emitter.center[0], (z + 0.5) * cell - emitter.center[2]) < emitter.radius)
            map.set([0, 30 * emitter.rate, 0, 2e-3], 4 * (z * gx + x));
      sim.setStepParams({ faces: { ...sim.getStepParams().faces, "-y": { type: "inflow", velocity: [0, 0, 0], density: 0, scalars: [0, 0, 0, 0] } } });
      sim.setInflowMap("-y", map);
    }
    if (emitter.heat > 0) sim.setSource(1, ballVolume(emitter.heat), ball, "scalar0");
  }
  const obstacles = (s.obstacles ?? []).map((o) => ({ ...o, center: [...o.center] as Vec3, velocity: [...o.velocity] as Vec3 }));
  obstacles.forEach((o, i) => {
    const d = 2 * o.radius;
    sim.setSolid(i, sphereVolume(o.radius), { center: o.center, size: [d, d, d], velocity: o.velocity });
  });
  const moving = obstacles.filter((o) => o.velocity.some((v) => v !== 0));
  if (!moving.length) return () => {};
  const dt = sim.getStepParams().dt;
  const extent = s.desc.size.map((n) => n * s.desc.cellSize);
  return () => {
    obstacles.forEach((o, i) => {
      if (!moving.includes(o)) return;
      for (let a = 0; a < 3; a++) {
        o.center[a] += o.velocity[a] * dt;
        // Bounce off the domain's sides
        if (o.center[a] < o.radius || o.center[a] > extent[a] - o.radius) {
          o.velocity[a] = -o.velocity[a];
          o.center[a] = Math.min(Math.max(o.center[a], o.radius), extent[a] - o.radius);
        }
      }
      const d = 2 * o.radius;
      sim.placeSolid(i, { center: o.center, size: [d, d, d], velocity: o.velocity });
    });
  };
}

// ---------------------------------------------------------------- output

/** A NumPy .npy file of float32, shape (z, y, x) or (z, y, x, channels). */
function npy(data: Float32Array, size: Vec3, channels: number): Uint8Array {
  const shape = [size[2], size[1], size[0], ...(channels > 1 ? [channels] : [])];
  let header = `{'descr': '<f4', 'fortran_order': False, 'shape': (${shape.join(", ")}), }`;
  header = header.padEnd(63 - ((10 + header.length) % 64) + header.length, " ") + "\n";
  const out = new Uint8Array(10 + header.length + data.byteLength);
  out.set([0x93, ...new TextEncoder().encode("NUMPY"), 1, 0, header.length & 255, header.length >> 8]);
  out.set(new TextEncoder().encode(header), 10);
  out.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), 10 + header.length);
  return out;
}

const totals = { steps: 0, bytes: 0, files: 0 };

function write(path: string, bytes: Uint8Array) {
  writeFileSync(path, bytes);
  totals.bytes += bytes.byteLength;
  totals.files++;
}

async function saveFrame(sim: Simulation, s: Scenario, dir: string, step: number) {
  const name = String(step).padStart(5, "0");
  if (format !== "vdb")
    for (const field of s.fields) {
      const data = await sim.readField(field);
      const size = sim.stats().size;
      let channels = data.length / (size[0] * size[1] * size[2]);
      let values = data;
      if (channels === 4) {
        // Velocity comes back as xyz and an unused w: keep xyz
        values = new Float32Array((data.length / 4) * 3);
        for (let i = 0, j = 0; i < data.length; i += 4, j += 3) values.set(data.subarray(i, i + 3), j);
        channels = 3;
      }
      write(join(dir, `${name}_${field}.npy`), npy(values, size, channels));
    }
  if (format !== "npy") write(join(dir, `${name}.vdb`), await sim.exportVdb(s.fields));
}

// ---------------------------------------------------------------- runs

const kinds = args.kinds.split(",").filter(Boolean);
for (const k of kinds) if (k !== "plume" && k !== "weather") throw new Error(`--kinds takes plume and weather, not ${k}`);
const scenarios: Scenario[] = args.scenes
  ? JSON.parse(readFileSync(args.scenes, "utf8"))
  : Array.from({ length: Number(args.runs) }, (_, i) => {
      const seed = baseSeed * 100003 + i;
      // The kind from a stream of its own, so it does not bias the scenario's first draw
      return kinds[random(seed ^ 0x5bd1e995).int(0, kinds.length - 1)] === "weather" ? weather(seed) : plume(seed);
    });
if (args.fields) for (const s of scenarios) s.fields = args.fields.split(",").filter(Boolean) as Field[];

const nextTick = () => new Promise<void>((resolve) => setImmediate(resolve));

async function run(index: number) {
  const s = scenarios[index];
  const dir = join(args.out, `run_${String(index).padStart(4, "0")}`);
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, "meta.json"), JSON.stringify({ ...s, steps, every, format, overlap: args.overlap }, null, 2));
  const sim = dcgrid.create(device, s.desc);
  try {
    await sim.whenReady();
    const beforeStep = applyScenario(sim, s);
    for (let step = 1; step <= steps; step++) {
      // Wait for the previous step (and its refinement scores), or with --overlap for the one before it
      while (sim.stepsInFlight >= (args.overlap ? 2 : 1)) {
        sim.poll();
        await nextTick();
      }
      beforeStep();
      sim.step();
      totals.steps++;
      if (step % every === 0 || step === steps) await saveFrame(sim, s, dir, step);
    }
  } finally {
    sim.destroy();
  }
}

const runs = scenarios.length;
console.log(
  `${runs} runs of ${steps} steps (${[...new Set(scenarios.map((s) => s.kind))].join(", ")}) on ${adapter.info.description || adapter.info.device || "a GPU"}, ` +
    `${concurrent} at a time${args.overlap ? ", steps overlapping" : ""}; writing ${format} to ${args.out}`,
);
const start = performance.now();
let nextRun = 0, finished = 0;
// A pool of `concurrent` runs: while one waits for its step or reads its fields back, the others keep the GPU busy
await Promise.all(
  Array.from({ length: Math.min(concurrent, runs) }, async () => {
    while (nextRun < runs) {
      await run(nextRun++);
      finished++;
      process.stdout.write(`\r${finished}/${runs} runs`);
    }
  }),
);
const seconds = (performance.now() - start) / 1000;
console.log(
  `\n${seconds.toFixed(1)} s: ${(totals.steps / seconds).toFixed(1)} steps/s, ${((runs / seconds) * 60).toFixed(1)} runs/min, ` +
    `${totals.files} files, ${(totals.bytes / 2 ** 20).toFixed(0)} MiB (${(totals.bytes / 2 ** 20 / seconds).toFixed(1)} MiB/s)`,
);
// Dawn for Node keeps the process alive
process.exit(0);
