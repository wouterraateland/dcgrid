// Batch generation: many simulations with randomized scenes, their fields written to disk for
// training data or offline rendering. Runs the dcgrid package in Node on Dawn (the `webgpu` package).
//
//   node src/main.ts --runs 16 --steps 200 --every 20 --res 64 --format npy --out out
//
// Each run gets its own directory with meta.json (the seed and every parameter, enough to run it
// again) and, every `every` steps, its fields as NumPy arrays or one OpenVDB file.
//
// Runs are reproducible: each step waits for the one before, so the adaptive grid applies its
// refinement scores on the same steps every time, and `concurrent` simulations keep the GPU busy
// meanwhile. --overlap keeps two steps of a simulation in flight instead, which can be faster but
// lets GPU timing decide when the grid adapts: the same seed then gives slightly different fields.
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { create, globals } from "webgpu";

import { DCGrid, type Field, type FaceName, type Simulation, type SimulationDesc, type Vec3 } from "dcgrid";

const { values: args } = parseArgs({
  options: {
    runs: { type: "string", default: "8" },
    steps: { type: "string", default: "200" },
    every: { type: "string", default: "20" },
    res: { type: "string", default: "64" },
    fields: { type: "string", default: "density,velocity" },
    format: { type: "string", default: "npy" },
    concurrent: { type: "string", default: "2" },
    overlap: { type: "boolean", default: false },
    seed: { type: "string", default: "1" },
    out: { type: "string", default: "out" },
  },
});
const runs = Number(args.runs), steps = Number(args.steps), every = Number(args.every), res = Number(args.res);
const concurrent = Math.max(1, Number(args.concurrent)), baseSeed = Number(args.seed);
const fields = args.fields.split(",").filter(Boolean) as Field[];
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

// ---------------------------------------------------------------- randomized scenes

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

interface Obstacle {
  center: Vec3;
  radius: number;
}
interface Scenario {
  seed: number;
  desc: SimulationDesc;
  /** Smoke enters through the floor (an inflow disk) or from a source ball above it. */
  emitter: { kind: "inflow" | "source"; center: Vec3; radius: number; rate: number };
  obstacles: Obstacle[];
}

/**
 * A plume of smoke rising through a box of side `res` cells (6.4 km), past up to three spheres, in
 * a crosswind through the x faces; buoyancy, confinement, dissipation and advection vary too.
 */
function scenario(seed: number): Scenario {
  const r = random(seed);
  const cellSize = 6400 / res;
  const size: Vec3 = [res, res, res];
  const extent = size.map((n) => n * cellSize) as Vec3;
  const wind = r.range(0, 40) * (r.next() < 0.5 ? -1 : 1);
  const faces: SimulationDesc["faces"] = { "+y": { type: "outflow" } };
  // The crosswind enters through one x face and leaves through the other
  faces[wind >= 0 ? "-x" : "+x"] = { type: "inflow", velocity: [wind, 0, 0], density: 0 };
  faces[wind >= 0 ? "+x" : "-x"] = { type: "outflow" };
  const emitter = {
    kind: r.next() < 0.5 ? ("inflow" as const) : ("source" as const),
    center: [r.range(0.3, 0.7) * extent[0], r.range(0.1, 0.25) * extent[1], r.range(0.3, 0.7) * extent[2]] as Vec3,
    radius: r.range(0.04, 0.1) * extent[0],
    rate: r.range(0.5, 2),
  };
  const obstacles: Obstacle[] = [];
  for (let i = r.int(0, 3); i > 0; i--)
    obstacles.push({
      center: [r.range(0.2, 0.8) * extent[0], r.range(0.35, 0.8) * extent[1], r.range(0.2, 0.8) * extent[2]],
      radius: r.range(0.06, 0.15) * extent[0],
    });
  return {
    seed,
    emitter,
    obstacles,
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
    },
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

/** A ball of density (1 inside, fading over its outer fifth) for a source. */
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

function applyScenario(sim: Simulation, s: Scenario) {
  s.obstacles.forEach((o, i) => {
    const d = 2 * o.radius;
    sim.setSolid(i, sphereVolume(o.radius), { center: o.center, size: [d, d, d] });
  });
  const { emitter } = s;
  if (emitter.kind === "source") {
    const d = 2 * emitter.radius;
    sim.setSource(0, ballVolume(emitter.rate * 1e-3), { center: emitter.center, size: [d, d, d] });
  } else {
    // An inflow disk in the floor: per cell of the face, velocity (xyz) and density, still air
    // around the disk
    const [gx, , gz] = s.desc.size;
    const map = new Float32Array(4 * gx * gz);
    const cell = s.desc.cellSize;
    for (let z = 0; z < gz; z++)
      for (let x = 0; x < gx; x++)
        if (Math.hypot((x + 0.5) * cell - emitter.center[0], (z + 0.5) * cell - emitter.center[2]) < emitter.radius)
          map.set([0, 30 * emitter.rate, 0, 2e-3], 4 * (z * gx + x));
    const face: FaceName = "-y";
    sim.setStepParams({ faces: { ...sim.getStepParams().faces, [face]: { type: "inflow", velocity: [0, 0, 0], density: 0, scalars: [0, 0, 0, 0] } } });
    sim.setInflowMap(face, map);
  }
}

// ---------------------------------------------------------------- output

/** A NumPy .npy file of float32, shape (z, y, x) or (z, y, x, channels). */
function npy(data: Float32Array, size: Vec3, channels: number): Uint8Array {
  const shape = [size[2], size[1], size[0], ...(channels > 1 ? [channels] : [])];
  let header = `{'descr': '<f4', 'fortran_order': False, 'shape': (${shape.join(", ")}${shape.length === 1 ? "," : ""}), }`;
  header = header.padEnd(63 - ((10 + header.length) % 64) + header.length, " ") + "\n";
  const out = new Uint8Array(10 + header.length + data.byteLength);
  out.set([0x93, ...new TextEncoder().encode("NUMPY"), 1, 0, header.length & 255, header.length >> 8]);
  out.set(new TextEncoder().encode(header), 10);
  out.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), 10 + header.length);
  return out;
}

const totals = { steps: 0, simMs: 0, outMs: 0, bytes: 0, files: 0 };

function write(path: string, bytes: Uint8Array) {
  writeFileSync(path, bytes);
  totals.bytes += bytes.byteLength;
  totals.files++;
}

async function saveFrame(sim: Simulation, dir: string, step: number) {
  const t0 = performance.now();
  const name = String(step).padStart(5, "0");
  if (format !== "vdb")
    for (const field of fields) {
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
  if (format !== "npy") write(join(dir, `${name}.vdb`), await sim.exportVdb(fields));
  totals.outMs += performance.now() - t0;
}

// ---------------------------------------------------------------- runs

const nextTick = () => new Promise<void>((resolve) => setImmediate(resolve));

async function run(index: number) {
  const s = scenario(baseSeed * 100003 + index);
  const dir = join(args.out, `run_${String(index).padStart(4, "0")}`);
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, "meta.json"), JSON.stringify({ ...s, steps, every, fields, format, overlap: args.overlap }, null, 2));
  const sim = dcgrid.create(device, s.desc);
  try {
    await sim.whenReady();
    applyScenario(sim, s);
    let t0 = performance.now();
    for (let step = 1; step <= steps; step++) {
      // Wait for the previous step (and its refinement scores), or with --overlap for the one before it
      while (sim.stepsInFlight >= (args.overlap ? 2 : 1)) {
        sim.poll();
        await nextTick();
      }
      sim.step();
      totals.steps++;
      if (step % every === 0 || step === steps) {
        await sim.idle();
        totals.simMs += performance.now() - t0;
        await saveFrame(sim, dir, step);
        t0 = performance.now();
      }
    }
  } finally {
    sim.destroy();
  }
}

console.log(`${runs} runs of ${steps} steps at ${res}³ on ${adapter.info.description || adapter.info.device || "a GPU"}, ${concurrent} at a time${args.overlap ? ", steps overlapping" : ""}; writing ${fields.join(", ")} as ${format} to ${args.out}`);
const start = performance.now();
let nextRun = 0, finished = 0;
// A pool of `concurrent` runs: while one reads its fields back, the others keep the GPU busy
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
