# Batch example

Many simulations with randomized scenes, their fields written to disk: training data for neural surrogates, or volumes to render offline. The [`dcgrid`](../../js) package runs in Node on Dawn (the [`webgpu`](https://www.npmjs.com/package/webgpu) package), so this needs a GPU but no browser ([src/main.ts](src/main.ts)).

```sh
npm install   # links ../../js; build it first with `npm run build --prefix ../../js`
npm start -- --runs 16 --steps 200 --every 20 --res 64 --format npy --out out
```

Two kinds of scene come from each run's seed, so the same seed gives the same run:

- **plume**: smoke rising through a 6.4 km box past up to three spheres, half of them moving (bouncing off the sides), in a crosswind through the x faces. It enters through an inflow disk in the floor or from a source ball. Half the plumes also carry heat in a temperature field (`scalar0`, kelvin above ambient) that lifts them. Buoyancy, vorticity confinement, dissipation and advection scheme vary too. Fields: density, velocity and, with heat, scalar0.
- **weather**: the wildfire or clouds-over-mountains preset with its wind direction and speed, ground heat, humidity and ignition varied. Fields: density, velocity, temperature, vapor, cloud, rain.

Each run's `meta.json` is its scenario: the seed and every parameter. `--scenes file.json` runs a list of scenarios in that shape instead of random ones, to repeat runs, edit them, or write scenes in another language. Change `plume()`, `weather()` and `applyScenario()` in [src/main.ts](src/main.ts) to generate other scenes.

| Option | Default | |
|---|---|---|
| `--runs` | 8 | simulations |
| `--kinds` | `plume,weather` | which kinds the random scenes are |
| `--scenes` | | a JSON list of scenarios (as in meta.json) to run instead of random ones |
| `--steps` | 200 | steps per simulation |
| `--every` | 20 | write the fields every this many steps (and after the last) |
| `--res` | 64 | cells along each axis |
| `--fields` | each scenario's | for every run, any of `density`, `velocity`, `fluidity`, `cell_size`, `scalar0`… and with weather `temperature`, `vapor`, `cloud`, `ice`, `ash`, `rain` |
| `--format` | `npy` | `npy`: a NumPy array per field (velocity as `(z, y, x, 3)`), `vdb`: one OpenVDB file per frame, `both` |
| `--concurrent` | 2 | simulations stepped at once |
| `--overlap` | off | keep two steps of each simulation in flight (see below) |
| `--seed` | 1 | base seed; run *i* uses `seed × 100003 + i` |
| `--out` | `out` | output directory |

## From Python

[python/dcgrid_batch.py](python/dcgrid_batch.py) runs batches from Python (standard library, and numpy to load the fields): it writes scenes as JSON, runs this script with Node, and loads each run's fields as memory-mapped arrays. [python/sweep.py](python/sweep.py) sweeps a crosswind from 0 to 40 m/s with scenes written in Python:

```python
import dcgrid_batch
runs = dcgrid_batch.run("out/sweep", scenes=[plume(w) for w in [0, 10, 20, 30, 40]], steps=150, every=50)
density = runs[0].frames[150]["density"]   # (z, y, x) float32
```

## Output

`out/run_0000/meta.json` (the seed, the simulation description, emitter and obstacles) and `00020_density.npy`, `00020_velocity.npy`, … or `00020.vdb`. In Python, `np.load("out/run_0000/00200_density.npy")` gives a `(z, y, x)` float32 array.

**Reproducibility.** The adaptive grid applies its refinement scores when they have been read back to the CPU. By default each step waits for the one before, so every run adapts on the same steps and a seed reproduces its fields exactly, whatever `--concurrent` is. Other simulations keep the GPU busy during each wait. With `--overlap`, two steps of a simulation are in flight, and GPU timing decides when the grid adapts. The same seed then gives fields that differ by a few percent between invocations (total smoke mass by up to 5% in our runs).

**Throughput** on an Apple M1, 8 runs of 200 steps, fields written once:

Measured with plume scenes only (before weather scenes were added):

| Resolution | Waiting, 1 at a time | Waiting, 2 at a time | Waiting, 4 at a time | `--overlap`, 2 at a time |
|---|---:|---:|---:|---:|
| 64³ | 234 steps/s | 537 steps/s | 662 steps/s | 573 steps/s |
| 128³ | 95 steps/s | 105 steps/s | 98 steps/s | 119 steps/s |

A frame of density and velocity at 64³ is 4 MiB as NumPy arrays.
