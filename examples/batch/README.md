# Batch example

Many simulations with randomized scenes, their fields written to disk: training data for neural surrogates, or volumes to render offline. The [`dcgrid`](../../js) package runs in Node on Dawn (the [`webgpu`](https://www.npmjs.com/package/webgpu) package), so this needs a GPU but no browser ([src/main.ts](src/main.ts)).

```sh
npm install   # links ../../js; build it first with `npm run build --prefix ../../js`
npm start -- --runs 16 --steps 200 --every 20 --res 64 --format npy --out out
```

Each run is a plume of smoke rising through a 6.4 km box past up to three spheres, in a crosswind through the x faces. It enters through an inflow disk in the floor or from a source ball. Its buoyancy, vorticity confinement, dissipation and advection scheme vary too. The scene comes from the run's seed, so the same seed gives the same run. Change `scenario()` and `applyScenario()` to generate your own.

| Option | Default | |
|---|---|---|
| `--runs` | 8 | simulations |
| `--steps` | 200 | steps per simulation |
| `--every` | 20 | write the fields every this many steps (and after the last) |
| `--res` | 64 | cells along each axis |
| `--fields` | `density,velocity` | any of `density`, `velocity`, `fluidity`, `cell_size` |
| `--format` | `npy` | `npy`: a NumPy array per field (velocity as `(z, y, x, 3)`), `vdb`: one OpenVDB file per frame, `both` |
| `--concurrent` | 2 | simulations stepped at once |
| `--overlap` | off | keep two steps of each simulation in flight (see below) |
| `--seed` | 1 | base seed; run *i* uses `seed × 100003 + i` |
| `--out` | `out` | output directory |

Output: `out/run_0000/meta.json` (the seed, the simulation description, emitter and obstacles) and `00020_density.npy`, `00020_velocity.npy`, … or `00020.vdb`. In Python, `np.load("out/run_0000/00200_density.npy")` gives a `(z, y, x)` float32 array.

**Reproducibility.** The adaptive grid applies its refinement scores when they have been read back to the CPU. By default each step waits for the one before, so every run adapts on the same steps and a seed reproduces its fields exactly, whatever `--concurrent` is. Other simulations keep the GPU busy during each wait. With `--overlap`, two steps of a simulation are in flight, and GPU timing decides when the grid adapts. The same seed then gives fields that differ by a few percent between invocations (total smoke mass by up to 5% in our runs).

**Throughput** on an Apple M1, 8 runs of 200 steps, fields written once:

| Resolution | Waiting, 1 at a time | Waiting, 2 at a time | Waiting, 4 at a time | `--overlap`, 2 at a time |
|---|---:|---:|---:|---:|
| 64³ | 234 steps/s | 537 steps/s | 662 steps/s | 573 steps/s |
| 128³ | 95 steps/s | 105 steps/s | 98 steps/s | 119 steps/s |

A frame of density and velocity at 64³ is 4 MiB as NumPy arrays.
