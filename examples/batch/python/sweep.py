"""A parameter sweep written in Python: the same plume in crosswinds from 0 to 40 m/s, past one
sphere, then how far downwind the smoke ends up. Run from examples/batch: python3 python/sweep.py"""
import numpy as np

import dcgrid_batch

RES, CELL = 64, 100.0  # 64³ cells of 100 m


def plume(wind: float) -> dict:
    """A scene in the shape meta.json records (positions and sizes in meters, y up)."""
    extent = RES * CELL
    return {
        "seed": 0,
        "kind": "plume",
        "desc": {
            "size": [RES, RES, RES],
            "cellSize": CELL,
            "maxBlocks": RES**3 // 128,
            "criterion": "density",
            "densityBuoyancy": 5,
            "faces": {
                "-x": {"type": "inflow", "velocity": [wind, 0, 0], "density": 0},
                "+x": {"type": "outflow"},
                "+y": {"type": "outflow"},
            },
        },
        "emitter": {"kind": "source", "center": [0.3 * extent, 0.15 * extent, 0.5 * extent], "radius": 0.06 * extent, "rate": 1.5, "heat": 0},
        "obstacles": [{"center": [0.5 * extent, 0.5 * extent, 0.5 * extent], "radius": 0.1 * extent, "velocity": [0, 0, 0]}],
        "fields": ["density", "velocity"],
    }


winds = [0, 10, 20, 30, 40]
runs = dcgrid_batch.run("out/sweep", scenes=[plume(w) for w in winds], steps=150, every=50)
for wind, run in zip(winds, runs):
    density = np.asarray(run.frames[150]["density"], dtype=np.float64)
    x = np.arange(RES)[None, None, :]
    print(f"wind {wind:2d} m/s: smoke centred at x = {(density * x).sum() / density.sum() * CELL:5.0f} m, max density {density.max():.4f}")
