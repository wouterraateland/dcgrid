"""Drive examples/batch from Python: write scenes, run them on the GPU, load the fields as arrays.

    import dcgrid_batch
    runs = dcgrid_batch.run("out", runs=16, steps=200, every=20)        # random scenes
    runs = dcgrid_batch.run("out", scenes=[...], steps=200)             # your own scenes
    density = runs[0].frames[200]["density"]                           # (z, y, x) float32

Scenes are dicts in the shape of the meta.json each run writes (see the Scenario interface in
../src/main.ts). The simulation runs in Node (22.18 or later) with the dcgrid package; run
`npm install` in examples/batch first. Loading needs numpy.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parent.parent


@dataclass
class Run:
    """One run: its scenario (meta.json) and its fields per written step, loaded on first access."""

    path: Path
    meta: dict

    @property
    def frames(self) -> dict[int, dict[str, "object"]]:
        import numpy as np

        frames: dict[int, dict[str, object]] = {}
        for f in sorted(self.path.glob("*_*.npy")):
            step, field = f.stem.split("_", 1)
            # Memory-mapped: only the parts used are read
            frames.setdefault(int(step), {})[field] = np.load(f, mmap_mode="r")
        return frames

    @property
    def vdb_files(self) -> list[Path]:
        return sorted(self.path.glob("*.vdb"))


def run(
    out: str | Path,
    scenes: list[dict] | None = None,
    *,
    runs: int = 8,
    kinds: str = "plume,weather",
    steps: int = 200,
    every: int = 20,
    res: int = 64,
    fields: list[str] | None = None,
    format: str = "npy",
    concurrent: int = 2,
    seed: int = 1,
) -> list[Run]:
    """Runs scenes (or `runs` random ones of `kinds`) and returns them, loaded with `load`."""
    node = shutil.which("node")
    if not node:
        raise RuntimeError("dcgrid_batch needs Node 22.18 or later on the PATH")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    args = [node, str(EXAMPLE / "src" / "main.ts"), "--out", str(out), "--steps", str(steps), "--every", str(every),
            "--format", format, "--concurrent", str(concurrent)]
    if scenes is not None:
        (out / "scenes.json").write_text(json.dumps(scenes, indent=2))
        args += ["--scenes", str(out / "scenes.json")]
    else:
        args += ["--runs", str(runs), "--kinds", kinds, "--res", str(res), "--seed", str(seed)]
    if fields:
        args += ["--fields", ",".join(fields)]
    subprocess.run(args, cwd=EXAMPLE, check=True)
    return load(out)


def load(out: str | Path) -> list[Run]:
    """The runs in an output directory, in order."""
    return [Run(d, json.loads((d / "meta.json").read_text())) for d in sorted(Path(out).glob("run_*"))]
