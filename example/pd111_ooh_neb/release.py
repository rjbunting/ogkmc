"""Seed a second CI search along a transverse instability in intact OOH."""

import argparse
import json
from pathlib import Path
import numpy as np
from ase.io import write
from audit import HERE, load_path
from study import calculator, run
from transverse import probe


def seed(sign):
    # This is an OOH reorientation. Keep both covalent bond lengths in the
    # trial pose to avoid the large stretch energy of a Cartesian kick.
    src = HERE / "peak_results" / "checks" / "transverse"
    info = json.loads((src / "curvature.json").read_text())
    band = load_path(HERE / "peak_results" / "retain_soft_dense_motion", "AP")
    p = info["peak"]
    ref = band[p]
    new = ref.copy()
    new.positions[-3:] += sign * 0.30 * np.asarray(info["mode"])
    for i, j in ((-3, -2), (-2, -1)):
        vec = new.get_distance(i, j, mic=True, vector=True)
        new.positions[j] += (ref.get_distance(i, j, mic=True) / np.linalg.norm(vec) - 1) * vec
    band[p] = new
    return [im.copy() for im in band]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["along", "against"])
    parser.add_argument("--output", type=Path, default=HERE / "mode_results")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    label = "ooh_rotate_" + args.name
    source = HERE / "inputs" / (label + ".extxyz")
    if args.prepare:
        if source.exists():
            parser.error(f"{source} already exists")
        write(source, seed(1 if args.name == "along" else -1), write_results=False)
    else:
        spec = dict(
            input=label,
            reaction="O2+H",
            budget=135,
            settings=dict(
                scope="highest",
                start_climbing=True,
                alpha=40.0,
                maxstep=0.04,
                steps=45,
                verify_mesh=True,
                dynamic=True,
            ),
        )
        calc = calculator("cpu")
        folder = args.output / args.name
        run(folder, spec, calc, "cpu")
        last = json.loads((folder / "trace.jsonl").read_text().splitlines()[-1])
        calc.budget = None
        if last["complete"]:
            probe(
                folder / (last["leaves"][0] + ".extxyz"),
                args.output / "checks" / args.name,
                calc,
                h=0.01,
            )
