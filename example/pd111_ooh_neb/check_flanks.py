"""Relax both neighboring midpoints of a force-converged, mesh-checked peak.

This checks which basins nearby samples reach. It is not a saddle-order test.
"""

import argparse
import json
from pathlib import Path

from ase.io import write
from ase.optimize import LBFGS
from audit import distances, fmax, load_path, summarize
from study import calculator

from ogkmc.sites.stability.anchored import bisect_neb_path


def check(folder, output, calc, *, use_images=False):
    job, leaves = summarize(folder)
    if job["stopped"] or len(leaves) != 1 or not job["mesh_checks"]:
        raise ValueError("Expected a completed, mesh-checked peak search")
    [leaf] = leaves
    if (
        leaf["status"] != "converged"
        or max(leaf[k] for k in ("neb_fmax", "ts_fmax", "endpoint_fmax")) > 0.05 + 1e-6
    ):
        raise ValueError("Expected a force-converged candidate")
    path = load_path(folder, leaf["segment"])
    probe = bisect_neb_path(path)
    i = leaf["peak"]
    output.mkdir(parents=True, exist_ok=False)
    results = dict(job=job["job"], segment=leaf["segment"], screen=leaf["checks"])
    for side, step, ref in (("left", -1, path[0]), ("right", 1, path[-1])):
        start = calc.count
        index = 2 * i + step
        if use_images and 0 < i + step < len(path) - 1:
            index += step
        trial = probe[index]
        trial.calc = calc
        drop = path[i].get_potential_energy() - trial.get_potential_energy()
        solver = LBFGS(trial, alpha=20, maxstep=0.12, logfile=None)
        ok = solver.run(fmax=0.04, steps=60)
        gap = float(distances(trial, ref).max())
        write(output / (side + ".extxyz"), trial)
        results[side] = dict(
            probe_index=index,
            calls=calc.count - start,
            force=fmax(trial.get_forces()),
            midpoint_drop_eV=drop,
            delta_eV=trial.get_potential_energy() - ref.get_potential_energy(),
            max_distance_A=gap,
            pair_A=trial.get_distance(-2, -1, mic=True),
            matched=bool(ok and gap <= 0.25 and drop > 0),
        )
        print(folder.name, side, results[side], flush=True)
    (output / "flanks.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--images",
        action="store_true",
        help="Start from adjacent optimized interiors where available instead of midpoints",
    )
    args = parser.parse_args()
    calc = calculator("cpu")
    for folder in args.folders:
        check(folder, args.output / folder.name, calc, use_images=args.images)
