"""Propose a new local endpoint pair from independent downhill checks.

Use the same model, mapping and slab. A relaxation off the supplied band
can lead to another basin. Preserve the original path for comparison.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from ase.io import write
from audit import check_layout, distances, energy, fmax, load_path, summarize

from ogkmc.sites.stability.anchored import BandSettings


def propose(folder, checks):
    job, leaves = summarize(folder)
    settings = BandSettings(**json.loads((folder / "settings.json").read_text())["effective"])
    if job["stopped"] or len(leaves) != 1 or leaves[0]["status"] != "converged":
        raise ValueError("Require one completed local segment")
    label = leaves[0]["segment"]
    path = load_path(folder, label)
    events = [json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()]
    segment = next(
        r for r in reversed(events) if r.get("label") == label and r.get("status") == "converged"
    )
    results = json.loads((checks / "flanks.json").read_text())
    if (results["job"], results["segment"]) != (folder.name, label):
        raise ValueError("Flank checks belong to another search")
    old = energy(path)
    changed = []
    for side, index in (("left", 0), ("right", -1)):
        row = results[side]
        [candidate] = load_path(checks, side)
        check_layout([candidate], path[0], checks)
        gap = float(distances(candidate, path[index]).max())
        force = fmax(candidate.get_forces())
        e = candidate.get_potential_energy()
        if not np.allclose(
            [gap, force, e - old[index]],
            [row["max_distance_A"], row["force"], row["delta_eV"]],
            rtol=0,
            atol=1e-6,
        ):
            raise ValueError(f"Inconsistent {side} minimum")
        if (
            gap > settings.pose_tol
            and row["midpoint_drop_eV"] > 0
            and force <= 0.8 * settings.fmax
            and e < max(old) - settings.prominence
            and e < max(old) - row["midpoint_drop_eV"]
            and distances(candidate, path[-1 if index == 0 else 0]).max() > settings.pose_tol
        ):
            path[index] = candidate
            changed.append(side)
    return path, segment["springs"], changed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("checks", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    path, springs, changed = propose(args.folder, args.checks)
    if not changed:
        parser.exit(message="No distinct, force-converged endpoint found.\n")
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "cold_flanks.extxyz", [path[0], path[-1]], write_results=False)
    write(args.output / "same_mesh.extxyz", path, write_results=False)
    print(json.dumps(dict(changed=changed, initial_springs=springs)))
