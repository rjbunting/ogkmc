"""Optional independent check of pose sensitivity after the force benchmarks."""

import argparse
from pathlib import Path

from ase.io import write
from ase.optimize import LBFGS
from audit import HERE, distances, fmax, load_path
from compare_speed import write_rows
from study import calculator

SOURCES = {
    "old_left": ("early_results/ooh_other", "APPP", 0),
    "new_left": ("reuse_results/ooh_other", "APP", 0),
    "old_right": ("early_results/ooh_other", "APPP", -1),
    "new_right": ("reuse_results/ooh_other", "APP", -1),
}


def original(key):
    folder, label, end = SOURCES[key]
    return load_path(HERE / folder, label)[end]


def tight(folder, key):
    if key == "old_right":
        return load_path(HERE / "early_trials/products/continued", "adaptive")[0]
    return load_path(folder, key)[0]


def relax(folder, key):
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / (key + ".extxyz")
    if out.exists():
        raise FileExistsError(out)
    a = original(key).copy()
    a.calc = calculator("cpu")
    opt = LBFGS(a, alpha=40, maxstep=0.04, logfile=None)
    ok = opt.run(fmax=0.01, steps=70)
    force = fmax(a.get_forces())
    a.info["diagnostic_calls"] = a.calc.count
    write(out, a)
    print(key, ok, force, a.calc.count)


def summarize(folder):
    for side in ("left", "right"):
        old, new = "old_" + side, "new_" + side
        a, b = original(old), original(new)
        c, d = tight(folder, old), tight(folder, new)
        yield dict(
            side=side,
            initial_gap_A=distances(a, b).max(),
            final_gap_A=distances(c, d).max(),
            old_force=fmax(c.get_forces()),
            new_force=fmax(d.get_forces()),
            delta_eV=d.get_potential_energy() - c.get_potential_energy(),
            relaxation_calls=int(c.info.get("diagnostic_calls", 0)) + int(d.info["diagnostic_calls"]),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=HERE / "release_trials/poses")
    p.add_argument("--run", choices=["old_left", "new_left", "new_right"])
    args = p.parse_args()
    if args.run:
        relax(args.folder, args.run)
    else:
        write_rows(args.folder / "comparison.csv", list(summarize(args.folder)))
