"""Optional post-study comparison of the two independently obtained product poses."""

import argparse
import json
from pathlib import Path

from ase.io import write
from ase.optimize import LBFGS
from audit import HERE, distances, fmax, load_path
from study import calculator


def tighten(output):
    output.mkdir(parents=True, exist_ok=False)
    calc = calculator("cpu")
    table = {}
    poses = []
    for label, file in (("previous", "OO-H"), ("adaptive", "OO-H-adaptive")):
        source = load_path(HERE / "candidates", file)[-1]
        pose = source.copy()
        pose.calc = calc
        before = calc.count
        opt = LBFGS(pose, alpha=40, maxstep=0.04, logfile=None)
        ok = opt.run(fmax=0.01, steps=55)
        write(output / (label + ".extxyz"), pose)
        poses.append(pose)
        table[label] = dict(
            converged=bool(ok),
            calls=calc.count - before,
            force=fmax(pose.get_forces()),
            shift_A=float(distances(pose, source).max()),
            drop_eV=source.get_potential_energy() - pose.get_potential_energy(),
        )
        print(label, table[label], flush=True)
    table["separation_A"] = float(distances(*poses).max())
    table["difference_eV"] = poses[1].get_potential_energy() - poses[0].get_potential_energy()
    (output / "comparison.json").write_text(json.dumps(table, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    tighten(parser.parse_args().output)
