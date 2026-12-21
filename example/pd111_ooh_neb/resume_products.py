"""Continue only unfinished product diagnostics from their saved coordinates."""

import argparse
import json
from pathlib import Path

from ase.io import write
from ase.optimize import LBFGS

from audit import distances, fmax, load_path
from study import calculator


def resume(folder):
    output = folder / "continued"
    output.mkdir(exist_ok=False)
    original = json.loads((folder / "comparison.json").read_text())
    calc = calculator("cpu")
    table = {}
    poses = []
    for label in ("previous", "adaptive"):
        [pose] = load_path(folder, label)
        before = calc.count
        if not original[label]["converged"]:
            pose.calc = calc
            LBFGS(pose, alpha=40, maxstep=0.04, logfile=None).run(fmax=0.01, steps=40)
        write(output / (label + ".extxyz"), pose)
        poses.append(pose)
        table[label] = dict(force=fmax(pose.get_forces()), calls=calc.count - before)
    table["separation_A"] = float(distances(*poses).max())
    table["difference_eV"] = poses[1].get_potential_energy() - poses[0].get_potential_energy()
    (output / "comparison.json").write_text(json.dumps(table, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    resume(parser.parse_args().folder)
