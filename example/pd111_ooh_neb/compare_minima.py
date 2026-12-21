"""Tighten two relaxed poses before deciding whether they are distinct."""

import argparse
import json
from pathlib import Path

import numpy as np
from ase.io import read, write
from ase.optimize import LBFGS
from audit import distances, fmax
from study import calculator


def compare(first, second, output, calc, *, fmax_target=0.01):
    if not np.isfinite(fmax_target) or fmax_target <= 0:
        raise ValueError("Expected a positive force target")
    output.mkdir(parents=True, exist_ok=False)
    if (
        not np.array_equal(first.numbers, second.numbers)
        or not np.allclose(first.cell, second.cell)
        or not np.array_equal(first.constraints[0].index, second.constraints[0].index)
    ):
        raise ValueError("Mismatched structures")
    d0 = float(distances(first, second).max())
    rows = []
    for label, atoms in [("reference", first), ("probe", second)]:
        atoms.calc = calc
        opt = LBFGS(atoms, logfile=None, maxstep=0.04, alpha=40)
        converged = opt.run(fmax=fmax_target, steps=55)
        rows.append(
            dict(
                role=label,
                steps=opt.nsteps,
                converged=bool(converged),
                energy=float(atoms.get_potential_energy()),
                fmax=fmax(atoms.get_forces()),
            )
        )
        write(output / (label + ".extxyz"), atoms)
        print(rows[-1], flush=True)
    d = float(distances(first, second).max())
    diff = abs(rows[1]["energy"] - rows[0]["energy"])
    report = dict(
        fmax_target=fmax_target,
        poses=rows,
        initial_distance=d0,
        final_distance=d,
        energy_difference=diff,
        calls=calc.count,
        match=all(r["converged"] for r in rows) and d < 0.25 and diff < 0.01,
    )
    (output / "check.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--first-index", type=int, default=-1)
    parser.add_argument("--fmax", type=float, default=0.01)
    args = parser.parse_args()
    compare(
        read(args.reference, args.first_index),
        read(args.probe, -1),
        args.output,
        calculator(args.device),
        fmax_target=args.fmax,
    )
