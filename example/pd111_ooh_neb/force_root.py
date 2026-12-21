"""Solve for zero forces locally, allowing the number of unstable modes to emerge."""

import argparse
import json
import numpy as np
from ase.io import read, write
from scipy.optimize import root
from audit import distances, energy, fmax
from local_modes import initial_hessian
from study import ROOT, calculator
from tighten_peak import SEEDS, modes


class StopSearch(Exception):
    pass


def solve(seed, slab):
    case = ROOT / "force_results" / (seed + ("_mobile" if slab else "_fixed"))
    case.mkdir(parents=True, exist_ok=False)
    band = read(ROOT / SEEDS[seed], ":")
    peak = int(energy(band)[1:-1].argmax()) + 1
    ref = band[peak]
    x = ref.copy()
    calc = x.calc = calculator("cpu")
    mobile = (
        np.setdiff1d(np.arange(len(x)), x.constraints[0].get_indices())
        if slab
        else np.arange(len(x) - 3, len(x))
    )
    data = dict(seed=seed, mobile=len(mobile))

    def move(r):
        x.positions[mobile] = ref.positions[mobile] + r.reshape(-1, 3)

    def residual(r):
        move(r)
        if calc.count >= 105 or distances(ref, x).max() > 0.75:
            raise StopSearch
        forces = x.get_forces()
        row = dict(
            calls=calc.count,
            fmax=fmax(forces[mobile]),
            slab_fmax=fmax(forces[:-3]),
            max_shift=float(distances(ref, x).max()),
            relative=float(x.get_potential_energy() - band[0].get_potential_energy()),
        )
        print(row, flush=True)
        with (case / "trace.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        if "best" not in data or row["fmax"] < data["best"]["fmax"]:
            data["best"] = row
            write(case / "peak.extxyz", x)
        if row["fmax"] <= 0.003:
            raise StopSearch
        return -forces[mobile].ravel().astype(float)

    last = None

    def jac(r):
        nonlocal last
        move(r)
        if last is None or np.linalg.norm(last[0] - r) > 0.025 and calc.count < 85:
            last = (r.copy(), initial_hessian(x, mobile))
        return last[1].copy()

    try:
        z = np.zeros(3 * len(mobile))
        status = root(
            residual,
            z,
            jac=jac,
            method="hybr",
            options=dict(factor=0.06, diag=np.ones_like(z), maxfev=70),
        )
        data["stop"] = status.message
    except StopSearch:
        data["stop"] = "target" if data["best"]["fmax"] <= 0.003 else "guard"
    final = read(case / "peak.extxyz")
    data["final"] = modes(final, calc, 0.01)
    data["calls"] = calc.count
    print("final", data["final"]["values"][:4], data["final"]["imaginary_cm_inverse"], flush=True)
    (case / "check.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", choices=SEEDS)
    parser.add_argument("--mobile", action="store_true")
    args = parser.parse_args()
    solve(args.seed, args.mobile)
