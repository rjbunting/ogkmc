"""Local quasi-Newton stationarity checks, independently of the NEB tangent."""

import argparse
import json
import numpy as np
from ase.io import read, write
from audit import distances, energy, fmax
from study import ROOT, calculator
from tighten_peak import SEEDS, modes


def initial_hessian(top, mobile, h=0.01):
    # Exact finite differences for displacements of O, O and H (including
    # the response of the mobile slab), diagonal initial Pd approximation.
    size = 3 * len(mobile)
    H = 6.0 * np.eye(size)
    for j, v in enumerate(np.eye(9)):
        forces = []
        for sign in (-1, 1):
            trial = top.copy()
            trial.calc = top.calc
            trial.positions[-3:] += sign * h * v.reshape(3, 3)
            forces.append(trial.get_forces()[mobile].astype(float).ravel())
        H[:, j - 9] = (forces[0] - forces[1]) / (2 * h)
    H[-9:, :-9] = H[:-9, -9:].T
    return 0.5 * (H + H.T)


def update(H, s, y):
    # Bofill interpolation between the symmetric rank-one and Powell updates.
    w = y - H @ s
    ss = s @ s
    ww = w @ w
    if min(ss, ww) < 1.0e-16:
        return H
    a = w @ s
    weight = a * a / (ss * ww)
    psb = (np.outer(w, s) + np.outer(s, w) - a / ss * np.outer(s, s)) / ss
    return H + a / (ss * ww) * np.outer(w, w) + (1.0 - weight) * psb


def solve(seed, order):
    folder = ROOT / "force_results" / f"{seed}_order{order}"
    folder.mkdir(parents=True, exist_ok=False)
    band = read(ROOT / SEEDS[seed], ":")
    p = int(energy(band)[1:-1].argmax()) + 1
    ref = band[p]
    x = ref.copy()
    calc = x.calc = calculator("cpu")
    mobile = np.setdiff1d(np.arange(len(x)), x.constraints[0].get_indices())
    H = initial_hessian(x, mobile)
    best = None
    old_f = old_pos = None
    for step in range(101):
        f = x.get_forces()[mobile].ravel().astype(float)
        pos = x.positions[mobile].ravel()
        if old_pos is not None:
            H = update(H, pos - old_pos, old_f - f)
        vals, V = np.linalg.eigh(H)
        row = dict(
            step=step,
            calls=calc.count,
            fmax=fmax(f.reshape(-1, 3)),
            max_shift=float(distances(ref, x).max()),
            relative=float(x.get_potential_energy() - band[0].get_potential_energy()),
            approx=vals[:4].tolist(),
        )
        with (folder / "trace.jsonl").open("a") as file:
            print(json.dumps(row), file=file)
        print(row, flush=True)
        if best is None or row["fmax"] < best["fmax"]:
            best = row
            write(folder / "peak.extxyz", x)
        if row["fmax"] < 0.003 or row["max_shift"] > 1.2 or step == 100:
            break
        d = np.maximum(abs(vals), 0.15)
        d[:order] *= -1
        dx = (V @ ((V.T @ f) / d)).reshape(-1, 3)
        old_f = f
        old_pos = pos
        x.positions[mobile] += dx * min(1.0, 0.045 / fmax(dx))
    peak = read(folder / "peak.extxyz")
    result = dict(
        seed=seed,
        order=order,
        best=best,
        last=row,
        converged=best["fmax"] < 0.003,
        final=modes(peak, calc, 0.01),
    )
    result["calls"] = calc.count
    print(
        "final", result["final"]["values"][:4], result["final"]["imaginary_cm_inverse"], flush=True
    )
    (folder / "check.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", choices=SEEDS)
    parser.add_argument("order", type=int, choices=[1, 2])
    args = parser.parse_args()
    solve(args.seed, args.order)
