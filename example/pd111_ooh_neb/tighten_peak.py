"""Tighten a single climbing image between its saved neighbors, then recheck curvature."""

import argparse
import json
from pathlib import Path

import numpy as np
from ase.io import read, write
from ase.mep import NEB
from ase.optimize import BFGS
from ase import units
from audit import distances, energy, fmax
from check_peak import curvature
from study import ROOT, calculator

SEEDS = {
    "retained": "peak_results/retain_soft_dense_motion/AP.extxyz.gz",
    "previous": "results/motion_peak/A.extxyz.gz",
    "displaced": "mode_results/against/A.extxyz",
}


def modes(atoms, calc, h):
    mat, values, vectors = curvature(atoms, calc, h)
    H = (mat.astype(float) + mat.T.astype(float)) * 0.5
    inv = np.repeat(atoms.get_masses()[-3:] ** -0.5, 3)
    mass_values = np.linalg.eigvalsh(inv[:, None] * H * inv[None, :])
    wn = (
        np.sqrt(np.abs(mass_values) * units._e / units._amu) * 1.0e10 / (2 * np.pi * units._c * 100)
    )
    return dict(
        displacement=h,
        hessian=H.tolist(),
        values=values.tolist(),
        imaginary_cm_inverse=wn[mass_values < 0].tolist(),
        forces_along_modes=(vectors.T @ atoms.get_forces()[-3:].ravel()).tolist(),
    )


def tighten(seed, calc, folder):
    folder.mkdir(exist_ok=False, parents=True)
    band = read(ROOT / SEEDS[seed], ":")
    peak = int(energy(band)[1:-1].argmax()) + 1
    ref = band[peak]
    top = ref.copy()
    top.calc = calc
    local = NEB([band[peak - 1], top, band[peak + 1]], method="improvedtangent", climb=True)
    opt = BFGS(local, alpha=25, maxstep=0.04, logfile=None)
    best = None
    for step in range(121):
        ci = fmax(local.get_forces())
        physical = fmax(top.get_forces())
        row = dict(
            step=step,
            calls=calc.count,
            fmax=physical,
            ci=ci,
            max_shift=float(distances(ref, top).max()),
            energy=top.get_potential_energy(),
            relative=float(top.get_potential_energy() - band[0].get_potential_energy()),
        )
        with (folder / "trace.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        print(row, flush=True)
        if best is None or max(physical, ci) < max(best["ci"], best["fmax"]):
            best = row
            write(folder / "peak.extxyz", top)
        if (
            max(physical, ci) <= 0.004
            or step == 120
            or row["max_shift"] > 1.2
            or min(row["energy"] - local.energies[[0, -1]]) <= 0
        ):
            break
        opt.step()
    candidate = read(folder / "peak.extxyz")
    data = dict(
        source=SEEDS[seed],
        initial_peak=peak,
        best=best,
        last=row,
        converged=max(best["ci"], best["fmax"]) <= 0.004,
        final=modes(candidate, calc, 0.01),
    )
    print("final", data["final"]["values"][:4], data["final"]["imaginary_cm_inverse"], flush=True)
    data["initial"] = modes(ref, calc, 0.01)
    data["calls"] = calc.count
    (folder / "check.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", choices=SEEDS)
    parser.add_argument("--out", type=Path, default=ROOT / "force_results")
    args = parser.parse_args()
    tighten(args.seed, calculator("cpu"), args.out / args.seed)
