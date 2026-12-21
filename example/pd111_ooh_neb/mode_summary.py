"""Audit the saddle-polishing trials and convert OOH curvatures to wavenumbers."""

import csv
import json
from pathlib import Path
import numpy as np
from ase import units
from ase.io import read

ROOT = Path(__file__).resolve().parent


def summarize(folder):
    data = json.loads((folder / "check.json").read_text())
    x = read(folder / "peak.extxyz")
    forces = x.get_forces()
    H = np.array(data["final"]["hessian"])
    assert np.allclose(np.linalg.eigvalsh(H), data["final"]["values"], atol=1.0e-5)
    masses = np.repeat(x.get_masses()[-3:], 3)
    values, vectors = np.linalg.eigh(H / np.sqrt(masses[:, None] * masses[None, :]))
    imaginary = (
        np.sqrt(-values[values < 0])
        * units._hbar
        * 1.0e10
        / np.sqrt(units._e * units._amu)
        / units.invcm
    )
    assert np.allclose(imaginary, data["final"]["imaginary_cm_inverse"])
    hydrogen = (vectors[-3:, values < 0] ** 2).sum(axis=0)
    best = data["best"]
    fixed = folder.name.endswith("_fixed")
    norm = np.linalg.norm(forces, axis=1)
    assert abs(max(norm[-3:] if fixed else norm) - best["fmax"]) < 1.0e-6
    return dict(
        run=folder.name,
        calls=data["calls"],
        step=best.get("step", ""),
        fixed_slab=fixed,
        maximum_mobile_force=norm.max(),
        OOH_maximum_force=norm[-3:].max(),
        Pd_maximum_force=norm[:-3].max(),
        shift_A=best["max_shift"],
        first=data["final"]["values"][0],
        second=data["final"]["values"][1],
        imaginary_cm_inverse=" ".join(f"{v:.3f}" for v in imaginary),
        H_mass_fraction=" ".join(f"{v:.5f}" for v in hydrogen),
        neg_modes=len(imaginary),
        relative_eV=best["relative"],
    )


if __name__ == "__main__":
    out = ROOT / "force_results"
    rows = [summarize(d.parent) for d in sorted(out.glob("*/check.json"))]
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            row["run"],
            round(row["maximum_mobile_force"], 5),
            row["imaginary_cm_inverse"],
            row["H_mass_fraction"],
        )
