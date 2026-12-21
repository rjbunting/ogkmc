"""Test extra unstable directions on an OOH saddle candidate and save displaced trial bands."""

import argparse
import json
from pathlib import Path

import numpy as np
from ase.geometry import find_mic
from ase.io import read, write
from audit import energy, fmax
from check_peak import curvature
from study import calculator


def probe(path, folder, calc, *, h=0.02):
    band = read(path, ":")
    p = int(np.argmax(energy(band)[1:-1])) + 1
    top = band[p]
    if top.get_chemical_symbols()[-3:] != ["O", "O", "H"]:
        raise ValueError("Expect terminal OOH atoms")
    folder.mkdir(parents=True, exist_ok=False)
    start = calc.count
    mat, values, modes = curvature(top, calc, h)
    tangent = find_mic(band[p + 1].positions - band[p - 1].positions, top.cell, top.pbc)[0][
        -3:
    ].ravel()
    overlap = modes.T @ (tangent / np.linalg.norm(tangent))
    info = dict(
        source=f"{path.parent.name}/{path.name}",
        peak=p,
        step=h,
        eigenvalues=values.tolist(),
        antisymmetric_norm=float(np.linalg.norm(mat - mat.T) / 2),
        overlaps=overlap.tolist(),
        physical_force=fmax(top.get_forces()),
        projected_forces=(modes.T @ top.get_forces()[-3:].ravel()).tolist(),
    )
    print(info, flush=True)
    if values[1] < 0 and abs(overlap[0]) > abs(overlap[1]):
        mode = modes[:, 1].reshape(3, 3)
        # Orient the sign toward the force, for reproducible labels.
        if (mode * top.get_forces()[-3:]).sum() < 0:
            mode = -mode
        info.update(mode=mode.tolist(), trials={})
        for name, amp in [("along", 0.20), ("against", -0.20)]:
            trial = [im.copy() for im in band]
            trial[p].positions[-3:] += amp * mode
            trial[p].calc = calc
            delta = trial[p].get_potential_energy() - top.get_potential_energy()
            info["trials"][name] = dict(
                amplitude=amp, delta_eV=delta, fmax=fmax(trial[p].get_forces())
            )
            print(name, info["trials"][name], flush=True)
            write(folder / (name + ".extxyz"), trial, write_results=False)
    info["calls"] = calc.count - start
    (folder / "curvature.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--step", type=float, default=0.02)
    args = parser.parse_args()
    probe(args.path, args.output, calculator("cpu"), h=args.step)
