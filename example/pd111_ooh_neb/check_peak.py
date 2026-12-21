"""Check local curvature and both downhill connections of an OOH candidate."""

import argparse
import json
from pathlib import Path

import numpy as np
from ase.geometry import find_mic
from ase.io import read, write
from ase.optimize import FIRE, LBFGS
from audit import distances, energy, fmax
from study import calculator


def curvature(top, calc, h):
    """Central force differences for the last three atoms, holding the rest fixed."""
    cart = []
    for axis in np.eye(9):
        forces = []
        for sign in (-1, 1):
            test = top.copy()
            test.positions[-3:] += sign * h * axis.reshape(3, 3)
            test.calc = calc
            forces.append(test.get_forces()[-3:].ravel())
        cart.append((forces[0] - forces[1]) / (2 * h))
    mat = np.asarray(cart)
    values, modes = np.linalg.eigh((mat + mat.T) / 2)
    return mat, values, modes


def check(path, folder, calc, optimizer):
    images = read(path, ":")
    p = 1 + int(np.argmax(energy(images)[1:-1]))
    top = images[p]
    if top.get_chemical_symbols()[-3:] != ["O", "O", "H"] or fmax(top.get_forces()) > 0.05:
        raise ValueError("Expected a converged OOH candidate")
    folder.mkdir(parents=True, exist_ok=False)
    begin = calc.count
    h = 0.01
    mat, values, modes = curvature(top, calc, h)
    # Orient the softest Cartesian direction toward the next path image.
    tangent = find_mic(images[p + 1].positions - images[p - 1].positions, top.cell, top.pbc)[0][
        -3:
    ].ravel()
    mode = modes[:, 0].copy()
    if mode @ tangent < 0:
        mode *= -1
    row = dict(
        input=f"{path.parent.name}/{path.name}",
        displacement=h,
        eigenvalues_eV_A2=values.tolist(),
        mode=mode.tolist(),
        tangent_overlap=float(mode @ tangent / np.linalg.norm(tangent)),
        antisymmetric_norm=float(np.linalg.norm(mat - mat.T) / 2),
        kick=0.18,
        optimizer=optimizer,
    )
    print(row, flush=True)
    for sign, side, ref in ((-1, "left", images[0]), (1, "right", images[-1])):
        atoms = top.copy()
        atoms.positions[-3:] += sign * row["kick"] * mode.reshape(3, 3)
        atoms.calc = calc
        drop = top.get_potential_energy() - atoms.get_potential_energy()
        if optimizer == "fire":
            solver = FIRE(
                atoms, dt=0.10, dtmax=0.18, maxstep=0.05, downhill_check=True, logfile=None
            )
        else:
            solver = LBFGS(atoms, alpha=20, maxstep=0.12, logfile=None)
        converged = solver.run(fmax=0.04, steps=120 if optimizer == "fire" else 80)
        write(folder / (side + ".extxyz"), atoms)
        dmax = float(distances(atoms, ref).max())
        row[side] = dict(
            steps=solver.nsteps,
            fmax=fmax(atoms.get_forces()),
            kick_drop_eV=float(drop),
            OH_A=atoms.get_distance(-2, -1, mic=True),
            max_delta_A=dmax,
            delta_eV=float(atoms.get_potential_energy() - ref.get_potential_energy()),
            matched=bool(converged and dmax <= 0.25 and drop > 0),
        )
        print(side, row[side], flush=True)
    row["calls"] = calc.count - begin
    row["passed"] = bool(
        np.sum(values < 0) == 1 and row["left"]["matched"] and row["right"]["matched"]
    )
    (folder / "check.json").write_text(json.dumps(row, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/ooh_neb/checks"))
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--optimizer", default="lbfgs", choices=["fire", "lbfgs"])
    args = parser.parse_args()
    calc = calculator(args.device)
    for path in args.paths:
        stem = path.name.removesuffix(".gz").removesuffix(".extxyz")
        check(path, args.output / (path.parent.name + "_" + stem), calc, args.optimizer)
