"""Local saddle refinement with separate OOH rotations, stretches and bending."""

import argparse
import json
import numpy as np
from ase.io import read, write
from scipy.spatial.transform import Rotation
from audit import fmax, distances, energy
from local_modes import initial_hessian, update
from study import calculator, ROOT
from tighten_peak import modes, SEEDS


def chart(ref):
    origin = ref.positions[-3]
    a, b = np.diff(ref.positions[-3:], axis=0)
    ra, rb = np.linalg.norm(a), np.linalg.norm(b)
    u = a / ra
    angle = np.arccos(u @ b / rb)
    v = (b / rb - u * np.cos(angle)) / np.sin(angle)

    def positions(q):
        p = origin + q[:3]
        rot = Rotation.from_rotvec(q[3:6])
        b = angle + q[8]
        o = p + (ra + q[6]) * rot.apply(u)
        h = o + (rb + q[7]) * rot.apply(np.cos(b) * u + np.sin(b) * v)
        return np.array([p, o, h])

    return positions


def jacobian(position, q):
    step = 1.0e-5
    return np.column_stack(
        [((position(q + e) - position(q - e)) / (2 * step)).ravel() for e in np.eye(9) * step]
    )


def solve(order):
    folder = ROOT / "force_results" / f"rotation{order}"
    folder.mkdir(exist_ok=False, parents=True)
    band = read(ROOT / SEEDS["retained"], ":")
    ref = band[1]
    x = ref.copy()
    calc = x.calc = calculator("cpu")
    mobile = np.setdiff1d(np.arange(len(x)), x.constraints[0].get_indices())
    pd = mobile[:-3]
    q = np.zeros(3 * len(mobile))
    cart = chart(ref)

    def geometry(q):
        x.positions[pd] = ref.positions[pd] + q[:-9].reshape(-1, 3)
        x.positions[-3:] = cart(q[-9:])
        J = np.eye(len(q))
        J[-9:, -9:] = jacobian(cart, q[-9:])
        return J

    # Include the gradient-dependent term in the coordinate transformation.
    J = geometry(q)
    H = J.T @ initial_hessian(x, mobile) @ J
    F = x.get_forces()[-3:].ravel()
    H[-9:, -9:] -= np.column_stack(
        [(jacobian(cart, e) - jacobian(cart, -e)).T @ F / 0.0002 for e in np.eye(9) * 0.0001]
    )
    H = 0.5 * (H + H.T)
    best = None
    old_q = old_f = None
    for step in range(81):
        J = geometry(q)
        physical = x.get_forces()[mobile].astype(float)
        f = J.T @ physical.ravel()
        if old_q is not None:
            H = update(H, q - old_q, old_f - f)
        vals, V = np.linalg.eigh(H)
        row = dict(
            step=step,
            calls=calc.count,
            fmax=fmax(physical),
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
        if row["fmax"] <= 0.003 or row["max_shift"] > 1.25 or step == 80:
            break
        d = np.maximum(abs(vals), 0.065)
        d[:order] *= -1
        dq = V @ ((V.T @ f) / d)
        old_f = f
        old_q = q
        q = q + dq * min(1.0, 0.06 / fmax((J @ dq).reshape(-1, 3)))
    peak = read(folder / "peak.extxyz")
    result = dict(
        seed="retained",
        order=order,
        best=best,
        last=row,
        converged=best["fmax"] <= 0.003,
        final=modes(peak, calc, 0.01),
    )
    result["calls"] = calc.count
    print(
        "final", result["final"]["values"][:4], result["final"]["imaginary_cm_inverse"], flush=True
    )
    (folder / "check.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("order", type=int, choices=[1, 2])
    solve(parser.parse_args().order)
