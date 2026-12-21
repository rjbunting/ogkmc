"""Recompute the interrupted OO-H trajectories and the staged restart cost."""

import ast
import json
from pathlib import Path

import numpy as np
from audit import HERE, audit_leaf, check_layout, distances, energy, fmax, load_path
from compare_speed import load, write_rows
from scipy.signal import find_peaks

OUT = HERE / "early_trials"
PILOTS = OUT / "pilots"
BASE = HERE / "rescue_results/ooh_other"


def releases(path, stem, log):
    peak = int(energy(path)[1:-1].argmax()) + 1
    data = {}
    for side, i, j in [("left", 0, peak - 1), ("right", -1, peak + 1)]:
        [pose] = load_path(PILOTS, stem + "_" + side)
        check_layout([pose], path[i], stem)
        shift = float(distances(pose, path[i]).max())
        force = fmax(pose.get_forces())
        value = pose.get_potential_energy()
        if (
            force > 0.040001
            or value > path[j].get_potential_energy() + 1e-6
            or path[j].get_potential_energy() >= path[peak].get_potential_energy()
        ):
            raise ValueError(f"Invalid {side} release for {stem}")
        last = next(l for l in reversed(log) if l.startswith(side + " ") and "[" in l)
        fields = last.split()
        if abs(float(fields[2]) - force) > 0.00006:
            raise ValueError(f"Release force disagrees in {stem}")
        data.update(
            {
                side + "_calls": int(fields[1]),
                side + "_shift_A": shift,
                side + "_delta_eV": value - path[i].get_potential_energy(),
                side + "_force": force,
            }
        )
    return data


def timing():
    events = list(map(json.loads, (BASE / "trace.jsonl").read_text().splitlines()))
    for n, label in [
        (9, "A"),
        (48, "AP_attempt1"),
        (86, None),
        (101, None),
        (116, None),
        (128, None),
        (169, "AP_peak_attempt1"),
    ]:
        name = label or f"climb_{n}"
        path = load_path(BASE if label else PILOTS, name)
        if not label:
            row = next(e for e in events if e["calls"] == n and e.get("phase") == "climb")
            np.testing.assert_allclose(row["energies"], energy(path), rtol=0, atol=1e-6)
        log = (PILOTS / ((label or f"c{n}") + ".txt")).read_text().splitlines()
        data = releases(
            path,
            name,
            log[: next((i for i, r in enumerate(log) if r.startswith("totalchecks")), len(log))],
        )
        yield dict(start_calls=n, probe_calls=data["left_calls"] + data["right_calls"], **data)


def staged(samples):
    opts = load(BASE / "settings.json")["effective"]
    first = next(r for r in samples if r["start_calls"] == 116)
    total = first["start_calls"] + first["probe_calls"]
    previous = "climb_116"
    for name, logfile in [("climb_116", "c116"), ("retained", "retained")]:
        lines = (PILOTS / (logfile + ".txt")).read_text().splitlines()
        probe = next(l for l in lines if "probe_energies" in l)
        calls = int(probe.split()[1])
        mesh = ast.literal_eval(probe[probe.index("{") :])["probe_energies"]
        band, metrics = audit_leaf(
            PILOTS, opts, dict(label=name + "-path", climb=True, status="converged"), "O2+H"
        )
        np.testing.assert_allclose(mesh[::2], energy(band), rtol=0, atol=1e-6)
        if (
            metrics["checks"] != "pass"
            or max(mesh) > max(energy(band)) + opts["prominence"]
            or len(find_peaks(-np.array(mesh), prominence=opts["prominence"])[0])
        ):
            raise ValueError(f"Bad staged search {name}")
        for i, side in [(0, "left"), (-1, "right")]:
            [expected] = load_path(PILOTS, previous + "_" + side)
            if distances(band[i], expected).max() > 1e-6:
                raise ValueError("Changed anchor")
        previous = "check_" + name
        data = releases(band, previous, lines)
        total += calls + data["left_calls"] + data["right_calls"]
        yield dict(
            segment=name,
            band_calls=calls,
            total=total,
            forward_eV=metrics["forward_eV"],
            reverse_eV=metrics["reverse_eV"],
            neb=metrics["neb_fmax"],
            physical=metrics["ts_fmax"],
            endpoint=metrics["endpoint_fmax"],
            matched=max(data["left_shift_A"], data["right_shift_A"]) <= opts["pose_tol"],
            **data,
        )


def compare_poses():
    current = load_path(HERE / "candidates", "OO-H-adaptive")
    for ref in ("OO-H", "OO-H-alternate"):
        old = load_path(HERE / "candidates", ref)
        for role, idx in (("reactant", 0), ("peak", None), ("product", -1)):
            a = old[int(energy(old).argmax()) if idx is None else idx]
            b = current[int(energy(current).argmax()) if idx is None else idx]
            check_layout([b], a, ref)
            gap = float(distances(a, b).max())
            yield dict(
                prior=ref,
                role=role,
                max_shift_A=gap,
                within_pose_tol=gap <= 0.25,
                energy_change_eV=b.get_potential_energy() - a.get_potential_energy(),
            )


def check_products():
    folder = OUT / "products"
    results = load(folder / "comparison.json")
    poses = []
    for key, label in (("previous", "OO-H"), ("adaptive", "OO-H-adaptive")):
        old = load_path(HERE / "candidates", label)[-1]
        [pose] = load_path(folder, key)
        check_layout([pose], old, folder)
        data = results[key]
        force = fmax(pose.get_forces())
        np.testing.assert_allclose(
            [
                force,
                distances(old, pose).max(),
                old.get_potential_energy() - pose.get_potential_energy(),
            ],
            [data["force"], data["shift_A"], data["drop_eV"]],
            rtol=0,
            atol=1e-6,
        )
        if (force <= 0.01) != data["converged"] or not 1 <= data["calls"] <= 56:
            raise ValueError(f"Inconsistent tightening run for {key}")
        poses.append(pose)
    np.testing.assert_allclose(
        [
            distances(*poses).max(),
            poses[1].get_potential_energy() - poses[0].get_potential_energy(),
        ],
        [results["separation_A"], results["difference_eV"]],
        rtol=0,
        atol=1e-6,
    )

    continued = folder / "continued"
    updated = load(continued / "comparison.json")
    after = []
    for i, label in enumerate(("previous", "adaptive")):
        [pose] = load_path(continued, label)
        check_layout([pose], poses[i], continued)
        if abs(updated[label]["force"] - fmax(pose.get_forces())) > 1e-6:
            raise ValueError("Incorrect final check force")
        if results[label]["converged"]:
            if updated[label]["calls"] or distances(poses[i], pose).max() > 1e-6:
                raise ValueError("Changed previously converged product")
        elif not 1 <= updated[label]["calls"] <= 41:
            raise ValueError("Incorrect continuation budget")
        after.append(pose)
    np.testing.assert_allclose(
        [
            distances(*after).max(),
            after[1].get_potential_energy() - after[0].get_potential_energy(),
        ],
        [updated["separation_A"], updated["difference_eV"]],
        rtol=0,
        atol=1e-6,
    )


if __name__ == "__main__":
    check_products()
    write_rows(OUT / "poses.csv", list(compare_poses()))
    samples = list(timing())
    write_rows(OUT / "timing.csv", samples)
    write_rows(OUT / "staged.csv", list(staged(samples)))
