"""Fixed-seed downhill trials. Use the same six stored neighbors for each method."""

import argparse
from pathlib import Path

import numpy as np
from ase.io import write
from audit import HERE, check_layout, distances, fmax, load_path
from compare_speed import read_rows, write_rows
from study import calculator
from ogkmc.sites.stability.anchored import _ForceOnlyLBFGS, _relax_flank
from ogkmc.sites.stability.band_eval import BandImageCalculator


# Method, background curvature, maximum atomic displacement
VARIANTS = {
    "cache": ("cache", 20, 0.12),
    "soft": ("cache", 10, 0.18),
    "spring": ("bond", 8, 0.16),
    "warm": ("warm", 8, 0.16),
    "orient": ("slab", 6, 0.18),
}
SOURCE = HERE / "early_results/ooh_other"
LABELS = ("AP", "APP", "APPP")


def metrics(label, i, a):
    band = load_path(SOURCE, label)
    j = 0 if i == 1 else -1
    [target] = load_path(SOURCE, f"{label}_flank_minimum_{i}")
    check_layout([a], band[i], label)
    return dict(
        force=fmax(a.get_forces()),
        energy=a.get_potential_energy(),
        drop=band[i].get_potential_energy() - a.get_potential_energy(),
        gap=distances(a, band[j]).max(),
        vs=distances(a, target).max(),
        dE=a.get_potential_energy() - target.get_potential_energy(),
    )


def screen(folder, tag, calc):
    method, alpha, step = VARIANTS[tag]
    out = folder / tag
    out.mkdir(parents=True, exist_ok=False)
    memories = {1: [], 3: []}
    rows = []
    for label in LABELS:
        p = load_path(SOURCE, label)
        for i in (1, 3):
            a = p[i].copy()
            a.calc = BandImageCalculator(calc)
            a.calc.store(a, p[i].get_potential_energy(), p[i].get_forces(apply_constraint=False))
            initial = calc.count
            if method == "cache":
                _ForceOnlyLBFGS(a, alpha=alpha, maxstep=step, logfile=None).run(fmax=0.04, steps=60)
            else:
                _relax_flank(
                    a,
                    0.04,
                    60,
                    alpha=alpha,
                    heavy_alpha=15 if method == "slab" else alpha,
                    maxstep=step,
                    history=memories[i] if method == "warm" else None,
                )
            rows.append(
                dict(
                    tag=tag,
                    method=method,
                    alpha=alpha,
                    maxstep=step,
                    label=label,
                    idx=i,
                    calls=calc.count - initial,
                    **metrics(label, i, a),
                )
            )
            write(out / f"{label}_{i}.extxyz", a)
            write_rows(out / "results.csv", rows)


def summarize(folder):
    for tag, (method, alpha, step) in VARIANTS.items():
        out = folder / tag
        rows = read_rows(out / "results.csv")
        if [(r["label"], int(r["idx"])) for r in rows] != [(l, i) for l in LABELS for i in (1, 3)]:
            raise ValueError(f"Missing release in {out}")
        for r in rows:
            if (r["tag"], r["method"], float(r["alpha"]), float(r["maxstep"])) != (
                tag,
                method,
                alpha,
                step,
            ):
                raise ValueError(f"Different controls for {tag}")
            [a] = load_path(out, f"{r['label']}_{r['idx']}")
            for k, v in metrics(r["label"], int(r["idx"]), a).items():
                if not np.isfinite(v) or not np.isclose(v, float(r[k]), rtol=0, atol=1e-6):
                    raise ValueError(f"Inconsistent {k} in {out}")
        # The old flanks are fixed in this test. The full solver may instead
        # change the endpoints and produce different seeds for later checks.
        costs = {name: sum(int(r["calls"]) for r in rows if r["label"] == name) for name in LABELS}
        yield dict(
            variant=tag,
            discovery=costs["AP"],
            first_check=costs["APP"],
            last_check=costs["APPP"],
            calls=sum(costs.values()),
            settled=sum(float(r["force"]) <= 0.04 and float(r["drop"]) > 0 for r in rows),
            old_left_A=rows[-2]["gap"],
            old_right_A=rows[-1]["gap"],
            matched_old_ends=all(
                float(r["gap"]) <= 0.25 and float(r["force"]) <= 0.04 for r in rows[-2:]
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=HERE / "release_trials")
    parser.add_argument(
        "--run", action="store_true", help="Evaluate all five methods with UMA in a fresh directory"
    )
    args = parser.parse_args()
    if args.run:
        calc = calculator("cpu")
        for tag in VARIANTS:
            screen(args.folder, tag, calc)
    write_rows(args.folder / "screen.csv", list(summarize(args.folder)))
