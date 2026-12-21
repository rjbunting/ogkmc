"""Time actual CPU model requests and intervening optimizer work separately."""

import argparse
import time
from pathlib import Path
from statistics import median

import numpy as np
from ase.optimize import LBFGS
from audit import HERE, fmax, load_path
from compare_speed import read_rows, write_rows
from release_screen import LABELS, SOURCE
from study import calculator

from ogkmc.sites.stability.anchored import _relax_flank
from ogkmc.sites.stability.band_eval import BandImageCalculator


def clock():
    return time.perf_counter_ns()


def measure(folder, side):
    folder.mkdir(exist_ok=True, parents=True)
    out = folder / f"side{side}.csv"
    if out.exists():
        raise FileExistsError(out)
    calc = calculator("cpu")
    # Trigger lazy model setup outside all measurements.
    warmup = load_path(SOURCE, "AP")[2].copy()
    warmup.calc = calc
    warmup.get_forces()
    original = calc.calculate
    times = []

    def timed(*args, **kwargs):
        t = clock()
        result = original(*args, **kwargs)
        times.append((t, clock()))
        return result

    calc.calculate = timed
    methods = ["adaptive", "efficient", "reuse"]
    if side == 3:
        methods.reverse()
    history = []
    rows = []
    for i, label in enumerate(LABELS):
        seed = load_path(SOURCE, label)[side]
        # Latin square within each side, reversed on the other side.
        for order, method in enumerate(methods[i:] + methods[:i]):
            times.clear()
            initial = calc.count
            start = clock()
            a = seed.copy()
            a.calc = BandImageCalculator(calc)
            a.calc.store(a, seed.get_potential_energy(), seed.get_forces(apply_constraint=False))
            if method == "adaptive":
                opt = LBFGS(a, alpha=20, maxstep=0.12, logfile=None)
                opt.run(fmax=0.04, steps=60)
            elif method == "efficient":
                _relax_flank(a, 0.04, 60)
            else:
                _relax_flank(a, 0.04, 60, alpha=8.0, heavy_alpha=8.0, maxstep=0.16, history=history)
            force = fmax(a.get_forces())
            drop = seed.get_potential_energy() - a.get_potential_energy()
            stop = clock()
            assert len(times) == calc.count - initial and force <= 0.04 and drop >= -0.001
            prev = start
            for step, (t, end) in enumerate(times, 1):
                rows.append(
                    dict(
                        label=label,
                        side=side,
                        order=order,
                        method=method,
                        step=step,
                        before_ns=t - prev,
                        model_ns=end - t,
                        after_ns=stop - end if step == len(times) else 0,
                        force=force,
                        drop=drop,
                    )
                )
                prev = end
            print(side, label, method, len(times), (stop - start) * 1e-9, flush=True)
            write_rows(out, rows)


def summarize(folder):
    rows = [r for i in (1, 3) for r in read_rows(folder / f"side{i}.csv")]
    for method in ("adaptive", "efficient", "reuse"):
        group = [r for r in rows if r["method"] == method]
        for side in ("1", "3"):
            orders = []
            for label in LABELS:
                part = [r for r in group if r["side"] == side and r["label"] == label]
                if not part or [int(r["step"]) for r in part] != list(range(1, len(part) + 1)):
                    raise ValueError("Incomplete timing series")
                orders.append(int(part[0]["order"]))
                if not all(
                    float(r["force"]) <= 0.04
                    and float(r["drop"]) >= -0.001
                    and int(r["model_ns"]) > 0
                    and int(r["before_ns"]) >= 0
                    for r in part
                ):
                    raise ValueError("Failed timing trial")
            if sorted(orders) != [0, 1, 2]:
                raise ValueError("Unbalanced method order")
        per_call = [int(r["model_ns"]) for r in group]
        gaps = [int(r["before_ns"]) for r in group if r["step"] != "1"]
        model = sum(per_call) * 1e-9
        outside = sum(int(r["before_ns"]) + int(r["after_ns"]) for r in group) * 1e-9
        yield dict(
            method=method,
            calls=len(group),
            summed_wall_s=model + outside,
            model_s=model,
            outside_s=outside,
            outside_pct=outside / (model + outside) * 100,
            model_median_ms=median(per_call) * 1e-6,
            between_median_ms=median(gaps) * 1e-6,
            between_p95_ms=np.percentile(gaps, 95) * 1e-6,
            between_max_ms=max(gaps) * 1e-6,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=HERE / "release_trials/timing")
    p.add_argument("--run-side", type=int, choices=(1, 3))
    args = p.parse_args()
    if args.run_side:
        measure(args.folder, args.run_side)
    else:
        write_rows(args.folder / "summary.csv", list(summarize(args.folder)))
