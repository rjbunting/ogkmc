"""Measure full CPU calculator latency at actual band geometries after warmup."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from audit import HERE, fmax, load_path
from compare_speed import read_rows, write_rows
from study import calculator


def measure():
    calc = calculator("cpu")
    # Image zero is shared by A and AP. Warm on a different geometry.
    warm = load_path(HERE / "reuse_results/ooh_other", "A")[1].copy()
    warm.calc = calc
    warm.get_forces()
    for label in ("AP", "APP"):
        for index, cached in enumerate(load_path(HERE / "reuse_results/ooh_other", label)):
            a = cached.copy()
            a.calc = calc
            before = calc.count
            elapsed = calc.model_seconds
            start = perf_counter_ns()
            forces = a.get_forces()
            energy = a.get_potential_energy()
            dt = perf_counter_ns() - start
            yield dict(
                label=label,
                index=index,
                calls=calc.count - before,
                request_s=dt * 1.0e-9,
                model_s=calc.model_seconds - elapsed,
                energy_error=energy - cached.get_potential_energy(),
                force_error=fmax(forces - cached.get_forces()),
            )


def summarize(rows, solver):
    if [(r["label"], int(r["index"])) for r in rows] != [
        (label, i) for label, n in (("AP", 5), ("APP", 5)) for i in range(n)
    ] or any(
        int(r["calls"]) != 1
        or abs(float(r["energy_error"])) > 0.001
        or float(r["force_error"]) > 0.001
        or not 0 < float(r["model_s"]) <= float(r["request_s"])
        for r in rows
    ):
        raise ValueError("Unexpected CPU single points")
    seconds = median(float(r["model_s"]) for r in rows)
    for run in solver:
        calc = int(run["calls"]) * seconds
        outside = float(run["wall_ms"]) / 1000
        yield dict(
            method=run["method"],
            model_median_s=seconds,
            calls=run["calls"],
            projected_model_s=calc,
            measured_replay_s=outside,
            projected_total_s=calc + outside,
            projected_outside_pct=100 * outside / (calc + outside),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=HERE / "release_trials/timing")
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    path = args.folder / "cpu.csv"
    if args.run:
        if path.exists():
            raise FileExistsError(path)
        write_rows(path, list(measure()))
    write_rows(
        args.folder / "cost.csv",
        list(summarize(read_rows(path), read_rows(args.folder / "solver_summary.csv"))),
    )
