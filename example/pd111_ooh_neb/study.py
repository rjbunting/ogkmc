"""Pd(111) O2 + H reaction convergence experiments. Run from the repository root."""

import argparse
import json
import time
from dataclasses import asdict
from importlib.metadata import version
from itertools import product
from pathlib import Path

from ase.io import read, write

from ogkmc.sites.stability.anchored import BandSettings, run_anchored_neb

ROOT = Path(__file__).resolve().parent


class BudgetExhausted(RuntimeError):
    pass


def expand_grid(specs):
    """Expand optional Cartesian axes against fixed, named job settings."""
    jobs = {}
    for label, spec in specs.items():
        if "budget" in spec and (type(spec["budget"]) is not int or spec["budget"] <= 0):
            raise ValueError(f"Invalid evaluation budget for {label}")
        axes = spec.get("vary", {})
        if any(not isinstance(values, list) or not values for values in axes.values()):
            raise ValueError(f"Empty or invalid grid axis for {label}")
        for values in product(*axes.values()):
            overrides = dict(zip(axes, values))
            name = label + "".join(f"_{k}-{v}" for k, v in overrides.items())
            if name in jobs or not name or Path(name).name != name or name in {".", "..", "all"}:
                raise ValueError(f"Invalid or duplicated job name {name!r}")
            settings = {**spec["settings"], **overrides}
            BandSettings(**settings)
            jobs[name] = {k: v for k, v in spec.items() if k != "vary"}
            jobs[name]["settings"] = settings
    return jobs


def run(folder, spec, calc, device):
    folder.mkdir(parents=True, exist_ok=False)
    path = read(ROOT / "inputs" / (spec["input"] + ".extxyz"), ":")
    settings = BandSettings(**spec["settings"])
    start = time.monotonic()
    begin = calc.count
    model_start = getattr(calc, "model_seconds", None)
    calc.budget = begin + spec["budget"] if "budget" in spec else None

    def record(row):
        elapsed = time.monotonic() - start
        row.update(calls=calc.count - begin, seconds=round(elapsed, 2))
        if model_start is not None:
            model = calc.model_seconds - model_start
            # This remainder includes ASE, optimizer work and prior file I/O.
            row.update(model_seconds=round(model, 6), outside_seconds=round(elapsed - model, 6))
        with (folder / "trace.jsonl").open("a") as out:
            print(json.dumps(row, allow_nan=False), file=out)
        print(folder.name, row, flush=True)

    def save(segment):
        write(folder / (segment.label + ".extxyz"), segment.path)
        energies = segment.energies
        pair = [float(im.get_distance(-2, -1, mic=True)) for im in segment.path]
        record(
            dict(
                label=segment.label,
                status=segment.status,
                last_pair=pair,
                forward=float(energies[segment.peak] - energies[0]),
                reverse=float(energies[segment.peak] - energies[-1]),
                fmax=segment.fmax,
                climb=segment.climb,
                springs=segment.springs,
            )
        )

    meta = dict(
        spec=spec,
        effective=asdict(settings),
        model="uma-s-1p2",
        task="oc20",
        device=device,
        versions={name: version(name) for name in ["ase", "numpy", "torch", "fairchem-core"]},
    )
    (folder / "settings.json").write_text(json.dumps(meta, indent=2) + "\n")
    try:
        leaves = run_anchored_neb(
            path,
            calc,
            settings,
            initial_springs=spec.get("initial_springs"),
            record=record,
            save=save,
            save_minimum=lambda label, index, im: write(
                folder / f"{label}_minimum_{index}.extxyz", im
            ),
        )
    except BudgetExhausted:
        record(dict(complete=False, stop="evaluation_limit", leaves=[]))
        return
    record(
        dict(
            complete=all(s.status == "converged" for s in leaves), leaves=[s.label for s in leaves]
        )
    )


def calculator(device):
    import torch
    from fairchem.core import FAIRChemCalculator, pretrained_mlip

    torch.set_num_threads(1)

    class CountingCalculator(FAIRChemCalculator):
        count = 0
        budget = None
        model_seconds = 0.0

        def calculate(self, *args, **kwargs):
            if self.budget is not None and self.count >= self.budget:
                raise BudgetExhausted
            self.count += 1
            start = time.monotonic()
            try:
                return super().calculate(*args, **kwargs)
            finally:
                self.model_seconds += time.monotonic() - start

    return CountingCalculator(
        predict_unit=pretrained_mlip.get_predict_unit("uma-s-1p2", device=device, workers=1),
        task_name="oc20",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="*", help="Names in the grid, or all")
    parser.add_argument("--grid", type=Path, default=ROOT / "grid.json")
    parser.add_argument(
        "--list", action="store_true", help="Print the expanded grid without loading UMA"
    )
    parser.add_argument("--output", type=Path, default=Path("runs/ooh_neb/grid"))
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    specs = expand_grid(json.loads(args.grid.read_text()))
    if args.list:
        print(json.dumps(specs, indent=2))
        return
    if not args.jobs or len(set(args.jobs)) != len(args.jobs):
        parser.error("Supply distinct job names or all")
    if args.jobs == ["all"]:
        args.jobs = list(specs)
    for job in args.jobs:
        if job not in specs:
            parser.error(f"Unknown job {job}. Choose from {', '.join(specs)} or all")
        if (args.output / job).exists():
            parser.error(f"{job} already exists. Choose another --output directory.")
    calc = calculator(args.device)
    for job in args.jobs:
        run(args.output / job, specs[job], calc, args.device)


if __name__ == "__main__":
    main()
