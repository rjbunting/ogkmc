"""Measure the crossover on cheaper EMT forces using paired independent releases."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from ase.optimize import LBFGS
from audit import HERE, distances, fmax
from compare_speed import read_rows, write_rows
from stress_emt import seeds
from transfer_emt import Counter, endpoints

from ogkmc.sites.stability.anchored import _relax_flank
from ogkmc.sites.stability.band_eval import BandImageCalculator

METHODS = ("adaptive", "efficient", "reuse")


class TimedEMT(Counter):
    nanoseconds = 0

    def calculate(self, *args, **kwargs):
        start = perf_counter_ns()
        super().calculate(*args, **kwargs)
        self.nanoseconds += perf_counter_ns() - start


def benchmark():
    rng = np.random.default_rng(20261222)
    for metal, facet in product(("Pd", "Pt", "Ni", "Cu", "Ag", "Au"), ("111", "100")):
        for atom in (metal, "H"):
            pair = endpoints(metal, facet, atom)
            for trial, path in seeds(pair, rng):
                if not trial:
                    continue
                for side, end in ((1, 0), (3, -1)):
                    seed = path[side]
                    seed.calc = Counter()
                    energy = seed.get_potential_energy()
                    force = seed.get_forces(apply_constraint=False)
                    # Randomly displaced starts are independent. No history
                    # from an unrelated displacement may enter a new search.
                    methods = METHODS if side == 1 else METHODS[::-1]
                    for method in methods[trial:] + methods[:trial]:
                        calc = TimedEMT()
                        start = perf_counter_ns()
                        a = seed.copy()
                        a.calc = BandImageCalculator(calc)
                        a.calc.store(a, energy, force)
                        if method == "adaptive":
                            LBFGS(a, alpha=20, maxstep=0.12, logfile=None).run(fmax=0.04, steps=60)
                        elif method == "efficient":
                            _relax_flank(a, 0.04, 60)
                        else:
                            _relax_flank(a, 0.04, 60, alpha=8, heavy_alpha=8, maxstep=0.16)
                        actual = fmax(a.get_forces())
                        drop = energy - a.get_potential_energy()
                        wall = perf_counter_ns() - start
                        yield dict(
                            metal=metal,
                            facet=facet,
                            adatom=atom,
                            trial=trial,
                            side=side,
                            method=method,
                            force=actual,
                            drop=drop,
                            gap=distances(a, pair[end]).max(),
                            calls=calc.calls,
                            wall_ns=wall,
                            model_ns=calc.nanoseconds,
                        )


def summarize(rows):
    keys = None
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        ids = {tuple(r[k] for k in ("metal", "facet", "adatom", "trial", "side")) for r in group}
        if len(group) != 144 or len(ids) != 144 or (keys is not None and keys != ids):
            raise ValueError("Incomplete EMT timings")
        keys = ids
        settled = [r for r in group if float(r["force"]) <= 0.04 and float(r["drop"]) >= -0.001]
        calls = sum(int(r["calls"]) for r in group)
        model = sum(int(r["model_ns"]) for r in group) * 1e-9
        wall = sum(int(r["wall_ns"]) for r in group) * 1e-9
        yield dict(
            method=method,
            releases=len(group),
            settled=len(settled),
            matched=sum(float(r["gap"]) <= 0.25 for r in settled),
            calls=calls,
            wall_s=wall,
            model_s=model,
            outside_s=wall - model,
            mean_model_ms=model * 1e3 / calls,
            mean_outside_ms=(wall - model) * 1e3 / calls,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=HERE / "release_trials/timing")
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    raw = args.folder / "emt.csv"
    if args.run:
        args.folder.mkdir(parents=True, exist_ok=True)
        if raw.exists():
            raise FileExistsError(raw)
        write_rows(raw, list(benchmark()))
    write_rows(args.folder / "emt_summary.csv", list(summarize(read_rows(raw))))
