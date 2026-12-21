"""Time the full NEB solver with in-memory single points for an exact trajectory.

Use the recorded Python and NumPy environment. Every request must match the
saved geometry digest, including the cell, fixed atom positions and metadata.
A replay has no model inference. Its elapsed time includes the ASE calculator
bookkeeping, digest checks and all optimizer work but excludes file output.
"""

import argparse
import hashlib
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from ase.calculators.calculator import Calculator
from audit import HERE, load_path
from compare_speed import read_rows, write_rows
from ogkmc.sites.stability import BandSettings, run_anchored_neb

METHODS = {
    "adaptive": BandSettings.adaptive(),
    "efficient": BandSettings.efficient(),
    "reuse": BandSettings.efficient(reuse_curvature=True),
}


def digest(a):
    h = hashlib.sha256()
    for v in (
        a.numbers,
        a.positions,
        a.cell.array,
        a.pbc,
        a.get_initial_charges(),
        a.get_initial_magnetic_moments(),
    ):
        h.update(np.ascontiguousarray(v).tobytes())
    h.update(repr(sorted(a.info.items())).encode())
    return h.hexdigest()


class SinglePoints(Calculator):
    implemented_properties = ["forces", "energy", "free_energy", "stress"]

    def __init__(self, filename):
        super().__init__()
        with np.load(filename, allow_pickle=False) as data:
            self.keys = data["keys"].tolist()
            arrays = {k: data[k] for k in self.implemented_properties}
        self.samples = [dict(zip(arrays, row)) for row in zip(*arrays.values(), strict=True)]
        for row in self.samples:
            for k in ["energy", "free_energy"]:
                row[k] = float(row[k])

    def check_state(self, atoms, tol=1e-15):
        state = super().check_state(atoms, tol)
        if not state and self.atoms.info != atoms.info:
            state.append("info")
        return state

    def calculate(self, atoms, *args, **kwargs):
        i = len(self.requests)
        if i >= len(self.keys) or digest(atoms) != self.keys[i]:
            raise ValueError(f"Replay stopped at request {i + 1}, different geometry")
        super().calculate(atoms)
        self.results = self.samples[i].copy()
        self.requests.append(perf_counter_ns())

    def solve(self, path, method, repeat):
        self.reset()
        self.requests = []
        events = []
        start = perf_counter_ns()
        [leaf] = run_anchored_neb(
            path,
            self,
            METHODS[method],
            record=lambda r: events.append((len(self.requests), r)),
        )
        stop = perf_counter_ns()
        if len(self.keys) != len(self.requests) or leaf.status != "converged" or leaf.fmax > 0.05:
            raise ValueError("Incomplete solver timing")
        paired = sum(
            calls - events[i - 1][0] for i, (calls, r) in enumerate(events) if "flank" in r
        )
        gaps = np.diff(self.requests)
        return dict(
            repeat=repeat,
            method=method,
            calls=len(self.requests),
            downhill=paired,
            wall_ms=(stop - start) * 1e-6,
            interval_median_ms=median(gaps) * 1e-6,
            interval_p95_ms=np.percentile(gaps, 95) * 1e-6,
            interval_max_ms=max(gaps) * 1e-6,
            peak=leaf.peak,
            force=leaf.fmax,
            barrier=leaf.energies[leaf.peak] - leaf.energies[0],
        )


def benchmark(folder, repeats):
    path = load_path(HERE / "inputs", "side_ooh_other")
    tapes = {k: SinglePoints(folder / (k + ".npz")) for k in METHODS}
    methods = list(METHODS)
    for k in methods:
        tapes[k].solve(path, k, 0)
    for i in range(repeats):
        offset = i % len(methods)
        for method in methods[offset:] + methods[:offset]:
            yield tapes[method].solve(path, method, i + 1)


def summarize(rows):
    counts = []
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        if [int(r["repeat"]) for r in group] != list(range(1, len(group) + 1)) or len(group) < 3:
            raise ValueError("Missing timing repeats")
        counts.append(len(group))
        for k in ("calls", "downhill", "force", "peak", "barrier"):
            if len({r[k] for r in group}) != 1:
                raise ValueError(f"Variable {k} for {method}")
        if float(group[0]["force"]) > 0.05:
            raise ValueError("Unconverged replay")
        yield dict(
            method=method,
            repeats=len(group),
            calls=group[0]["calls"],
            downhill=group[0]["downhill"],
            **{
                k: median(float(r[k]) for r in group)
                for k in ("wall_ms", "interval_median_ms", "interval_p95_ms", "interval_max_ms")
            },
        )
    if len(set(counts)) != 1:
        raise ValueError("Unequal timing repeats")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=HERE / "release_trials/timing")
    p.add_argument("--run", type=Path, help="Write fresh timings to a new directory")
    p.add_argument("--repeats", type=int, default=9)
    args = p.parse_args()
    output = args.run or args.folder
    if args.run:
        if args.repeats < 3 or args.repeats % 3:
            p.error("Use a positive multiple of three repeats")
        output.mkdir(parents=True, exist_ok=False)
        write_rows(output / "solver.csv", list(benchmark(args.folder, args.repeats)))
    write_rows(output / "solver_summary.csv", list(summarize(read_rows(output / "solver.csv"))))
