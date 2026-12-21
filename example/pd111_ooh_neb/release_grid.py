"""Compare all downhill optimizers on the same complete analytic paths."""

import argparse
from pathlib import Path

from audit import HERE
from compare_early import paired_barriers
from compare_speed import read_rows, write_rows
from hidden import run
from release_runs import VARIANTS, override


def cases():
    for tag in VARIANTS:
        for seed in (314159, 271828):
            for modulation in (0.15, 0):
                paths = run(seed, modulation, efficient=True)
                while True:
                    # No history crosses a path boundary.
                    with override(tag):
                        row = next(paths, None)
                    if row is None:
                        break
                    yield dict(row, preset=tag)


def summarize(rows):
    old = [r for r in read_rows(HERE / "early_results/hidden.csv") if r["preset"] == "adaptive"]
    if len(rows) != len(VARIANTS) * len(old):
        raise ValueError("Incomplete solver grid")
    for tag in VARIANTS:
        group = [r for r in rows if r["preset"] == tag]
        scores = [
            r
            for r in paired_barriers(old + group, ("314159", "271828"), ("adaptive", tag))
            if r["preset"] == tag
        ]
        yield dict(
            variant=tag,
            count=len(group),
            correct=sum(r["correct"] for r in scores),
            calls=sum(r["calls"] for r in scores),
            downhill=sum(int(r["release_calls"]) for r in group),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=HERE / "release_trials")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    raw = args.folder / "grid.csv"
    if args.run:
        args.folder.mkdir(exist_ok=True, parents=True)
        if raw.exists():
            raise FileExistsError(raw)
        write_rows(raw, list(cases()))
    write_rows(args.folder / "grid_summary.csv", list(summarize(read_rows(raw))))
