"""Reproduce or audit complete far-side OO–H paths with different downhill solvers."""

import argparse
import json
from itertools import cycle
from pathlib import Path
from unittest.mock import patch

from audit import HERE
from compare_efficient import OLD, check_charges, compare
from compare_speed import load, write_rows
from release_screen import VARIANTS, _ForceOnlyLBFGS, _relax_flank
from study import calculator, run

from ogkmc.sites.stability import anchored

CASE = "ooh_other"


def override(tag):
    """Change the downhill optimizer for one isolated experimental run only."""
    method, alpha, cap = VARIANTS["warm" if tag == "direct" else tag]
    # Two independent histories. Flanks are always tested as an ordered pair.
    history = cycle(([], []))

    def optimize(atoms, target, limit):
        if method == "cache":
            opt = _ForceOnlyLBFGS(atoms, alpha=alpha, maxstep=cap, logfile=None)
            return opt.run(fmax=target, steps=limit), opt.nsteps
        return _relax_flank(
            atoms,
            target,
            limit,
            alpha=alpha,
            heavy_alpha=15 if method == "slab" else alpha,
            maxstep=cap,
            history=next(history) if method == "warm" else None,
        )

    return patch.object(anchored, "_relax_flank", optimize)


def provenance(tag, hits):
    return dict(
        variant=tag,
        release_override=list(VARIANTS["warm" if tag == "direct" else tag])
        if tag != "reference"
        else None,
        charged_replays=hits,
    )


def run_all(folder, baseline, candidate):
    calc = calculator("cpu")
    for tag in ("reference", *VARIANTS, "direct"):
        target = folder / tag
        if tag == "reference":
            run(target, baseline, calc, "cpu")
        else:
            with override(tag):
                run(target, candidate, calc, "cpu")
        (target / "method.json").write_text(json.dumps(provenance(tag, 0), indent=2) + "\n")


def summarize(folder, baseline, candidate):
    prefix = None
    for tag in ("reference", *VARIANTS, "direct"):
        target = folder / tag
        meta = load(target / "method.json")
        hits = meta["charged_replays"]
        row = compare(
            tag, OLD / CASE, baseline, target, baseline if tag == "reference" else candidate
        )
        if meta != provenance(tag, hits) or not 0 <= hits <= row["calls"]:
            raise ValueError(f"Invalid release experiment in {target}")
        keys, replayed = check_charges(target, row["calls"])
        if replayed != hits:
            raise ValueError(f"Wrong replay count in {target}")
        if tag != "reference" and keys:
            start = int(row["starts"].split()[0])
            if prefix is not None and keys[:start] != prefix:
                raise ValueError(f"Different start for {target}")
            prefix = keys[:start]
        yield dict(**row, charged_replays=hits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=HERE / "release_trials/runs")
    parser.add_argument("--run", action="store_true", help="Start seven independent UMA runs")
    args = parser.parse_args()
    specs = [load(HERE / n)[CASE] for n in ("early.json", "efficient.json")]
    if args.run:
        run_all(args.folder, *specs)
    write_rows(args.folder / "comparison.csv", list(summarize(args.folder, *specs)))
