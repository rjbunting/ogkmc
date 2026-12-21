"""Paired tests of convergence after displacing the three initial hop images."""

import argparse
import csv
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from ase.mep import NEB

from transfer_emt import BandSettings, BudgetExhausted, Counter, endpoints, run_anchored_neb


def seeds(pair, rng):
    yield 0, pair
    for repeat in (1, 2, 3):
        band = [pair[0].copy() for _ in range(4)] + [pair[1].copy()]
        NEB(band, method="improvedtangent").interpolate(mic=True)
        directions = rng.normal(size=(3, 3))
        for image, v in zip(band[1:-1], directions):
            image.positions[-1] += 0.25 * v / np.linalg.norm(v)
        yield repeat, band


def benchmark(
    grid=False,
    validate=False,
    *,
    robust=False,
    adaptive=False,
    efficient=False,
    reuse=False,
    seed=None,
):
    settings = [
        ("reference", BandSettings(steps=45, retry=True, verify_mesh=True)),
        ("fast", BandSettings.fast()),
    ]
    if grid:
        settings = [
            (
                f"ci{switch}_hold{hold}_active{frac}",
                replace(
                    BandSettings.fast(), switch_force=switch, climb_hold=hold, active_fraction=frac
                ),
            )
            for switch, hold, frac in product((0.35, 0.7), (1, 2), (0.0, 0.18))
            if (switch, hold, frac) != (0.7, 1, 0.18)
        ]
    if validate:
        settings.append(("ci0.7_hold2_active0.18", replace(BandSettings.fast(), climb_hold=2)))
    if efficient:
        settings = [
            ("reuse" if reuse else "efficient", BandSettings.efficient(reuse_curvature=reuse))
        ]
    elif adaptive:
        settings = [("adaptive", BandSettings.adaptive())]
    elif robust:
        settings = [("robust", BandSettings.robust())]
    rng = np.random.default_rng(seed if seed is not None else (20261218 if validate else 20261217))
    for metal, facet in product(("Pd", "Pt", "Ni", "Cu", "Ag", "Au"), ("111", "100")):
        for atom in (metal, "H"):
            pair = endpoints(metal, facet, atom)
            if not pair:
                raise ValueError(f"Cannot relax {metal} {facet} {atom}")
            for trial, band in seeds(pair, rng):
                if validate and not trial:
                    continue
                for preset, config in settings:
                    calc = Counter()
                    log = []
                    residual = peak = barrier = None
                    try:
                        [leaf] = run_anchored_neb(band, calc, config, record=log.append)
                        status = leaf.status
                        if leaf.climb:
                            residual = leaf.fmax
                            peak = max(np.linalg.norm(leaf.path[leaf.peak].get_forces(), axis=1))
                        if status == "converged":
                            barrier = leaf.energies[leaf.peak] - leaf.energies[0]
                    except BudgetExhausted:
                        status = "evaluation_limit"
                    yield dict(
                        **(
                            dict(recoveries=sum("peak_restart" in r for r in log))
                            if robust or adaptive or efficient
                            else {}
                        ),
                        **(
                            dict(flanks=sum("flank" in r for r in log))
                            if adaptive or efficient
                            else {}
                        ),
                        metal=metal,
                        facet=facet,
                        adatom=atom,
                        trial=trial,
                        preset=preset,
                        status=status,
                        retries=sum("retry" in r for r in log),
                        calls=calc.calls,
                        fmax=residual,
                        physical=peak,
                        forward_eV=barrier,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--grid", action="store_true")
    mode.add_argument("--validate", action="store_true")
    presets = parser.add_mutually_exclusive_group()
    presets.add_argument(
        "--efficient", action="store_true", help="Run the efficient release preset"
    )
    presets.add_argument("--adaptive", action="store_true", help="Test early minimum detection")
    presets.add_argument(
        "--robust", action="store_true", help="Only run the shared recovery policy"
    )
    parser.add_argument("--seed", type=int, help="Override the random seed for the displacements")
    parser.add_argument("--reuse", action="store_true", help="Transfer curvature with --efficient")
    args = parser.parse_args()
    if args.reuse and not args.efficient:
        parser.error("--reuse requires --efficient")
    if (args.robust or args.adaptive or args.efficient) and args.grid:
        parser.error("Choose either a preset or --grid")
    with args.output.open("x", newline="") as out:
        for i, row in enumerate(
            benchmark(
                args.grid,
                args.validate,
                robust=args.robust,
                adaptive=args.adaptive,
                efficient=args.efficient,
                reuse=args.reuse,
                seed=args.seed,
            )
        ):
            if not i:
                writer = csv.DictWriter(out, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            out.flush()
