"""Exercise early releases on three hidden barriers with a known answer."""

import argparse
import csv
from itertools import product
from pathlib import Path
import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms
from ogkmc.sites.stability import BandSettings, run_anchored_neb


class Channel(Calculator):
    """Periodic barriers, a curved trough and two transverse stiffnesses."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, period, height, bend, modulation):
        super().__init__()
        self.period, self.height, self.bend = period, height, bend
        self.modulation = modulation
        self.calls = 0

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.calls += 1
        x, y, z = self.atoms.positions[1]
        k = np.pi / self.period
        s = np.sin(k * x) ** 2
        t = y - self.bend * s
        phase = 2 * k * x / 3 - np.pi
        # In the unequal case the envelope is highest at x=1.5 periods,
        # exactly where the periodic part reaches unity.
        scale = self.height * (1 + self.modulation * (np.cos(phase) - 1))
        fx = -(scale - 2 * self.bend * t) * k * np.sin(2 * k * x) + (
            2 * k / 3
        ) * self.modulation * self.height * s * np.sin(phase)
        self.results = dict(
            energy=scale * s + t * t + 4 * z * z,
            forces=np.array([[0.0, 0.0, 0.0], [fx, -2 * t, -8 * z]]),
        )


def run(seed, modulation, *, efficient=False, compare=False, reuse=False):
    rng = np.random.default_rng(seed)
    for period, height, bend, trial in product(
        (1.25, 1.35, 1.45), (0.4, 0.8), (0.1, 0.35), range(4)
    ):
        path = []
        for i, x in enumerate(np.linspace(0, period * 3, 5)):
            a = Atoms(
                "PdH",
                positions=[[0, 0, -2], [x, 0, 0]],
                cell=[12] * 3,
                constraint=FixAtoms(indices=[0]),
            )
            if i in (1, 2, 3):
                a.positions[1] += rng.uniform(-0.06, 0.06, 3)
            path.append(a)
        candidate = (
            "reuse" if reuse else "efficient",
            BandSettings.efficient(reuse_curvature=reuse),
        )
        presets = (
            [candidate]
            if efficient
            else [
                ("robust", BandSettings.robust()),
                ("adaptive", BandSettings.adaptive()),
            ]
        )
        if compare:
            presets = [
                ("adaptive", BandSettings.adaptive()),
                candidate,
            ]
        for preset, cfg in presets:
            calc = Channel(period, height, bend, modulation)
            log = []

            def record(event):
                log.append(dict(event, calls=calc.calls))

            [leaf] = run_anchored_neb(path, calc, cfg, record=record)
            a, b = leaf.path[0].positions[1, 0], leaf.path[-1].positions[1, 0]
            value = leaf.energies[leaf.peak] - leaf.energies[0]
            # Equal barriers allow any one adjacent pair of minima.
            allowed = (0, 1, 2) if modulation == 0 else (1,)
            local = any(max(abs(a - i * period), abs(b - (i + 1) * period)) < 0.03 for i in allowed)
            yield dict(
                seed=seed,
                **(
                    dict(
                        release_steps=sum(r["relax_steps"] for r in log if "flank" in r),
                        release_calls=sum(
                            r["calls"] - log[i - 1]["calls"]
                            for i, r in enumerate(log)
                            if "flank" in r
                        ),
                    )
                    if efficient or compare
                    else {}
                ),
                landscape="tied" if not modulation else "central",
                period=period,
                height=height,
                bend=bend,
                trial=trial,
                preset=preset,
                calls=calc.calls,
                status=leaf.status,
                checked=sum("flank" in r for r in log),
                early=any(r.get("anchor_source") == "early" for r in log),
                left=a,
                right=b,
                barrier=value,
                force=leaf.fmax,
                correct=leaf.status == "converged" and abs(value - height) < 0.005 and local,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--compare", action="store_true", help="Pair adaptive and efficient on fresh displacements"
    )
    group.add_argument("--efficient", action="store_true", help="Run the efficient release preset")
    parser.add_argument(
        "--reuse", action="store_true", help="Transfer curvature with --efficient or --compare"
    )
    args = parser.parse_args()
    if args.reuse and not (args.efficient or args.compare):
        parser.error("--reuse requires --efficient or --compare")
    with args.output.open("x", newline="") as f:
        writer = None
        seeds = (20261220, 20261221) if args.compare else (314159, 271828)
        for seed, modulation in product(seeds, (0.15, 0.0)):
            for row in run(
                seed, modulation, efficient=args.efficient, compare=args.compare, reuse=args.reuse
            ):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
