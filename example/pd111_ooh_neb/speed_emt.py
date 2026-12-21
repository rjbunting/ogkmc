"""Screen short-band controls on the same 24 independently relaxed EMT hops."""

import argparse
import csv
from itertools import product
from pathlib import Path

from transfer_emt import BandSettings, BudgetExhausted, Counter, endpoints, run_anchored_neb


def sweep():
    for metal, facet in product(("Pd", "Pt", "Ni", "Cu", "Ag", "Au"), ("111", "100")):
        for atom in [metal, "H"]:
            path = endpoints(metal, facet, atom)
            if not path:
                raise ValueError(f"Failed to relax endpoints for {metal}, {facet}, {atom}")
            for alpha, switch, fraction in product(
                (12.0, 20.0), (0.35, 0.7, 1.2), (0.0, 0.18, 0.40)
            ):
                settings = BandSettings(
                    steps=35,
                    retry=True,
                    verify_mesh=True,
                    alpha=alpha,
                    switch_force=switch,
                    active_fraction=fraction,
                )
                calc = Counter()
                log = []
                barrier = None
                try:
                    [leaf] = run_anchored_neb(path, calc, settings, record=log.append)
                    status = leaf.status
                    if status == "converged":
                        barrier = leaf.energies[leaf.peak] - leaf.energies[0]
                except BudgetExhausted:
                    status = "evaluation_limit"
                yield dict(
                    metal=metal,
                    facet=facet,
                    adatom=atom,
                    alpha=alpha,
                    switch=switch,
                    fraction=fraction,
                    status=status,
                    pins=sum(r.get("accepted", False) for r in log),
                    calls=calc.calls,
                    forward_eV=barrier,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", newline="") as out:
        for i, row in enumerate(sweep()):
            if not i:
                writer = csv.DictWriter(out, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            out.flush()
