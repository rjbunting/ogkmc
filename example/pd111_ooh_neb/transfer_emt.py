"""Fast EMT optimizer benchmark on adatom hops.

These EMT surfaces exercise numerical convergence, not accuracy of barriers.
"""

import argparse
import csv
from itertools import product
from pathlib import Path

from ase.build import add_adsorbate, fcc100, fcc111
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from ase.geometry import find_mic
from ase.optimize import FIRE

from ogkmc.sites.stability import BandSettings, run_anchored_neb


class BudgetExhausted(RuntimeError):
    pass


class Counter(EMT):
    calls = 0

    def calculate(self, *args, **kwargs):
        if self.calls >= 280:
            raise BudgetExhausted
        self.calls += 1
        return super().calculate(*args, **kwargs)


def endpoints(metal, facet, adatom):
    builder = fcc111 if facet == "111" else fcc100
    slab = builder(metal, size=(4, 4, 3), vacuum=8.0)
    pair = []
    sites = (
        (("fcc", (1, 1)), ("hcp", (1, 1)))
        if facet == "111"
        else (("hollow", (1, 1)), ("hollow", (2, 1)))
    )
    for site, offset in sites:
        atoms = slab.copy()
        add_adsorbate(atoms, adatom, 1.1 if adatom == "H" else 2.0, site, offset=offset)
        atoms.set_constraint(FixAtoms(mask=atoms.get_tags() > 1))
        atoms.calc = EMT()
        if not FIRE(atoms, logfile=None).run(fmax=0.015, steps=200):
            return []
        pair.append(atoms)
    if find_mic(pair[1].positions[-1] - pair[0].positions[-1], slab.cell, slab.pbc)[1] < 0.25:
        return []
    return pair


def sweep(grid, peak_grid=False):
    for metal in ["Pd", "Pt", "Ni", "Cu", "Ag", "Au"]:
        for facet in ["111", "100"]:
            for adatom in [metal, "H"]:
                pair = endpoints(metal, facet, adatom)
                if peak_grid:
                    configs = product(
                        ("anderson",), (3.0,), (0.35, 0.20), (3,), (1, 2), (False, True)
                    )
                elif grid:
                    configs = product(
                        ("anderson", "lbfgs"), (2.0, 3.0, 5.0), (0.20, 0.35), (3, 5), (1,), (False,)
                    )
                else:
                    configs = product(("anderson", "lbfgs"), (3.0,), (0.35,), (3,), (1,), (False,))
                for opt, spring, switch, images, hold, focus in configs:
                    opts = BandSettings(
                        scope="highest" if peak_grid else "all",
                        climb_hold=hold,
                        refine_peak=focus,
                        steps=35,
                        retry=True,
                        verify_mesh=True,
                        optimizer=opt,
                        spring=spring,
                        switch_force=switch,
                        images=images,
                    )
                    calc = Counter()
                    trace = []
                    barriers = []
                    if not pair:
                        status = "invalid endpoints"
                    else:
                        try:
                            segments = run_anchored_neb(pair, calc, opts, record=trace.append)
                            failures = [s.status for s in segments if s.status != "converged"]
                            status = ",".join(failures) if failures else "pass"
                            if not failures:
                                barriers = [s.energies[s.peak] - s.energies[0] for s in segments]
                        except BudgetExhausted:
                            status = "evaluation_limit"
                    yield dict(
                        metal=metal,
                        facet=facet,
                        adatom=adatom,
                        optimizer=opt,
                        spring=spring,
                        switch_force=switch,
                        images=images,
                        status=status,
                        calls=calc.calls,
                        **(dict(climb_hold=hold, refine_peak=focus) if peak_grid else {}),
                        retries=sum("retry" in r for r in trace),
                        pins=sum(r.get("accepted", False) for r in trace),
                        forward_eV=" ".join(f"{b:.6f}" for b in barriers),
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--grid", action="store_true")
    mode.add_argument("--peak-grid", action="store_true")
    args = parser.parse_args()
    with args.output.open("x", newline="") as f:
        for i, row in enumerate(sweep(args.grid, args.peak_grid)):
            if not i:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
