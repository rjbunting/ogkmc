"""Audit the O2 contact patterns lost during Pd(111) screening, without any model calls."""

import argparse
import csv
import json
from pathlib import Path
from ogkmc.io.extxyz import read_atoms
from ogkmc.io.config import load_config
from ogkmc.workflow.stages import configured_adsorbate_site_kwargs
from ogkmc.species.reactant import build_reactant
from ogkmc.core.graph import build_graph
from ogkmc.sites.adsorbate import find_adsorbate_sites, _adsorbate_edges_from_graph


def scan(config, tolerances):
    cfg = load_config(config)
    idx = next(i for i, r in enumerate(cfg.reactants) if r.smiles == "O=O")
    records = {}
    for source in Path(cfg.output.dir).glob(
        "diagnostics/invalid_adsorption/*/ads_iso*/diagnostic.json"
    ):
        row = json.loads(source.read_text())
        if row["reactant_smiles"] == "O=O" and row["invalid_reason"] == "connectivity_changed":
            records[row["iso_class"]] = source.parent
    if not records:
        raise ValueError("This screen has no changed O2 contacts")
    clean = read_atoms(records[min(records)] / "initial.extxyz")[:-2]
    n = len(clean)

    def graph(a):
        return build_graph(a, nl_mult=cfg.constants.neighbor_list_multiplier)

    molecule = build_reactant(
        cfg.reactants[idx].smiles, add_hydrogens=False, random_seed=cfg.kmc.random_seed
    )
    molecule.atoms = read_atoms(
        config.parent / (config.stem + "_structures") / f"feed_{idx}.extxyz"
    )
    molecule.graph = graph(molecule.atoms)
    settings = configured_adsorbate_site_kwargs(cfg)
    settings["prune_stable_only"] = False
    observed = {}
    for number, path in sorted(records.items()):
        a = read_atoms(path / "optimized.extxyz")
        edges = _adsorbate_edges_from_graph(graph(a), n)
        if frozenset((n, n + 1)) not in edges:
            continue
        observed[number] = tuple(
            frozenset(j for e in edges if i in e for j in e if j < n) or None for i in (n, n + 1)
        )
    for tol in tolerances:
        settings["bond_tolerance"] = tol
        sites = find_adsorbate_sites(graph(clean), molecule, **settings)
        lookup = {}
        for site in sites:
            for member in site.members:
                # Either oxygen atom may play either role.
                lookup.setdefault(tuple(member), set()).add(site.iso_class)
                lookup.setdefault(tuple(reversed(member)), set()).add(site.iso_class)
        for number, pair in observed.items():
            matches = lookup.get(pair, set())
            yield dict(
                tolerance_A=tol,
                classes=len(sites),
                source=number,
                contacts=json.dumps([sorted(c or []) for c in pair]),
                matches=json.dumps(sorted(matches)),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("--tolerances", type=float, nargs="+", default=[0.4, 0.6, 0.8, 1.0, 1.2, 1.6])
    args = p.parse_args()
    rows = list(scan(args.config, args.tolerances))
    if not rows:
        raise ValueError("No intact molecules to classify")
    with args.config.with_suffix(".contacts.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
