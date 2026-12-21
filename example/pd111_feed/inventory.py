"""Separate reaction graph control for one molecule of each feed.

Every node conserves explicit atoms. No product or intermediate names are supplied.
This control does not alter the online network or evaluate surface rates.
"""

import argparse
import json
from collections import Counter, deque
from dataclasses import replace
from pathlib import Path

import numpy as np
from ase.io import write
from rdkit import rdBase

from ogkmc.io.calculators import build_calculator
from ogkmc.io.config import load_config
from ogkmc.sites.bond import derive_bond_templates
from ogkmc.species.reactant import ReactantGasUnstableError, build_reactant
from ogkmc.species.smiles import canonical_atom_inventory_smiles, molecule_from_smiles


def inventory(state):
    return Counter(
        atom.GetSymbol()
        for species in state
        for atom in molecule_from_smiles(species, add_hydrogens=False).GetAtoms()
    )


def discover(cfg):
    feed = tuple(
        sorted(
            canonical_atom_inventory_smiles(r.smiles, add_hydrogens=r.add_hydrogens)
            for r in cfg.reactants
            if r.partial_pressure_bar > 0
        )
    )
    if not feed:
        raise ValueError("No gas inputs")
    b = cfg.bond
    paths = {feed: []}
    queue = deque([feed])
    while queue:
        state = queue.popleft()
        # RDKit rejects impossible valences during exhaustive enumeration.
        with rdBase.BlockLogs():
            templates = derive_bond_templates(
                sorted(set(state)),
                add_hydrogens=False,
                bond_types=tuple(b.bond_types),
                include_ring_bonds=b.include_ring_bonds,
                include_dissociation=b.include_dissociation,
                include_coupling=b.include_coupling,
                include_homo_coupling=b.include_homo_coupling,
            )
        for t in templates:
            pair = [t.smiles_a, t.smiles_b]
            bonded = [t.smiles_c]
            for source, dest, enabled in (
                (pair, bonded, b.include_coupling),
                (bonded, pair, b.include_dissociation),
            ):
                if not enabled or Counter(source) - Counter(state):
                    continue
                other = list((Counter(state) - Counter(source)).elements())
                child = tuple(sorted(other + dest))
                if child in paths:
                    continue
                if inventory(child) != inventory(feed):
                    raise ValueError(f"Atom imbalance at {child}")
                paths[child] = [*paths[state], dict(inputs=source, outputs=dest)]
                queue.append(child)
    return feed, paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--gas", action="store_true", help="Also screen non-feed isolated molecules")
    args = p.parse_args()
    cfg = load_config(args.config)
    feed, paths = discover(cfg)
    print("Feed", feed, "conserved inventory", dict(inventory(feed)))
    args.out.mkdir(parents=True, exist_ok=False)
    report = [dict(state=s, steps=steps) for s, steps in paths.items()]
    (args.out / "graph.json").write_text(json.dumps(report, indent=2) + "\n")
    species = sorted({sp for state in paths for sp in state} - set(feed))
    print(len(paths), "reachable inventories, new molecular graphs", species)
    if not args.gas:
        return
    pool = build_calculator(replace(cfg.calculator, copies=1, max_workers=1, gpu_devices=[]))
    for i, label in enumerate(species):
        try:
            reactant = build_reactant(
                label,
                add_hydrogens=False,
                calculator=pool,
                random_seed=cfg.kmc.random_seed,
                partial_pressure_bar=0.0,
                nl_mult=cfg.constants.neighbor_list_multiplier,
                optimizer=cfg.optimization.optimizer,
                optimizer_kwargs=cfg.optimization.optimizer_kwargs,
            )
        except ReactantGasUnstableError as e:
            row = dict(label=label, rejected=str(e))
        else:
            atoms = reactant.atoms
            filename = f"gas_{i}.extxyz"
            atoms.info["species_label"] = label
            write(args.out / filename, atoms)
            row = dict(
                label=label,
                formula=atoms.get_chemical_formula(),
                energy_eV=reactant.energy,
                file=filename,
                fmax=float(np.linalg.norm(atoms.get_forces(), axis=1).max()),
            )
        print(row)
        with (args.out / "gas.jsonl").open("a") as f:
            print(json.dumps(row), file=f)


if __name__ == "__main__":
    main()
