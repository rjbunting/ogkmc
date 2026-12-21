"""Recheck contact changes on a clean copy. Keep them out of the running KMC graph."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from ogkmc.core.graph import build_graph
from ogkmc.io.calculators import acquire_calculator, build_calculator
from ogkmc.io.config import load_config
from ogkmc.io.extxyz import read_atoms, write_extxyz
from ogkmc.sites.adsorbate import (
    _adsorbate_edges_from_graph,
    _relaxed_adsorbate_positions_in_graph_frame,
)
from ogkmc.structure.optimization import optimise_structure


def contacts(atoms, n, multiplier):
    edges = _adsorbate_edges_from_graph(build_graph(atoms, nl_mult=multiplier), n)
    internal = {e for e in edges if min(e) >= n}
    cliques = [
        frozenset(j for e in edges if i in e for j in e if j < n) or None
        for i in range(n, len(atoms))
    ]
    return internal, cliques


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("--site", type=int, action="append", help="Recheck a selected site index")
    args = p.parse_args()
    cfg = load_config(args.config)
    folder = Path(cfg.output.dir)
    save = args.config.parent / (args.config.stem + "_recheck")
    save.mkdir(exist_ok=True)
    n = len(read_atoms(args.config.parent / (args.config.stem + "_structures") / "slab.extxyz"))
    mult = cfg.constants.neighbor_list_multiplier
    pool = None
    for src in sorted(folder.glob("diagnostics/invalid_adsorption/*/*/diagnostic.json")):
        diagnostic = json.loads(src.read_text())
        if args.site is not None and diagnostic["iso_class"] not in args.site:
            continue
        if diagnostic["invalid_reason"] != "connectivity_changed":
            continue
        label = src.parent.parent.name + "_" + src.parent.name
        if (save / (label + ".json")).exists():
            continue
        a = read_atoms(src.parent / "initial.extxyz")
        b = read_atoms(src.parent / "optimized.extxyz")
        old, _ = contacts(a, n, mult)
        bonds, cliques = contacts(b, n, mult)
        if (
            not any(cliques)
            or old != bonds
            or diagnostic["details"]["max_force_ev_per_ang"] > cfg.adsorption.prune_fmax
        ):
            continue
        clean = build_graph(a[:n], nl_mult=mult)
        if not all(clean.nodes[i]["type"] == "surface" for c in cliques if c for i in c):
            continue
        a.positions[n:] = _relaxed_adsorbate_positions_in_graph_frame(
            clean,
            SimpleNamespace(atom_cliques=cliques),
            b,
            n,
            len(a) - n,
            {i: i for i in range(n)},
            frame_depth=1,
        )
        write_extxyz(save / (label + "_mapped.extxyz"), a)
        if pool is None:
            pool = build_calculator(
                replace(cfg.calculator, copies=1, max_workers=1, gpu_devices=[])
            )
        with acquire_calculator(pool, purpose="verify changed surface contacts") as calc:
            requests = []
            original = calc.calculate

            def observe(*args, **kwargs):
                t = perf_counter()
                value = original(*args, **kwargs)
                requests.append(perf_counter() - t)
                return value

            calc.calculate = observe
            try:
                result = optimise_structure(
                    a,
                    calculator=calc,
                    optimizer=cfg.optimization.optimizer,
                    optimizer_kwargs=cfg.optimization.optimizer_kwargs,
                    fmax=cfg.adsorption.prune_fmax,
                    steps=cfg.adsorption.prune_max_steps,
                    verbose=False,
                )
            finally:
                calc.calculate = original
        write_extxyz(save / (label + "_verified.extxyz"), result)
        final_bonds, final = contacts(result, n, mult)
        row = dict(
            label=diagnostic["reactant_smiles"],
            original_site=diagnostic["iso_class"],
            mapped=[sorted(c or []) for c in cliques],
            observed=[sorted(c or []) for c in final],
            reproduced=(final == cliques and final_bonds == bonds),
            calls=len(requests),
            model_s=sum(requests),
            fmax=float(np.linalg.norm(result.get_forces(), axis=1).max()),
            delta_eV=float(result.get_potential_energy() - diagnostic["details"]["energy_ev"]),
        )
        (save / (label + ".json")).write_text(json.dumps(row, indent=2) + "\n")
        print(row)


if __name__ == "__main__":
    main()
