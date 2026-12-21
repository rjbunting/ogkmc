"""Recover the measured diatomic screening poses and decisions for the Pd(111) run."""

import argparse
import csv
import json
from pathlib import Path
import re

from ase import Atoms
from ase.io import read, write
import numpy as np
import yaml


def read_screen(cfg):
    root = Path(yaml.safe_load(cfg.read_text())["output"]["dir"])
    slab = read(cfg.parent / (cfg.stem + "_structures") / "slab.extxyz")
    text = []
    with cfg.with_suffix(".log").open() as f:
        for line in f:
            if "Stage 6/7" in line:
                break
            text.append(line)
    bad = {}
    for path in root.glob("diagnostics/invalid_adsorption/*/*/diagnostic.json"):
        info = json.loads(path.read_text())
        bad[info["reactant_smiles"], int(info["iso_class"])] = info
    rows = []
    for line in text:
        label = re.search(r"'(.+?)': searching placements", line)
        if label:
            name = label[1]
        match = re.match(r"\s+(STABLE|PRUNED) iso=(\d+):", line)
        if not match:
            continue
        decision, idx = match[1], int(match[2])
        if decision == "STABLE":
            m = re.search(
                r"\((\d+) steps\); relaxed E=([-.\d]+) eV\s+max\|F\|=([.\d]+).*?propagated (\d+)",
                line,
            )
            rigid, e, force, propagated = m.groups()
            members = int(propagated) + 1  # The representative is already optimized.
            note = "retained"
        else:
            error = bad[name, idx]
            details = error["details"]
            rigid, e, force, members = (
                details["rigid_optimizer_steps"],
                details["energy_ev"],
                details["max_force_ev_per_ang"],
                0,
            )
            note = (
                error["invalid_reason"]
                + f" (-{details.get('missing_edge_count')}, +{details.get('extra_edge_count')})"
            )
        rows.append(
            dict(
                species=name,
                site=idx,
                decision=decision,
                reason=note,
                members=int(members),
                rigid_steps=int(rigid),
                E_eV=float(e),
                fmax_eV_A=float(force),
            )
        )
    top = slab.positions[:, 2].max()
    finished = 0
    active = []
    gas = {}
    clean = None
    trials = {}
    with cfg.with_suffix(".requests.jsonl").open() as stream:
        for i, line in enumerate(stream, 1):
            if not line.endswith("\n") or finished == len(rows):
                break
            point = json.loads(line)
            if "screen" in point:
                if point["screen"] is not None:
                    point["index"] = i
                    trials.setdefault(point["screen"], []).append(point)
                elif trials:
                    break
                elif point["n"] == len(slab):
                    clean = point["energy"]
                elif point["n"] == 2:
                    gas[tuple(point["species"])] = point["energy"]
                continue
            # Support the original serial observer without explicit trial IDs.
            if active and point["n"] != len(slab) + 2:
                yield finalize(rows[finished], active, i - 1, slab, gas, clean, top)
                if finished + 1 != len(rows):
                    raise ValueError("Unexpected change of cell during screening")
                return
            if point["n"] == len(slab):
                clean = point["energy"]
                continue
            if point["n"] == 2:
                gas[tuple(point["species"])] = point["energy"]
                continue
            if point["n"] != len(slab) + 2:
                raise ValueError("Expected only isolated diatomics during initial screening")
            if active:
                old = active[-1]
                moved = np.linalg.norm(np.array(old["xyz"]) - point["xyz"], axis=1).max()
                if old["species"] != point["species"] or moved > 0.25:
                    yield finalize(rows[finished], active, i - 1, slab, gas, clean, top)
                    finished += 1
                    active = []
                    if finished == len(rows):
                        return
            active.append(point)
            end = i
    if trials:
        for trial, row in enumerate(rows, 1):
            points = trials[trial]
            yield finalize(row, points, points[-1]["index"], slab, gas, clean, top)
    elif finished < len(rows) and active:
        yield finalize(rows[finished], active, end, slab, gas, clean, top)


def finalize(row, points, end, slab, gas, clean, top):
    final = points[-1]
    if abs(final["energy"] - row["E_eV"]) > 5.1e-5:
        raise ValueError(f"Ambiguous call boundary for {row} at {end}. Inspect the trace.")
    pair = Atoms(final["species"], positions=final["xyz"], cell=slab.cell, pbc=slab.pbc)
    pair.info.update(
        screening_site=row["site"], decision=row["decision"], reference="adsorbate_only"
    )
    row.update(
        first=points[0].get("index", end - len(points) + 1),
        last=end,
        calls=len(points),
        model_s=round(sum(t["model"] for t in points), 2),
        E_eV=round(final["energy"], 7),
        dE_eV=round(final["energy"] - clean - gas[tuple(final["species"])], 5),
        separation_A=round(pair.get_distance(0, 1, mic=True), 5),
        min_height_vs_clean_A=round(pair.positions[:, 2].min() - top, 4),
        tilt_from_normal_deg=round(
            np.degrees(
                np.arccos(
                    np.clip(
                        abs(pair.get_distance(0, 1, mic=True, vector=True)[2])
                        / pair.get_distance(0, 1, mic=True),
                        0,
                        1,
                    )
                )
            ),
            2,
        ),
    )
    return row, pair


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    cfg = p.parse_args().config
    records = list(read_screen(cfg))
    if records:
        with cfg.with_suffix(".screen.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0][0])
            writer.writeheader()
            writer.writerows(r for r, _ in records)
        write(cfg.with_suffix(".adsorbates.extxyz"), [a for _, a in records])


if __name__ == "__main__":
    main()
