"""Audit downhill endpoint proposals, new searches and cumulative costs."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit import HERE, check_layout, distances, load_path, summarize
from compare_speed import load, score, write_rows
from rebracket import propose

from ogkmc.sites.stability.anchored import BandSettings


def compare(primary, reruns):
    specs = load(HERE / "flanks.json")
    costs = {"ooh_other": summarize(primary / "ooh_other")[0]["evaluations"]}
    for original, check, names in (
        (primary / "ooh_other", "flanks", (("cold_flanks", False), ("same_mesh", True))),
        (primary / "ooh_other", "images", (("neighbor_cold", False), ("neighbor_anchors", True))),
        (reruns / "cold_flanks", "images", (("updated_product", True),)),
        (reruns / "neighbor_cold", "images", (("neighbor_product", True),)),
    ):
        cost = costs[original.name]
        _, [leaf] = summarize(original)
        mesh = next(
            r["probe_energies"]
            for r in map(json.loads, (original / "trace.jsonl").read_text().splitlines())
            if r.get("label") == leaf["segment"] and "probe_energies" in r
        )
        center = 2 * leaf["peak"]
        folder = primary / check / original.name
        band, springs, changed = propose(original, folder)
        data = load(folder / "flanks.json")
        for side, sign in (("left", -1), ("right", 1)):
            index = center + sign * (2 if check == "images" else 1)
            # A fresh evaluation at serialized coordinates can differ by
            # a few microelectronvolts from the in-memory mesh check.
            if data[side].get("probe_index", index) != index or not np.isclose(
                data[side]["midpoint_drop_eV"], mesh[center] - mesh[index], rtol=0, atol=1e-5
            ):
                raise ValueError(f"Wrong {side} starting point in {folder}")
        n = sum(data[side]["calls"] for side in ("left", "right"))
        for key, restart in names:
            spec = specs[key]
            if BandSettings(**spec["settings"]) != BandSettings.robust(start_climbing=restart):
                raise ValueError(f"Different controls on {key}")
            if spec.get("initial_springs") != (springs if restart else None):
                raise ValueError(f"Incorrect spring profile for {key}")
            supplied = load_path(HERE / "inputs", spec["input"])
            expected = band if restart else [band[0], band[-1]]
            check_layout(supplied, expected[0], folder)
            if len(supplied) != len(expected) or any(
                distances(a, b).max() > 1e-7 for a, b in zip(supplied, expected)
            ):
                raise ValueError(f"Endpoint proposal changed in {key}")
            run = score(reruns / key, spec)
            costs[key] = cost + n + run["calls"]
            yield dict(
                source=original.name,
                job=key,
                probe=check,
                changed=" ".join(changed),
                parent=cost,
                relax=n,
                calls=run["calls"],
                route_total=costs[key],
                force_pass=run["force_pass"],
                neb=run["neb"],
                peak=run["peak"],
                endpoints=run["endpoint"],
                checks=run["checks"],
                forward_eV=run["forward_eV"],
            )


def verify_final(primary, reruns, rows):
    """Replay both the force screen and downhill matching from saved poses."""
    costs = {row["job"]: row["route_total"] for row in rows}
    for folder, checks in (
        (primary / "pair20", primary / "flanks/pair20"),
        (reruns / "updated_product", primary / "images/updated_product"),
        (reruns / "neighbor_product", primary / "images/neighbor_product"),
    ):
        job, [leaf] = summarize(folder)
        # Recompute displacement, force and relative energy from the saved files.
        propose(folder, checks)
        data = load(checks / "flanks.json")
        total = costs.get(folder.name, job["evaluations"])
        sides = [data[k] for k in ("left", "right")]
        for side in sides:
            expected = (
                side["force"] <= 0.04
                and side["max_distance_A"] <= 0.25
                and side["midpoint_drop_eV"] > 0
            )
            if expected != side["matched"]:
                raise ValueError(f"Inconsistent downhill check in {folder}")
        yield dict(
            job=folder.name,
            barrier_eV=leaf["forward_eV"],
            neb=leaf["neb_fmax"],
            physical=leaf["ts_fmax"],
            endpoints=leaf["endpoint_fmax"],
            route_total=total,
            with_final_check=total + sum(s["calls"] for s in sides),
            left_A=sides[0]["max_distance_A"],
            right_A=sides[1]["max_distance_A"],
            passed=job["all_pass"] and all(s["matched"] for s in sides),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, default=HERE / "rescue_results")
    parser.add_argument("--reruns", type=Path, default=HERE / "flank_results")
    args = parser.parse_args()
    rows = list(compare(args.primary, args.reruns))
    write_rows(args.reruns / "routes.csv", rows)
    write_rows(args.reruns / "verified.csv", list(verify_final(args.primary, args.reruns, rows)))
    print(f"Verified {len(rows)} alternate paths and their endpoint checks")


if __name__ == "__main__":
    main()
