"""Check a single surface preset against matched archived starts and budgets."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
from audit import HERE, energy, load_path
from compare_speed import load, read_rows, score, write_rows
from scipy.signal import find_peaks

from ogkmc.sites.stability.anchored import BandSettings


def check_recovery(folder, config, row):
    events = [json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()]
    restarts = {}
    for i, event in enumerate(events):
        if "peak_restart" not in event:
            continue
        label = event["label"]
        if label in restarts:
            raise ValueError(f"Repeated recovery in {folder}/{label}")
        seed = events[i - 1]
        if (
            seed["label"] != label + "_peak_attempt1"
            or seed["status"] not in {"stalled", "step_limit"}
            or not seed["climb"]
            or not config.fmax < seed["fmax"] <= 3 * config.fmax
            or event["calls"] != seed["calls"] + 2
        ):
            raise ValueError(f"Invalid recovery start in {folder}/{label}")
        path = load_path(folder, seed["label"])
        e = energy(path)
        peak = event["peak_restart"]
        midpoint = event["adjacent"]
        missed = max(midpoint) > e[peak] + config.prominence
        if peak != 1 + np.argmax(e[1:-1]) or len(midpoint) != 2 or missed != event["missed"]:
            raise ValueError(f"Invalid peak probes in {folder}/{label}")
        branch = events[i + 1]
        if missed:
            both = min(midpoint) > e[peak]
            key = "refine_both" if both else "refine_interval"
            target = peak if both else peak - 1 + int(np.argmax(midpoint))
            if branch.get(key) != target or branch["added"] != 2:
                raise ValueError(f"Wrong refinement in {folder}/{label}")
            restarts[label] = "both flanks" if both else "one flank"
        else:
            if branch.get("local_step") != 0 or branch["peak"] != peak:
                raise ValueError(f"Wrong peak restart in {folder}/{label}")
            restarts[label] = "local"
    if row["status"] == "converged":
        label = row["segment"]
        path = load_path(folder, label)
        e = energy(path)
        mesh = next(
            r for r in reversed(events) if r.get("label") == label and "probe_energies" in r
        )
        probed = np.array(mesh["probe_energies"])
        if (
            not np.isfinite(probed).all()
            or len(probed) != 2 * len(path) - 1
            or not np.allclose(probed[::2], e, rtol=0, atol=1e-6)
            or len(find_peaks(-probed, prominence=config.prominence)[0])
            or max(probed) > max(e) + config.prominence
            or not row["force_pass"]
        ):
            raise ValueError(f"Unverified convergence in {folder}/{label}")
    return " ".join(f"{k} {v}" for k, v in restarts.items())


def matched(folder):
    manifest = load(HERE / "rescue.json")
    references = {**load(HERE / "fast.json"), **load(HERE / "unseen.json")}
    if {s["baseline"] for s in manifest.values()} != set(references) or len(manifest) != len(
        references
    ):
        raise ValueError("Matched suite is incomplete")
    for name, spec in manifest.items():
        prior = references[spec["baseline"]]
        config = BandSettings.robust(start_climbing=prior["settings"].get("start_climbing", False))
        if (
            config != BandSettings(**spec["settings"])
            or spec["input"] != prior["input"]
            or spec.get("reaction") != prior.get("reaction")
            or spec["budget"] != prior["budget"]
        ):
            raise ValueError(f"Unmatched inputs or controls for {name}")
        old = score(HERE / "speed_results" / spec["baseline"], prior)
        new = score(folder / name, spec)
        yield dict(
            case=name,
            prior_calls=old["calls"],
            calls=new["calls"],
            saved=old["calls"] - new["calls"],
            prior_force=old["force_pass"],
            force=new["force_pass"],
            prior_checks=old["checks"],
            checks=new["checks"],
            neb=new["neb"],
            physical=new["peak"],
            endpoints=new["endpoint"],
            prior_eV=old["forward_eV"],
            forward_eV=new["forward_eV"],
            bracket=new["brackets"],
            recovery=check_recovery(folder / name, config, new),
        )


def transfers(folder):
    for name in ("stress", "validation", "fresh"):
        original = (
            folder / "fresh_baselines.csv"
            if name == "fresh"
            else HERE / "speed_results" / (name + ".csv")
        )
        rows = read_rows(original) + read_rows(folder / (name + ".csv"))
        canonical = None
        for preset in ("reference", "fast", "robust"):
            subset = [r for r in rows if r["preset"] == preset]
            keys = {(r["metal"], r["facet"], r["adatom"], r["trial"]) for r in subset}
            if (
                len(keys) != len(subset)
                or len(keys) != (96 if name == "stress" else 72)
                or (canonical is not None and keys != canonical)
            ):
                raise ValueError(f"Unmatched EMT inputs for {name}/{preset}")
            canonical = keys
            calls = [int(r["calls"]) for r in subset]
            force = [
                r
                for r in subset
                if r["fmax"]
                and r["physical"]
                and max(float(r["fmax"]), float(r["physical"])) <= 0.05
            ]
            yield dict(
                suite=name,
                preset=preset,
                count=len(keys),
                forces=len(force),
                accepted=sum(r["status"] == "converged" for r in subset),
                recoveries=sum(int(r.get("recoveries", 0)) for r in subset),
                total=sum(calls),
                median=median(calls),
                worst=max(calls),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=HERE / "rescue_results")
    folder = parser.parse_args().folder
    rows = list(matched(folder))
    write_rows(folder / "comparison.csv", rows)
    write_rows(folder / "emt_summary.csv", list(transfers(folder)))
    for prefix in ("prior_", ""):
        print(
            prefix or "robust",
            sum(r[prefix + "force"] for r in rows),
            "force passes,",
            sum(r[prefix + "checks"] == "pass" for r in rows),
            "accepted,",
            sum(r[prefix + "calls"] for r in rows),
            "evaluations",
        )


if __name__ == "__main__":
    main()
