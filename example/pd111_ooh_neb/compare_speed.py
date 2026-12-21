"""Recompute numerical convergence from raw bands, retaining every failed run."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from ase.io import read

from audit import HERE, distances, load_path, summarize
from guide import prepare
from ogkmc.sites.stability.anchored import BandSettings


def load(path):
    return json.loads(path.read_text())


def write_rows(file, rows):
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def score(folder, spec, *, budget=280):
    meta = load(folder / "settings.json")
    config = BandSettings(**meta["effective"])
    prefix = 0
    if "parent" in spec:
        parent = folder.parent / spec["parent"]
        previous = load_path(parent, spec["band"])
        restart = load_path(HERE / "inputs", spec["input"])
        if len(previous) != len(restart) or any(
            distances(a, b).max() > 1e-7 for a, b in zip(previous, restart)
        ):
            raise ValueError(f"Changed restart in {folder}")
        prefix = json.loads((parent / "trace.jsonl").read_text().splitlines()[-1])["calls"]
    if (
        meta["spec"] != spec
        or config != BandSettings(**spec["settings"])
        or (meta["model"], meta["task"]) != ("uma-s-1p2", "oc20")
        or config.scope != "highest"
        or config.fmax != 0.05
        or spec["budget"] + prefix != budget
    ):
        raise ValueError(f"Inconsistent run settings in {folder}")
    job, segments = summarize(folder)
    calls = job["evaluations"]
    if calls > spec["budget"] or (job["stopped"] and calls != spec["budget"]):
        raise ValueError(f"Invalid evaluation count in {folder}")
    events = [json.loads(s) for s in (folder / "trace.jsonl").read_text().splitlines()]
    if any(x["calls"] > y["calls"] for x, y in zip(events, events[1:])):
        raise ValueError(f"Decreasing evaluation count in {folder}")
    # Restrict diagnostics to the final selected segment. A parent's
    # initially good force can precede a split on the midpoint check.
    label = next((e["child"] for e in reversed(events) if "child" in e), "A")
    ci = [e for e in events if "step" in e and e["label"] == label and e["climb"]]
    best = min(ci, key=lambda e: e["fmax"], default=None)
    leaf = segments[0] if segments else {}
    status = job["stopped"] or leaf["status"]
    # Reject unfinished attempts even when an earlier point passed.
    keys = ("neb_fmax", "ts_fmax", "endpoint_fmax")
    forces = [leaf[k] for k in keys] if leaf else []
    passed = bool(
        forces
        and not job["stopped"]
        and next(e["climb"] for e in events if e.get("status") and e["label"] == leaf["segment"])
        and max(forces) <= config.fmax + 1e-6
    )
    return dict(
        job=folder.name,
        reference=spec.get("reference", ""),
        calls=calls,
        including_parent=calls + prefix,
        force_pass=passed,
        checks=leaf.get("checks", status),
        status=status,
        segment=leaf.get("segment", ""),
        assignment=leaf.get("assignment", ""),
        neb=leaf.get("neb_fmax", ""),
        peak=leaf.get("ts_fmax", ""),
        endpoint=leaf.get("endpoint_fmax", ""),
        best_ci_fmax=best["fmax"] if best else "",
        at_call_including_parent=prefix + best["calls"] if best else "",
        forward_eV=leaf.get("forward_eV", ""),
        pins=job["pins"],
        brackets=" ".join(f"{e['bracket'][0]}-{e['bracket'][1]}" for e in events if "bracket" in e),
        retries=job["retries"],
        probe_calls=sum(len(e["probe_energies"]) // 2 for e in events if "probe_energies" in e),
    )


def compare(folder, manifest, prior, rows):
    result = []
    for name, spec in manifest.items():
        row = rows[name]
        key = spec["reference"]
        old = prior[key]
        if key != old["job"]:
            raise ValueError("Reference mismatch")
        original = load(HERE / "peak.json")[key]

        def frames(job):
            return read(HERE / "inputs" / (job["input"] + ".extxyz"), ":")

        source, actual = frames(original), frames(spec)
        if any(distances(source[i], actual[i]).max() > 1.0e-7 for i in [0, -1]):
            raise ValueError(f"Changed original endpoints for {name}")
        expected, opts = prepare(
            source, start_climbing=original["settings"].get("start_climbing", False)
        )
        if (
            opts != BandSettings(**spec["settings"])
            or len(expected) != len(actual)
            or any(distances(a, b).max() > 1e-6 for a, b in zip(expected, actual))
        ):
            raise ValueError(f"Policy mismatch on {name}")
        result.append(
            dict(
                case=key,
                prior_calls=old["calls"],
                calls=row["calls"],
                saved=old["calls"] - row["calls"],
                prior_force=old["force_pass"],
                force=row["force_pass"],
                prior_checks=old["checks"],
                checks=row["checks"],
                neb=row["neb"],
                physical=row["peak"],
                endpoints=row["endpoint"],
                prior_eV=old["forward_eV"],
                forward_eV=row["forward_eV"],
                job=name,
            )
        )
    write_rows(folder / "comparison.csv", result)
    for label, data in [
        ("prior", list(prior.values())),
        ("fast", [rows[name] for name in manifest]),
    ]:
        calls = [r["calls"] for r in data]
        print(
            label,
            "force",
            sum(r["force_pass"] for r in data),
            "screen",
            sum(r["checks"] == "pass" for r in data),
            "calls",
            sum(calls),
            "median",
            median(calls),
        )
    return result


def bench(folder):
    groups = defaultdict(list)
    for name in ["emt", "stress", "stress_grid", "validation"]:
        for r in read_rows(folder / (name + ".csv")):
            if name == "emt":
                key = ("screen", r["alpha"], r["switch"], r["fraction"], "1")
            else:
                preset = r["preset"]
                if preset == "reference":
                    preset = "ci0.35_hold1_active0.0"
                if preset == "fast":
                    preset = "ci0.7_hold1_active0.18"
                switch, hold, active = preset.split("_")
                key = (
                    "displaced" if int(r["trial"]) else "clean",
                    "20.0",
                    switch[2:],
                    active[6:],
                    hold[4:],
                )
            groups[(name, *key)].append(r)
    summary = []
    for (source, group, alpha, switch, active, hold), data in sorted(groups.items()):
        cases = {(r["metal"], r["facet"], r["adatom"], r.get("trial")) for r in data}
        if len(cases) != len(data) or len(cases) != (72 if group == "displaced" else 24):
            raise ValueError("Missing or duplicate EMT result")
        calls = [int(r["calls"]) for r in data]
        ok = sum(r["status"] == "converged" for r in data)
        force = (
            sum(
                bool(r["fmax"]) and max(float(r["fmax"]), float(r["physical"])) <= 0.05
                for r in data
            )
            if group != "screen"
            else ""
        )
        summary.append(
            dict(
                source=source,
                group=group,
                alpha=alpha,
                switch=switch,
                active=active,
                hold=hold,
                count=len(data),
                force=force,
                converged=ok,
                total=sum(calls),
                median=median(calls),
                p90=np.percentile(calls, 90, method="higher"),
                maximum=max(calls),
            )
        )
    write_rows(folder / "emt_summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=HERE / "speed_results")
    args = parser.parse_args()
    folder = args.directory
    original = {n: s for n, s in load(HERE / "peak.json").items() if n == s["reference"]}
    ref = {n: score(HERE / "peak_results" / n, s) for n, s in original.items()}
    fast = load(HERE / "fast.json")
    if len(fast) != len(ref) or {s["reference"] for s in fast.values()} != set(ref):
        raise ValueError("Unmatched comparison")
    specs = (
        fast
        | load(HERE / "speed.json")
        | load(HERE / "unseen.json")
        | load(HERE / "hold.json")
        | load(HERE / "recovery.json")
    )
    rows = {n: score(folder / n, s) for n, s in sorted(specs.items())}
    if {tr.parent.name for tr in folder.glob("*/trace.jsonl")} != set(rows):
        raise ValueError("Unspecified result")
    write_rows(folder / "trials.csv", list(rows.values()))
    compare(folder, fast, ref, rows)
    bench(folder)
    print(len(rows), "Pd trials,", sum(z["calls"] for z in rows.values()), "evaluations")


if __name__ == "__main__":
    main()
