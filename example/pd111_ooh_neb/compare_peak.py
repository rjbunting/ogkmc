"""Audit highest-segment reruns against the archived all-segment experiment."""

import argparse
import csv
import json
from pathlib import Path

from audit import HERE, distances, energy, load_path, summarize


def log(folder):
    return [json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()]


def compare(folder):
    meta = json.loads((folder / "settings.json").read_text())
    opts, spec = meta["effective"], meta["spec"]
    ref = spec["reference"]
    old = HERE / "results" / ref
    original = json.loads((old / "settings.json").read_text())
    if (
        original["spec"]["input"] != spec["input"]
        or opts["scope"] != "highest"
        or any(k in original and meta[k] != original[k] for k in ("model", "task", "versions"))
    ):
        raise ValueError(f"Incompatible baseline for {folder}")
    if folder.name == ref:
        for k, v in original["effective"].items():
            if k != "scope" and opts[k] != v:
                raise ValueError(f"Changed setting {k} in {folder}")
    base, old_leaves = summarize(old)
    job, leaves = summarize(folder)
    rows = log(folder)
    brackets = [r for r in rows if "bracket" in r]
    old_label = "A"
    # The old child labels depended on the number of simultaneous pins.
    old_trace = log(old)
    for split in brackets:
        old_pins = sorted(
            r["valley"] for r in old_trace if r.get("label") == old_label and r.get("accepted")
        )
        if not old_pins:
            old_label = ""
            break
        j = sum(idx < split["peak"] for idx in old_pins)
        old_label += "LR"[j] if len(old_pins) == 1 else f"_{j}_"
    before = next((s for s in old_leaves if s["segment"] == old_label), {})
    after = leaves[0] if leaves else {}
    if before and after:
        path1 = load_path(old, old_label)
        path2 = load_path(folder, after["segment"])
        if any(distances(path1[i], path2[i]).max() > 1e-4 for i in [0, -1]):
            before = {}
    starts = [
        r
        for r in rows
        if r.get("step") == 0
        and r["climb"]
        and r["label"] == (after.get("segment") or (brackets[-1]["child"] if brackets else "A"))
    ]
    first = starts[0] if starts else {}
    steps = [r for r in rows if "step" in r]
    std = [
        r
        for r in steps
        if not r["climb"] and r["label"] == first.get("label") and r["calls"] == first.get("calls")
    ]
    if first and not (opts["start_climbing"] and first["label"] == "A"):
        hold = opts.get("climb_hold", 1)
        history = steps[: steps.index(first)][-hold:]
        if (
            len(history) != hold
            or not std
            or any(
                r["climb"]
                or r["peak"] != first["peak"]
                or r["label"] != first["label"]
                or r["fmax"] > opts["switch_force"]
                or len(r["energies"]) != len(first["energies"])
                for r in history
            )
        ):
            raise ValueError(f"CI started before the switch criteria in {folder}")
    skipped = [r["omitted_max"] for r in brackets if r["omitted_max"] is not None]
    margin = ""
    if skipped and job["all_pass"]:
        margin = max(energy(load_path(folder, after["segment"]))) - max(skipped)
    check = folder.parent / "checks" / f"{folder.name}_{after.get('segment', '')}" / "check.json"
    validation = json.loads(check.read_text()) if check.exists() else None
    if validation and validation["input"].split("/")[0] != folder.name:
        raise ValueError(f"Mismatched saddle check for {folder}")
    return dict(
        job=folder.name,
        reference=ref,
        original_calls=base["evaluations"],
        original_all_pass=base["all_pass"],
        original_leaf=before.get("segment", ""),
        original_leaf_checks=before.get("checks", ""),
        original_eV=before.get("forward_eV", ""),
        calls=job["evaluations"],
        saved=base["evaluations"] - job["evaluations"],
        checks=job["stopped"] or after["checks"],
        selected_pass=job["all_pass"],
        ooh_negative_modes=(
            sum(v < 0 for v in validation["eigenvalues_eV_A2"]) if validation else ""
        ),
        ooh_descent_pass=(
            validation["left"]["matched"] and validation["right"]["matched"] if validation else ""
        ),
        saddle_check=("passed" if validation["passed"] else "failed") if validation else "untested",
        validation_calls=validation["calls"] if validation else "",
        segment=after.get("segment", ""),
        assignment=after.get("assignment", ""),
        brackets=" ".join(f"{r['bracket'][0]}-{r['bracket'][1]}" for r in brackets),
        coarse_margin_eV=margin,
        forward_eV=after.get("forward_eV", ""),
        switch=opts["switch_force"],
        hold=opts.get("climb_hold", 1),
        maxstep=opts["maxstep"],
        alpha=opts["alpha"],
        initial_images=job["initial_images"],
        added=sum(r.get("added", 0) for r in rows),
        retained=any("retained" in r for r in rows),
        ordinary_steps=sum(r["step"] > 0 and not r["climb"] for r in steps),
        climbing_steps=sum(r["step"] > 0 and r["climb"] for r in steps),
        at_switch=std[-1]["fmax"] if std else "",
        first_ci=first.get("fmax", ""),
        final_neb=after.get("neb_fmax", ""),
        final_physical=after.get("ts_fmax", ""),
        mesh_probes=job["mesh_checks"],
        retries=job["retries"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=HERE / "peak_results")
    root = parser.parse_args().directory
    rows = [compare(trace.parent) for trace in sorted(root.glob("*/trace.jsonl"))]
    if not rows:
        parser.error("No trials")
    with (root / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r["job"], r["calls"], r["checks"], r["forward_eV"])
    matched = [r for r in rows if r["job"] == r["reference"]]
    for label, group in [("Matched", matched), ("Split", [r for r in matched if r["brackets"]])]:
        if not group:
            continue
        before = sum(r["original_calls"] for r in group)
        after = sum(r["calls"] for r in group)
        passes = sum(r["selected_pass"] for r in group)
        print(
            f"{label} {passes}/{len(group)} selected, {before} to {after} calls ({100 * (1 - after / before):.1f}% saved)"
        )


if __name__ == "__main__":
    main()
