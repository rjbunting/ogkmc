"""Rebuild CI forces from stored single points and audit every saved segment."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from ase.geometry import find_mic
from ase.io import read, write
from ase.mep import NEB
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent


def fmax(forces):
    return float(np.linalg.norm(forces, axis=1).max())


def energy(ims):
    return np.array([a.get_potential_energy() for a in ims])


def distances(a, b):
    return find_mic(b.positions - a.positions, a.cell, a.pbc)[1]


def load_path(folder, label):
    file = folder / (label + ".extxyz")
    return read(file if file.exists() else folder / (file.name + ".gz"), ":")


def check_layout(images, original, folder):
    frozen = original.constraints[0].get_indices()
    if any(
        not np.array_equal(i.numbers, original.numbers)
        or not np.array_equal(i.pbc, original.pbc)
        or not np.allclose(i.cell, original.cell, rtol=0, atol=1.0e-7)
        or not np.array_equal(i.constraints[0].get_indices(), frozen)
        or distances(original, i)[frozen].max() > 1e-6
        for i in images
    ):
        raise ValueError(f"Layout or frozen atoms changed in {folder}")


def check_flanks(folder, trace, images, opts, label, phase):
    """Independently check saved releases against the band's own two fixed ends."""
    events = [v for v in trace if v.get("label") == label and v.get("phase_check") == phase]
    if [v["side"] for v in events] != [-1, 1] or not opts.get("early_minima"):
        raise ValueError(f"Missing or unexpected releases in {folder}/{label}")
    e = energy(images)
    peak = int(e[1:-1].argmax()) + 1
    for v, end in zip(events, (0, len(images) - 1)):
        idx = peak + v["side"]
        if v["peak"] != peak or v["flank"] != idx:
            raise ValueError(f"Wrong flank index in {folder}/{label}")
        source = e[idx]
        if idx == end:
            probe = next(r for r in trace if r.get("label") == label and "probe_energies" in r)
            source = probe["probe_energies"][2 * peak + v["side"]]
        [pose] = load_path(folder, f"{label}_flank_minimum_{idx}")
        check_layout([pose], images[0], folder)
        gap = distances(images[end], pose).max()
        force = fmax(pose.get_forces())
        value = pose.get_potential_energy()
        if (
            not np.isfinite([gap, force, value, source]).all()
            or abs(gap - v["anchor_distance"]) > 1e-6
            or abs(force - v["fmax"]) > 1e-6
            or abs(value - v["energy"]) > 1e-6
            or force > opts["fmax"] * 0.8 + 1e-6
            or value > source + 0.001001
            or source >= e[peak]
            or v["matched"] != (gap <= opts["pose_tol"])
            or not (v["matched"] or v["accepted"])
            or (v["accepted"] and (v["matched"] or not v["distinct"] or idx == end))
        ):
            raise ValueError(f"Invalid {phase} flank in {folder}/{label}")
    return {v["flank"]: v for v in events if v["accepted"]}


def check_brackets(folder, trace, initial, opts, done):
    """Reconstruct the selected endpoints from parent bands and independent pins."""
    label = "A"
    ends = [initial[0], initial[-1]]
    for r in trace:
        if "bracket" not in r:
            continue
        if r["label"] != label or done[label]["status"] != "split":
            raise ValueError(f"Unexpected parent at {folder}/{label}")
        parent = load_path(folder, label)
        check_layout(parent, initial[0], folder)
        if any(distances(parent[i], ends[i]).max() > 1e-6 for i in [0, -1]):
            raise ValueError(f"Changed parent endpoints at {folder}/{label}")
        e = energy(parent)
        peak = r["peak"]
        i, j = r["bracket"]
        outside = [v for m, v in enumerate(e) if 0 < m < i or j < m < len(e) - 1]
        if (
            outside and (r["omitted_max"] is None or abs(max(outside) - r["omitted_max"]) > 1e-6)
        ) or (not outside and r["omitted_max"] is not None):
            raise ValueError(f"Wrong omitted energy at {folder}/{label}")
        if (
            not (0 <= i < peak < j < len(parent))
            or abs(e[peak] - max(e[1:-1])) > 1e-6
            or abs(e[peak] - r["peak_energy"]) > 1e-6
        ):
            raise ValueError(f"Wrong peak at {folder}/{label}")
        phase = r.get("anchor_source")
        prefix = label
        if phase in ("early", "confirm"):
            pins = check_flanks(folder, trace, parent, opts, label, phase)
            prefix += "_flank"
        else:
            pins = {
                v["valley"]: v
                for v in trace
                if v.get("label") == label and v.get("accepted") and "valley" in v
            }
        if set(pins) != {i, j} - {0, len(e) - 1}:
            raise ValueError(f"Bracket disagrees with pins at {folder}/{label}")
        if phase is None and not set(pins).issubset(
            find_peaks(-e, prominence=opts["prominence"])[0]
        ):
            raise ValueError(f"Pin outside a sampled valley at {folder}/{label}")
        for side, idx in enumerate((i, j)):
            if idx not in pins:
                continue
            [anchor] = load_path(folder, f"{prefix}_minimum_{idx}")
            check_layout([anchor], initial[0], folder)
            if (
                fmax(anchor.get_forces()) > opts["fmax"] + 1e-6
                or abs(anchor.get_potential_energy() - pins[idx]["energy"]) > 1e-6
                or anchor.get_potential_energy() > e[idx] + 0.001001
            ):
                raise ValueError(f"Invalid pin in {folder}/{label}")
            ends[side] = anchor
        label = r["child"]
    return label, ends


def audit_leaf(folder, opts, row, reaction):
    images = load_path(folder, row["label"])
    e = energy(images)
    p = 1 + int(np.argmax(e[1:-1]))
    band = NEB(
        images, method="improvedtangent", climb=row["climb"], k=row.get("springs") or opts["spring"]
    )
    residual = fmax(band.get_forces())
    physical = fmax(images[p].get_forces())
    end = max(fmax(images[i].get_forces()) for i in [0, -1])
    gap = max(distances(a, b).max() for a, b in zip(images, images[1:]))
    pair = [im.get_distance(-2, -1, mic=True) for im in images]
    oo = [im.get_distance(-3, -2, mic=True) for im in images] if reaction == "O2+H" else pair
    if reaction in ("H hop", "O2 hop"):
        kind = reaction
    elif reaction == "O+O":
        kind = "O+O coupling" if pair[0] > 1.9 and pair[-1] < 1.7 else "O motion"
    elif pair[0] > 1.5 and pair[-1] < 1.2:
        kind = "coupling"
    elif pair[0] < 1.2 and pair[-1] < 1.2:
        kind = "OOH motion"
    elif pair[0] > 1.5 and pair[-1] > 1.5:
        kind = "reactant motion"
    else:
        kind = "other"
    valleys = find_peaks(-e, prominence=opts["prominence"])[0]
    issues = []
    if row["status"] != "converged":
        issues.append(row["status"])
    if not row["climb"]:
        issues.append("no climb")
    if len(valleys):
        issues.append("valley")
    if max(physical, residual, end) > opts["fmax"] + 1e-6:
        issues.append("force")
    if gap > opts["max_gap"] + 1e-6:
        issues.append("gap")
    if e[p] <= max(e[0], e[-1]) + 0.001:
        issues.append("peak")
    if reaction in ("O2+H", "O2 hop") and max(oo) > 1.8:
        issues.append("O2 dissociation")
    if (
        kind == "other"
        or (kind == "OOH motion" and max(pair) > 1.3)
        or (kind == "H hop" and min(pair) < 1.0)
    ):
        issues.append("check chemistry")
    if (kind == "coupling" and not 1.15 < pair[p] < 1.90) or (
        kind == "O+O coupling" and not 1.45 < pair[p] < 2.6
    ):
        issues.append("check peak assignment")
    if not np.isfinite([*e, physical, residual, end, gap, *oo, *pair]).all():
        raise ValueError(f"Nonfinite path in {folder}")
    return images, dict(
        job=folder.name,
        segment=row["label"],
        status=row["status"],
        assignment=kind,
        images=len(images) - 2,
        peak=p,
        neb_fmax=residual,
        ts_fmax=physical,
        endpoint_fmax=end,
        max_gap=gap,
        pair="".join(images[0].get_chemical_symbols()[-2:]),
        pair_start=pair[0],
        pair_peak=pair[p],
        pair_end=pair[-1],
        max_OO=max(oo) if reaction != "H hop" else "",
        forward_eV=e[p] - e[0] if not issues else "",
        reverse_eV=e[p] - e[-1] if not issues else "",
        checks="; ".join(issues) if issues else "pass",
    )


def summarize(folder):
    trace = [json.loads(s) for s in (folder / "trace.jsonl").read_text().splitlines()]
    settings = json.loads((folder / "settings.json").read_text())
    opts = settings["effective"]
    spec = settings["spec"]
    initial = read(HERE / "inputs" / (spec["input"] + ".extxyz"), ":")
    final = trace[-1]
    if "complete" not in final:
        raise ValueError(f"Incomplete run {folder.name}")
    done = {r["label"]: r for r in trace if "status" in r}
    stopped = final.get("stop")
    reaction = spec.get("reaction", "O2+H")
    selected = opts.get("scope", "all") == "highest"
    count = 1 if selected else 1 + sum(r.get("accepted", False) for r in trace)
    if not stopped and len(final["leaves"]) != count:
        raise ValueError(f"Missing segment for a relaxed minimum in {folder.name}")
    last, target = initial[0], initial[-1]
    if selected:
        expected, (last, target) = check_brackets(folder, trace, initial, opts, done)
        if not stopped and final["leaves"] != [expected]:
            raise ValueError(f"Missing selected segment in {folder}")
    leaves = []
    names = final["leaves"]
    if stopped:
        # Finished branches form a contiguous prefix because traversal is
        # depth first. Preserve these data without certifying the whole job.
        names = [
            k for k, r in done.items() if r["status"] != "split" and not k.endswith("_attempt1")
        ]
    for name in names:
        images, metrics = audit_leaf(folder, opts, done[name], reaction)
        if opts.get("verify_mesh") and metrics["checks"] == "pass":
            probe = next(
                (r for r in trace if r.get("label") == name and "probe_energies" in r), None
            )
            if (
                probe is None
                or probe["valleys"]
                or max(probe["probe_energies"]) > max(energy(images)) + opts["prominence"]
            ):
                raise ValueError(f"Missing or failed mesh check for {folder.name} {name}")
        if metrics["status"] == "converged" and any("anchor_source" in r for r in trace):
            if check_flanks(folder, trace, images, opts, name, "confirm"):
                raise ValueError(f"Unconfirmed endpoint in {folder}/{name}")
        if distances(last, images[0]).max() > 1e-6:
            raise ValueError(f"Path discontinuity at {folder.name} {name}")
        check_layout(images, initial[0], folder)
        leaves.append(metrics)
        last = images[-1]
    if not stopped and distances(last, target).max() > 1e-6:
        raise ValueError(f"Expected product missing for {folder.name}")
    first50 = [r for r in trace if "step" in r and r["calls"] <= 50 and r["label"] == "A"]
    row = dict(
        job=folder.name,
        scope=opts.get("scope", "all"),
        input=spec["input"],
        reaction=reaction,
        stopped=stopped or "",
        retries=sum("retry" in r for r in trace),
        mesh_checks=sum("probe_energies" in r for r in trace),
        optimizer=opts["optimizer"],
        spring=opts["spring"],
        initial_images=len(initial) - 2 or opts["images"],
        child_images=opts["images"],
        switch=opts["switch_force"],
        steps_per_stage=opts["steps"],
        min_checks=sum("valley" in i or "flank" in i for i in trace),
        pins=sum(i.get("accepted", False) for i in trace),
        evaluations=final["calls"],
        measured_s=final["seconds"],
        ordinary_fmax_at_35=next(
            (r["fmax"] for r in first50 if r["calls"] == 35 and not r["climb"]), ""
        ),
        min_ordinary_fmax_first50=min([r["fmax"] for r in first50 if not r["climb"]], default=""),
        converged_segments=sum(r["checks"] == "pass" for r in leaves),
        total_segments=count,
        all_pass=bool(final["complete"] and leaves and all(r["checks"] == "pass" for r in leaves)),
    )
    return row, leaves


def join_restarts(directory, jobs, segments):
    """Recheck continuity when a separate job replaced one failed leaf."""
    manifest = directory.parent / "chains.json"
    if not manifest.exists():
        return []
    costs = {r["job"]: r["evaluations"] for r in jobs}
    checks = {(r["job"], r["segment"]): r["checks"] for r in segments}
    rows = []
    for name, config in json.loads(manifest.read_text()).items():
        parts = config["parts"]
        contributors = {job for job, _ in parts}.union(config.get("seeds", []))
        if any(job not in costs for job in contributors):
            continue
        geometry = []
        passed = []
        for job, segment in parts:
            path = load_path(directory / job, segment)
            if geometry:
                if (
                    distances(geometry[-1], path[0]).max() > 1e-6
                    or abs(geometry[-1].get_potential_energy() - path[0].get_potential_energy())
                    > 1e-4
                    or not np.array_equal(geometry[-1].numbers, path[0].numbers)
                    or not np.array_equal(
                        geometry[-1].constraints[0].index, path[0].constraints[0].index
                    )
                ):
                    raise ValueError(f"Discontinuous restart before {job}/{segment}")
                path = path[1:]
            geometry.extend(path)
            passed.append(checks[job, segment] == "pass")
        first = parts[0][0]
        source = next(r["input"] for r in jobs if r["job"] == first)
        endpoints = load_path(HERE / "inputs", source)
        if any(distances(geometry[i], endpoints[i]).max() > 1e-6 for i in (0, -1)):
            raise ValueError(f"Original endpoints changed for {name}")
        if all(passed):
            write(directory / (name + ".extxyz"), geometry)
        rows.append(
            dict(
                chain=name,
                segments=len(parts),
                passed=sum(passed),
                all_pass=all(passed),
                evaluations=sum(costs[job] for job in contributors),
                path=" ".join(f"{j}/{s}" for j, s in parts),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    jobs, segments = [], []
    for trace in sorted(args.directory.glob("*/trace.jsonl")):
        job, leaves = summarize(trace.parent)
        jobs.append(job)
        segments.extend(leaves)
    tables = [("jobs", jobs)]
    if segments:
        tables.append(("segments", segments))
    full = [job for job in jobs if job["scope"] == "all"]
    chains = join_restarts(args.directory, full, segments) if full else []
    if chains:
        tables.append(("chains", chains))
    for filename, rows in tables:
        if not rows:
            raise ValueError("No trial results found")
        with (args.directory / (filename + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"Audited {len(jobs)} jobs, {len(segments)} final segments")


if __name__ == "__main__":
    main()
