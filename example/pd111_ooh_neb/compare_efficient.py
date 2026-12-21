"""Compare independent downhill searches including all changes to the CI band."""

import argparse
import json
from pathlib import Path

from audit import HERE, distances, energy, load_path
from compare_early import paired_barriers, transfers
from compare_rescue import check_recovery
from compare_speed import load, read_rows, score, write_rows

from ogkmc.sites.stability import BandSettings

OLD = HERE / "early_results"


def evaluate(folder, spec):
    cap = load(folder / "settings.json")["spec"]["budget"]
    actual = dict(spec, budget=cap)
    row = score(folder, actual, budget=cap)
    if not 0 < cap <= spec["budget"] or (cap < spec["budget"] and row["calls"] >= cap):
        raise ValueError(f"Unmatched stopping budget in {folder}")
    cfg = BandSettings(**spec["settings"])
    row["recovery"] = check_recovery(folder, cfg, row)
    log = list(map(json.loads, (folder / "trace.jsonl").read_text().splitlines()))
    costs = []
    starts = []
    gaps = []
    valleys = 0
    for i, event in enumerate(log):
        if "valley" in event:
            valleys += event["calls"] - log[i - 1]["calls"]
        if "flank" not in event:
            continue
        if event["side"] != -1:
            if event["side"] != 1 or log[i - 1].get("side") != -1:
                raise ValueError(f"Unpaired release in {folder}")
            continue
        other = log[i + 1]
        if other.get("side") != 1 or any(
            event[k] != other[k] for k in ("label", "peak", "phase_check", "calls")
        ):
            raise ValueError(f"Unpaired release in {folder}")
        starts.append(log[i - 1]["calls"])
        costs.append(other["calls"] - starts[-1])
        gaps = [event["anchor_distance"], other["anchor_distance"]]
    return dict(
        row,
        starts=" ".join(map(str, starts)),
        pairs=" ".join(map(str, costs)),
        downhill=sum(costs),
        valley=valleys,
        gaps=" ".join(map(str, gaps)),
    )


def poses(folder, row):
    band = load_path(folder, row["segment"])
    return band[0], band[1 + energy(band)[1:-1].argmax()], band[-1]


def compare(name, source, spec, target, next_spec):
    a = evaluate(source, spec)
    b = evaluate(target, next_spec)
    delta = [""] * 3
    if a["segment"] and b["segment"]:
        delta = [distances(x, y).max() for x, y in zip(poses(source, a), poses(target, b))]
    return dict(
        case=name,
        prior_calls=a["calls"],
        calls=b["calls"],
        saved=a["calls"] - b["calls"],
        prior_downhill=a["downhill"],
        downhill=b["downhill"],
        prior_valley=a["valley"],
        valley=b["valley"],
        prior_pairs=a["pairs"],
        pairs=b["pairs"],
        starts=b["starts"],
        final_gaps_A=b["gaps"],
        prior_force=a["force_pass"],
        force=b["force_pass"],
        prior_checks=a["checks"],
        checks=b["checks"],
        neb=b["neb"],
        physical=b["peak"],
        endpoints=b["endpoint"],
        prior_eV=a["forward_eV"],
        forward_eV=b["forward_eV"],
        left_change_A=delta[0],
        peak_change_A=delta[1],
        right_change_A=delta[2],
        bracket=b["brackets"],
        segment=b["segment"],
        recovery=b["recovery"],
    )


def check_charges(target, calls):
    path = target / "charges.txt"
    if not path.exists():
        return [], 0
    keys = []
    last = 0
    for i, line in enumerate(path.read_text().splitlines()[1:], start=1):
        count, sha, cumulative = line.split()
        if int(count) != i or len(bytes.fromhex(sha)) != 32 or int(cumulative) - last not in (0, 1):
            raise ValueError(f"Malformed evaluation {i} in {target}")
        last = int(cumulative)
        keys.append(sha)
    if len(keys) != calls:
        raise ValueError(f"Replay counts do not match the trace in {target}")
    return keys, last


def matched(folder, preset):
    reuse = preset == "reuse"
    prior, specs = (load(HERE / n) for n in ("early.json", preset + ".json"))
    if len(specs) != 12 or set(specs) != set(prior):
        raise ValueError("Expected the same twelve Pd inputs")
    for name, spec in specs.items():
        old = prior[name]
        expected = dict(old, settings=dict(old["settings"], efficient_minima=True))
        if reuse:
            expected["settings"]["reuse_curvature"] = True
        cfg = BandSettings.efficient(
            start_climbing=spec["settings"].get("start_climbing", False), reuse_curvature=reuse
        )
        if spec != expected or cfg != BandSettings(**spec["settings"]):
            raise ValueError(f"Different settings or start in {name}")
        row = compare(name, OLD / name, old, folder / name, spec)
        _, hits = check_charges(folder / name, row["calls"])
        yield dict(**row, charged_replays=hits)


def synthetic(folder, presets):
    rows = [r for r in read_rows(OLD / "hidden.csv") if r["preset"] == "adaptive"]
    rows.extend(read_rows(folder / "hidden.csv"))
    for data, seeds in (
        (rows, ("314159", "271828")),
        (read_rows(folder / "paired.csv"), ("20261220", "20261221")),
    ):
        for row in paired_barriers(data, seeds, presets):
            group = [
                r for r in data if all(r[k] == row[k] for k in ("preset", "seed", "landscape"))
            ]
            row["downhill"] = (
                sum(int(r["release_calls"]) for r in group) if "release_calls" in group[0] else ""
            )
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--reuse", action="store_true", help="Audit the curvature transfer grid")
    args = parser.parse_args()
    preset = "reuse" if args.reuse else "efficient"
    presets = ("adaptive", preset)
    folder = args.folder or HERE / (preset + "_results")
    rows = list(matched(folder, preset))
    write_rows(folder / "comparison.csv", rows)
    write_rows(folder / "emt_summary.csv", list(transfers(folder, source=OLD, presets=presets)))
    write_rows(folder / "hidden_summary.csv", list(synthetic(folder, presets)))
    for preset, prefix in zip(presets, ("prior_", "")):
        print(
            preset,
            sum(r[prefix + "force"] for r in rows),
            "force passes,",
            sum(r[prefix + "checks"] == "pass" for r in rows),
            "accepted,",
            sum(r[prefix + "downhill"] for r in rows),
            "downhill,",
            sum(r[prefix + "calls"] for r in rows),
            "total calls",
        )


if __name__ == "__main__":
    main()
