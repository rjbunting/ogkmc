"""Rank settings on the same cases, debiting calls spent on failures."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def rank(rows):
    settings = defaultdict(dict)
    cases = set()
    for row in rows:
        key = tuple(row[k] for k in ("optimizer", "spring", "switch_force", "images"))
        case = tuple(row[k] for k in ("metal", "facet", "adatom"))
        if case in settings[key]:
            raise ValueError(f"Duplicate case {case} under {key}")
        settings[key][case] = row
        cases.add(case)
    scores = []
    for (opt, spring, switch, images), group in settings.items():
        if set(group) != cases:
            raise ValueError("Incomplete grid. Cases must match for every configuration.")
        n = sum(r["status"] == "pass" for r in group.values())
        calls = [int(r["calls"]) for r in group.values()]
        scores.append(
            dict(
                optimizer=opt,
                spring=spring,
                switch_force=switch,
                images=images,
                passed=n,
                cases=len(cases),
                total_calls=sum(calls),
                calls_per_success=round(sum(calls) / n, 2) if n else float("inf"),
                median=np.median(calls),
                p90=np.percentile(calls, 90, method="higher"),
                worst=max(calls),
                retries=sum(int(r["retries"]) for r in group.values()),
            )
        )
    return sorted(scores, key=lambda r: (-r["passed"], r["total_calls"], r["p90"], r["worst"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.input.open() as stream:
        result = rank(csv.DictReader(stream))
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
