"""Compare the same Pd inputs, counting the previous external OO–H releases."""

import argparse
import json
from pathlib import Path

from audit import HERE, distances, load_path
from compare_flanks import compare, verify_final
from compare_rescue import check_recovery
from compare_speed import load, read_rows, score, write_rows

from ogkmc.sites.stability import BandSettings


def matched(folder):
    old_runs = HERE / "rescue_results"
    restarts = HERE / "flank_results"
    # Rebuild the full old cost from the traces and all three pairs of relaxations.
    routes = list(compare(old_runs, restarts))
    baseline = next(
        r for r in verify_final(old_runs, restarts, routes) if r["job"] == "neighbor_product"
    )
    if not baseline["passed"]:
        raise ValueError("Old OO–H baseline no longer passes verification")
    specs = load(HERE / "early.json")
    prior = load(HERE / "rescue.json")
    if set(specs) != set(prior):
        raise ValueError("Incomplete matched inputs")
    for name, spec in specs.items():
        ref = prior[name]
        cfg = BandSettings.adaptive(start_climbing=ref["settings"].get("start_climbing", False))
        if (
            BandSettings(**spec["settings"]) != cfg
            or spec["baseline"] != name
            or any(spec.get(k) != ref.get(k) for k in ("input", "reaction", "initial_springs"))
        ):
            raise ValueError(f"Different input or controls in {name}")
        old = score(old_runs / name, ref)
        current = folder / name
        # The first control runs used a tighter stop. They can only
        # stand in for the final grid if they finished strictly below it
        # and the new release logic could not have changed any step.
        cap = load(current / "settings.json")["spec"]["budget"]
        if not 0 < cap <= spec["budget"]:
            raise ValueError(f"Unexpected cap in {name}")
        new = score(current, dict(spec, budget=cap), budget=cap)
        events = list(map(json.loads, (current / "trace.jsonl").read_text().splitlines()))
        if new["calls"] >= cap and cap != spec["budget"]:
            raise ValueError(f"Old budget may have affected {name}")
        # The directional-derivative guard was added after these jobs.
        # Check a conservative bound using the largest gap anywhere.
        for i, e in enumerate(events):
            if e.get("phase") != "climb" or not 1 < e["peak"] < len(e["energies"]) - 2:
                continue
            if (
                e["step"] == 0
                and i
                and events[i - 1].get("phase") in ("ordinary", "focus")
                and e["gap"] + cfg.pose_tol >= cfg.max_gap
            ):
                raise ValueError(f"Re-evaluate CI entry in {name}")
            if (
                cap != spec["budget"]
                and e["step"] % cfg.interval == 0
                and e["gap"] + 2 * cfg.maxstep >= cfg.max_gap
                and cfg.fmax < e["physical"] <= e["fmax"] <= 3 * cfg.fmax
            ):
                raise ValueError(f"Re-evaluate late flank trigger in {name}")
        timings = []
        for n, event in enumerate(events):
            if event.get("side") != -1:
                continue
            following = events[n + 1]
            if following.get("side") != 1 or following.get("label") != event["label"]:
                raise ValueError(f"Incomplete release pair in {name}")
            previous = events[n - 1]
            timings.append((previous["calls"], following["calls"] - previous["calls"]))
        total = old["calls"]
        prior_barrier = old["forward_eV"]
        prior_checks = old["checks"]
        old_poses = old_runs / name
        old_label = old["segment"]
        if name == "ooh_other":
            total = baseline["with_final_check"]
            prior_barrier = baseline["barrier_eV"]
            prior_checks = "pass"
            old_poses, old_label = restarts / baseline["job"], "A"
        delta = ["", ""]
        if new["segment"]:
            before = load_path(old_poses, old_label)
            after = load_path(current, new["segment"])
            delta = [distances(before[k], after[k]).max() for k in (0, -1)]
        yield dict(
            case=name,
            run_cap=cap,
            prior_search=old["calls"],
            prior_total=total,
            calls=new["calls"],
            saved=total - new["calls"],
            prior_force=old["force_pass"],
            force=new["force_pass"],
            prior_checks=prior_checks,
            checks=new["checks"],
            neb=new["neb"],
            physical=new["peak"],
            endpoints=new["endpoint"],
            prior_eV=prior_barrier,
            forward_eV=new["forward_eV"],
            left_change_A=delta[0],
            right_change_A=delta[1],
            bracket=new["brackets"],
            flank_start_calls=" ".join(str(t[0]) for t in timings),
            flank_calls=sum(t[1] for t in timings),
            recovery=check_recovery(current, cfg, new),
        )


def transfers(folder, *, source=HERE / "rescue_results", presets=("robust", "adaptive")):
    for name, count in (("stress", 96), ("validation", 72), ("fresh", 72)):
        old = read_rows(source / (name + ".csv"))
        current = read_rows(folder / (name + ".csv"))

        def keys(rows):
            return [(r["metal"], r["facet"], r["adatom"], r["trial"]) for r in rows]

        if len(set(keys(old))) != count or len(old) != count or keys(old) != keys(current):
            raise ValueError(f"Unmatched transfer cases in {name}")
        for preset, runs in zip(presets, (old, current)):
            if not all(r["preset"] == preset for r in runs):
                raise ValueError(f"Mixed presets in {name}")
            yield dict(
                suite=name,
                preset=preset,
                count=count,
                forces=sum(
                    bool(r["physical"] and r["fmax"])
                    and max(float(r["physical"]), float(r["fmax"])) <= 0.05
                    for r in runs
                ),
                accepted=sum(r["status"] == "converged" for r in runs),
                calls=sum(int(r["calls"]) for r in runs),
                flank_releases=sum(int(r.get("flanks", 0)) for r in runs),
            )


def hidden_barriers(folder):
    rows = read_rows(folder / "hidden.csv")
    yield from paired_barriers(rows, ("314159", "271828"), ("robust", "adaptive"))


def paired_barriers(rows, seeds, presets):
    if len(rows) != 384:
        raise ValueError("Expected 192 paired analytic paths")
    for seed in seeds:
        for landscape in ("central", "tied"):
            canonical = None
            for preset in presets:
                selected = [
                    r
                    for r in rows
                    if (r["seed"], r["landscape"], r["preset"]) == (seed, landscape, preset)
                ]
                keys = {(r["period"], r["height"], r["bend"], r["trial"]) for r in selected}
                if (
                    len(selected) != 48
                    or len(keys) != 48
                    or (canonical is not None and keys != canonical)
                ):
                    raise ValueError("Unpaired channel paths")
                canonical = keys
                correct = 0
                for r in selected:
                    a = float(r["period"])
                    valid = (0, 1, 2) if landscape == "tied" else (1,)
                    local = any(
                        max(abs(float(r["left"]) - i * a), abs(float(r["right"]) - (i + 1) * a))
                        < 0.03
                        for i in valid
                    )
                    passed = (
                        local
                        and r["status"] == "converged"
                        and float(r["force"]) <= 0.05
                        and abs(float(r["barrier"]) - float(r["height"])) < 0.005
                    )
                    if passed != (r["correct"] == "True"):
                        raise ValueError("Mismatched analytic barrier result")
                    correct += passed
                yield dict(
                    seed=seed,
                    landscape=landscape,
                    preset=preset,
                    count=len(selected),
                    correct=correct,
                    early=sum(r["early"] == "True" for r in selected),
                    calls=sum(int(r["calls"]) for r in selected),
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=HERE / "early_results")
    folder = parser.parse_args().folder
    rows = list(matched(folder))
    write_rows(folder / "comparison.csv", rows)
    write_rows(folder / "emt_summary.csv", list(transfers(folder)))
    write_rows(folder / "hidden_summary.csv", list(hidden_barriers(folder)))
    for prefix, metric in (("prior_", "prior_total"), ("", "calls")):
        print(
            prefix or "adaptive",
            sum(r[prefix + "force"] for r in rows),
            "force passes,",
            sum(r[prefix + "checks"] == "pass" for r in rows),
            "accepted,",
            sum(r[metric] for r in rows),
            "evaluations",
        )


if __name__ == "__main__":
    main()
