"""Read the measured call trace and executed events without writing to the simulation."""

import argparse
from collections import Counter, deque
from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path
from statistics import median
from time import sleep, time

import yaml
from ogkmc.species.smiles import canonical_atom_inventory_smiles


@lru_cache(maxsize=None)
def name(label):
    return canonical_atom_inventory_smiles(label, add_hydrogens=False)


class Lines:
    """Read appended complete rows only. Fail loudly on a replaced or truncated stream."""

    def __init__(self, path):
        self.path = path
        self.identity = None
        self.pos = 0

    def read(self):
        if not self.path.exists():
            return
        stat = self.path.stat()
        if (self.identity is not None and self.identity != stat.st_ino) or stat.st_size < self.pos:
            raise ValueError(f"{self.path} restarted. Restart the monitor.")
        self.identity = stat.st_ino
        with self.path.open("rb") as f:
            f.seek(self.pos)
            while f.tell() < stat.st_size:
                line = f.readline()
                if not line.endswith(b"\n"):
                    break
                yield json.loads(line)
                self.pos = f.tell()


class Products:
    def __init__(self, feed):
        self.feed = set(feed)
        self.kinds = Counter()
        self.bonds = Counter()
        self.released = Counter()
        self.direct = Counter()
        self.first = {}
        self.last = {}

    def record(self, event):
        kind = event["kind"]
        self.kinds[kind] += 1
        self.last = {k: event[k] for k in ("step", "time_s")}
        surface_in = Counter(name(s["species"]) for s in event["inputs"] if s["phase"] == "surface")
        for item in event["outputs"]:
            label = name(item["species"])
            if item["phase"] == "surface" and kind == "bond":
                if surface_in[label] > 0:
                    surface_in[label] -= 1
                    continue
                self.bonds[label] += 1
                key = "surface"
            elif item["phase"] == "gas" and label not in self.feed:
                if kind == "desorption" and surface_in[label] > 0:
                    self.released[label] += 1
                    key = "desorption"
                elif kind == "bond":
                    self.direct[label] += 1
                    key = "direct_gas"
                else:
                    continue
            else:
                continue
            self.first.setdefault(f"{key} {label}", event)


class Watch:
    def __init__(self, cfg):
        config = yaml.safe_load(cfg.read_text())
        self.out = Path(config["output"]["dir"])
        self.trace = Lines(cfg.with_suffix(".requests.jsonl"))
        self.events = Lines(self.out / config["output"].get("reactions_filename", "events.jsonl"))
        self.products = Products(
            canonical_atom_inventory_smiles(r["smiles"], add_hydrogens=r["add_hydrogens"])
            for r in config["reactants"]
            if r["partial_pressure_bar"] > 0
        )
        self.archive = cfg.parent / (cfg.stem + "_structures")
        self.last = None
        self.calls = Counter()
        self.recent = deque(maxlen=100)
        self.busy = 0.0
        self.until = 0.0

    def update(self):
        life = json.loads((self.out / "run_manifest.json").read_text())["lifecycle"]
        for row in self.trace.read():
            # Report union time for concurrent calls instead of summing CPU seconds.
            self.recent.append(row["model"])
            self.calls["".join(sorted(row["species"])) or "slab", row["n"]] += 1
            self.last = row
            self.busy += max(0, min(row["model"], row["wall"] - self.until))
            self.until = max(self.until, row["wall"])
        for row in self.events.read():
            self.products.record(row)
        connections = list(self.archive.glob("connection_*"))
        outcomes = Counter()
        for directory in connections:
            if (directory / "stop.txt").exists():
                outcomes["error"] += 1
                continue
            try:
                result = json.loads((directory / "result.json").read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                outcomes["pending"] += 1
            else:
                outcomes[result["status"]] += 1
        result = dict(
            updated_utc=datetime.now(timezone.utc).isoformat(),
            lifecycle=life,
            calls=sum(self.calls.values()),
            by_cell={f"{sp} ({n})": count for (sp, n), count in self.calls.items()},
            bands=sum(1 for _ in self.archive.glob("band_*")) + len(connections),
            connection_outcomes=outcomes,
            verified_links=sum(1 for _ in self.archive.glob("connection_*/verified_pair_*.extxyz")),
            events=sum(self.products.kinds.values()),
            event_kinds=self.products.kinds,
            last_event=self.products.last,
            surface_bond_outputs=self.products.bonds,
            desorbed_nonfeed=self.products.released,
            direct_gas=self.products.direct,
            first_events=self.products.first,
        )
        if self.last:
            result.update(
                last_call=self.last,
                last_call_age_s=round(time() - self.last["wall"], 2),
                median_last_100_s=round(median(self.recent), 4),
                completed_calls_per_min=round(60 * result["calls"] / self.last["elapsed"], 3),
                model_wall_fraction_through_last_call=round(self.busy / self.last["elapsed"], 5),
            )
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument(
        "--interval", type=float, default=0.0, help="Seconds between polls. Zero for one snapshot."
    )
    args = p.parse_args()
    watcher = Watch(args.config)
    target = args.config.with_suffix(".status.json")
    last_summary = None
    while True:
        result = watcher.update()
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(target)
        life = result["lifecycle"]
        summary = (
            life["current_stage"],
            life["status"],
            result["calls"] // 100,
            result["bands"],
            result["events"] if result["events"] < 100 else result["events"] // 1000 + 100,
            tuple(result["first_events"]),
            tuple(sorted(result["connection_outcomes"].items())),
            result["verified_links"],
        )
        if last_summary != summary:
            print(
                result["updated_utc"],
                *summary[:2],
                result["calls"],
                "calls",
                result["bands"],
                "bands",
                result["events"],
                "events",
                result["connection_outcomes"],
                result["verified_links"],
                "links",
                *result["first_events"],
                flush=True,
            )
            last_summary = summary
        if (
            not args.interval
            or life["finished_utc"]
            or life["status"] in {"failed", "completed", "aborted"}
        ):
            return
        sleep(args.interval)


if __name__ == "__main__":
    main()
