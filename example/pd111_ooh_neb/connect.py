"""Check offline surface connections on mapped two-frame EXTXYZ input."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from ogkmc.io.extxyz import read_atoms, write_extxyz
from ogkmc.sites.stability import connect_minima


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--adsorbates",
        type=int,
        nargs="+",
        required=True,
        help="Zero-based indices of the mobile adsorbate atoms",
    )
    parser.add_argument(
        "--diffusion", action="store_true", help="Probe for downhill site relaxation before NEB"
    )
    parser.add_argument("--peak-first", action="store_true")
    parser.add_argument(
        "--defer-site-moves",
        action="store_true",
        help="Save subsequent intervals with no detected molecular edit as unresolved gaps",
    )
    parser.add_argument(
        "--seed",
        action="append",
        type=Path,
        default=[],
        help="Optional aligned CI band, including endpoints",
    )
    parser.add_argument("--max-links", type=int)
    parser.add_argument(
        "--model",
        choices=["uma", "emt"],
        required=True,
        help="UMA-S-1p2 OC20 or EMT numerical control",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.defer_site_moves and (args.diffusion or len(args.adsorbates) < 2):
        parser.error("--defer-site-moves requires a bond search and at least two mobile atoms")
    pair = read_atoms(args.pair, index=":")
    if len(pair) != 2:
        parser.error("Supply exactly two mapped endpoints")
    if args.output.exists():
        parser.error("Choose a new directory to preserve earlier runs")
    seeds = [read_atoms(file, index=":") for file in args.seed]
    if args.model == "uma":
        from study import calculator

        calc = calculator(args.device)
    else:
        from ase.calculators.emt import EMT

        if args.device != "cpu":
            parser.error("EMT uses CPU")

        class Counter(EMT):
            count = 0

            def calculate(self, *args, **kwargs):
                self.count += 1
                return super().calculate(*args, **kwargs)

        calc = Counter()
    folder = args.output
    folder.mkdir(exist_ok=False, parents=True)
    (folder / "settings.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    start = perf_counter()

    def record(event):
        with (folder / "events.jsonl").open("a") as handle:
            print(
                json.dumps(
                    dict(event, calls=calc.count, seconds=perf_counter() - start),
                    default=lambda x: x.tolist(),
                    allow_nan=False,
                ),
                file=handle,
            )

    def release(name, i, frames):
        write_extxyz(folder / f"{name}_{i}.extxyz", frames)

    limits = {} if args.max_links is None else {"max_links": args.max_links}
    answer = connect_minima(
        *pair,
        calc,
        adsorbate_indices=args.adsorbates,
        seeds=seeds,
        diffusion=args.diffusion,
        peak_first=args.peak_first,
        defer_site_moves=args.defer_site_moves,
        record=record,
        save_release=release,
        save_link=lambda i, link: write_extxyz(folder / f"verified_pair_{i}.extxyz", link.path),
        **limits,
    )
    summary = dict(
        status=answer.status,
        maximum_eV=answer.maximum_eV,
        calls=calc.count,
        seconds=perf_counter() - start,
        links=[],
        gaps=[],
    )
    for i, (segment, (fwd, rev)) in enumerate(zip(answer.segments, answer.local_barriers_eV)):
        name = f"link_{i}.extxyz"
        write_extxyz(folder / name, segment.path)
        summary["links"].append(
            dict(file=name, peak=segment.peak, fmax=segment.fmax, forward_eV=fwd, reverse_eV=rev)
        )
    for i, p in enumerate(answer.gaps):
        name = f"gap_{i}.extxyz"
        write_extxyz(folder / name, list(p))
        summary["gaps"].append(name)
    if answer.downhill is not None:
        d = answer.downhill
        write_extxyz(folder / "downhill.extxyz", d.path)
        summary["downhill"] = dict(
            from_index=d.from_index, delta_eV=d.delta_eV, samples=len(d.path)
        )
    output = json.dumps(summary, indent=2, allow_nan=False)
    (folder / "result.json").write_text(output + "\n")
    print(output)
    if answer.status in ("incomplete", "indistinguishable"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
