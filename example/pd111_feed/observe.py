"""Record model calls, structures and optional parallel initial screening."""

import argparse
from pathlib import Path
from threading import Lock, get_ident, local
from time import monotonic, time
import json
import os
import numpy as np
import torch

torch.set_num_threads(int(os.environ.get("OGKMC_TORCH_THREADS", "4")))
from fairchem.core import FAIRChemCalculator
from ogkmc.cli.main import main

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("config", type=Path)
parser.add_argument("--parallel-screen", action="store_true")
opts = parser.parse_args()
cfg = opts.config
current = local()
screening = False
out = cfg.with_suffix(".requests.jsonl")
start = monotonic()
guard = Lock()
original = FAIRChemCalculator.calculate
print("PID", os.getpid(), "wall", time(), "threads", torch.get_num_threads(), flush=True)


def observe(self, *args, **kwargs):
    t = monotonic()
    result = original(self, *args, **kwargs)
    dt = monotonic() - t
    a = self.atoms
    ii = np.flatnonzero(a.numbers != 46)
    f = np.asarray(self.results["forces"], dtype=float)
    rec = dict(
        wall=time(),
        elapsed=round(monotonic() - start, 4),
        model=round(dt, 6),
        thread=get_ident(),
        band=getattr(current, "band", None),
        screen=getattr(current, "trial", None) if screening else None,
        n=len(a),
        energy=float(self.results["energy"]),
        raw_max=float(np.linalg.norm(f, axis=1).max()),
        species=[a[i].symbol for i in ii],
        xyz=a.positions[ii].round(6).tolist(),
    )
    with guard, out.open("a") as h:
        print(json.dumps(rec, separators=(",", ":")), file=h)
    return result


FAIRChemCalculator.calculate = observe
import ogkmc.cli.pipeline as pipeline
import ogkmc.sites.adsorbate as adsorption
import ogkmc.structure as structure
from ogkmc.io.extxyz import write_extxyz as write
from ogkmc.sites.stability import anchored, connection
from ogkmc.io.atoms import copy_atoms_with_results
from uuid import uuid4
from functools import wraps

archive = cfg.parent / (cfg.stem + "_structures")
if out.exists():
    raise FileExistsError(f"Refusing to combine two call traces in {out}")
archive.mkdir(exist_ok=False)


def observe_stage(name):
    fn = getattr(pipeline, name)

    @wraps(fn)
    def wrapper(*args, **kwargs):
        value = fn(*args, **kwargs)
        if name == "prepare_calculator" and opts.parallel_screen:
            value.resource.parallel_screening = True
            print("Parallel initial screening enabled", flush=True)
        if name == "prepare_structure" and value.atoms is not None:
            write(archive / "slab.extxyz", copy_atoms_with_results(value.atoms))
        if name == "prepare_reactants":
            for i, item in enumerate(value):
                write(archive / f"feed_{i}.extxyz", copy_atoms_with_results(item.atoms))
        return value

    setattr(pipeline, name, wrapper)


for step in ("prepare_calculator", "prepare_structure", "prepare_reactants"):
    observe_stage(step)

execute = pipeline.execute_kmc_stage


@wraps(execute)
def observe_kmc(cfg, identity, context, **kwargs):
    if opts.parallel_screen:
        context.calculator.parallel_screening = False
    return execute(cfg, identity, context, **kwargs)


pipeline.execute_kmc_stage = observe_kmc
prepare_sites = pipeline.prepare_adsorbate_sites


@wraps(prepare_sites)
def observe_screen(*args, **kwargs):
    """Preserve relaxed slabs before the graph projects them onto the clean lattice."""
    global screening
    optimize = structure.optimise_structure
    folder = archive / "screen"
    folder.mkdir()
    prune = adsorption.prune_unstable_adsorbate_sites
    build = adsorption._build_pruning_atoms
    offset = 0
    ids = {}

    @wraps(prune)
    def index_sites(G, adsorbate_sites, *a, **kw):
        nonlocal offset
        ids.clear()
        for i, site in enumerate(adsorbate_sites, offset + 1):
            ids[id(site)] = i
        offset += len(adsorbate_sites)
        return prune(G, adsorbate_sites, *a, **kw)

    @wraps(build)
    def index_trial(G, ms, *a, **kw):
        current.trial = ids[id(ms)]
        return build(G, ms, *a, **kw)

    @wraps(optimize)
    def capture(*a, **kw):
        try:
            value = optimize(*a, **kw)
            write(folder / f"relaxed_{current.trial:03d}.extxyz", value)
            return value
        finally:
            current.trial = None

    adsorption.prune_unstable_adsorbate_sites = index_sites
    adsorption._build_pruning_atoms = index_trial
    structure.optimise_structure = capture
    screening = True
    try:
        return prepare_sites(*args, **kwargs)
    finally:
        screening = False
        structure.optimise_structure = optimize
        adsorption.prune_unstable_adsorbate_sites = prune
        adsorption._build_pruning_atoms = build


pipeline.prepare_adsorbate_sites = observe_screen
connect = connection.connect_minima


@wraps(connect)
def trace_connection(initial, final, calculator, **kwargs):
    """Keep intermediate links even for a rejected or interrupted parent."""
    folder = archive / ("connection_" + uuid4().hex[:12])
    folder.mkdir()
    current.band = folder.name
    record = kwargs.pop("record")
    save_link = kwargs.pop("save_link", None)
    save_release = kwargs.pop("save_release", None)

    def dump(file, value):
        file.write_text(json.dumps(value, indent=2, default=lambda x: x.tolist()) + "\n")

    def report(row):
        with (folder / "trace.jsonl").open("a") as handle:
            print(json.dumps(dict(row, wall=time()), default=lambda x: x.tolist()), file=handle)
        record(row)

    def capture(i, segment):
        write(folder / f"verified_pair_{i}.extxyz", segment.path)
        if save_link:
            save_link(i, segment)

    def release(name, side, frames):
        write(folder / f"{name}_{side}.extxyz", frames)
        if save_release:
            save_release(name, side, frames)

    try:
        write(folder / "endpoints.extxyz", [initial.copy(), final.copy()])
        settings = {k: v for k, v in kwargs.items() if not callable(v) and k != "seeds"}
        dump(folder / "settings.json", dict(settings, seeded=bool(kwargs.get("seeds"))))
        answer = connect(
            initial,
            final,
            calculator,
            record=report,
            save_link=capture,
            save_release=release,
            **kwargs,
        )
        for i, link in enumerate(answer.segments):
            write(folder / f"link_{i}.extxyz", link.path)
        for i, gap in enumerate(answer.gaps):
            write(folder / f"gap_{i}.extxyz", list(gap))
        if answer.downhill:
            write(folder / "downhill.extxyz", answer.downhill.path)
        dump(
            folder / "result.json",
            dict(
                status=answer.status,
                maximum_eV=answer.maximum_eV,
                local_barriers_eV=answer.local_barriers_eV,
                gaps=len(answer.gaps),
                forces=[x.fmax for x in answer.segments],
            ),
        )
        return answer
    except (Exception, KeyboardInterrupt) as exc:
        (folder / "stop.txt").write_text(f"{type(exc).__name__} {exc}\n")
        raise
    finally:
        current.band = None


connection.connect_minima = trace_connection
solve = anchored.run_anchored_neb


@wraps(solve)
def traced(path, calculator, settings, **kwargs):
    from dataclasses import asdict

    d = archive / ("band_" + uuid4().hex[:12])
    d.mkdir()
    (d / "settings.json").write_text(json.dumps(asdict(settings), indent=2))
    write(d / "initial.extxyz", [a.copy() for a in path])
    record, save, save_minimum = (kwargs.pop(k) for k in ("record", "save", "save_minimum"))

    def report(row):
        with (d / "trace.jsonl").open("a") as handle:
            print(json.dumps(dict(row, wall=time(), thread=get_ident())), file=handle)
        record(row)

    def capture(segment):
        write(d / (segment.label + ".extxyz"), segment.path)
        report(
            dict(
                label=segment.label,
                status=segment.status,
                force=segment.fmax,
                peak=segment.peak,
                springs=segment.springs,
            )
        )
        save(segment)

    def keep(label, index, a):
        write(d / f"{label}_minimum_{index}.extxyz", a)
        save_minimum(label, index, a)

    try:
        return solve(
            path, calculator, settings, record=report, save=capture, save_minimum=keep, **kwargs
        )
    except Exception as exc:
        (d / "stop.txt").write_text(f"{type(exc).__name__} {exc}\n")
        raise


anchored.run_anchored_neb = traced
raise SystemExit(main(["--debug", "run", str(cfg)]))
