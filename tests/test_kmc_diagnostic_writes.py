"""Invalid KMC diagnostics are published once per change and repaired on resume."""

from __future__ import annotations

import json
from collections import Counter
from types import SimpleNamespace

import networkx as nx
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read

from ogkmc.io import persistence
from ogkmc.io.checkpoint import load_checkpoint, make_checkpoint_state, save_checkpoint
from ogkmc.io.persistence import ReactionWriter
from ogkmc.io.reaction_index import load_reaction_index


def _failed_site():
    atoms = Atoms("H", positions=[[1.0, 0.0, 0.0]])
    atoms.calc = SinglePointCalculator(atoms, energy=0.2, forces=[[0.1, 0.0, 0.0]])
    lc = SimpleNamespace(
        lateral_class=2,
        stable=False,
        invalid_reason="unstable endpoint",
        atoms_occupied=atoms,
        atoms_ab=atoms,
        atoms_a=atoms,
        neb_minimum_checks=[{"result": {"stable": False}}, {"result": {"stable": True}}],
        atoms_neb_minimum_candidates=[atoms.copy(), atoms.copy()],
        atoms_neb_minimum_source_bands=[[atoms.copy(), atoms.copy()]],
        atoms_neb_path=[atoms.copy(), atoms.copy()],
    )
    site = SimpleNamespace(
        reactant="[H]",
        iso_class=4,
        template=SimpleNamespace(smiles_a="[H]", smiles_b="[H]", smiles_c="[H][H]"),
        lateral_classes=[lc],
    )
    return site, lc


@pytest.fixture
def published(monkeypatch):
    writes = Counter()

    def count(fn):
        def wrapped(path, value):
            writes[path.name] += 1
            return fn(path, value)

        return wrapped

    for name in ("_atomic_json", "_atomic_extxyz"):
        monkeypatch.setattr(persistence, name, count(getattr(persistence, name)))
    return writes


@pytest.mark.parametrize("kind", ["diffusion", "bond"])
def test_only_modified_diagnostic_files_are_published(tmp_path, published, kind):
    site, lc = _failed_site()
    with ReactionWriter(tmp_path) as writer:
        write = getattr(writer, "write_invalid_" + kind)
        folder = write(site, lc, step=3)
        assert published["candidate_0000.json"] == published["results.json"] == 1
        assert published["reaction.json"] == 1
        published.clear()
        for step in range(4, 104):
            assert write(site, lc, step=step) == folder
        assert not published

        lc.neb_minimum_checks[0]["result"]["stable"] = True
        write(site, lc, step=104)
        assert published == {"candidate_0000.json": 1, "results.json": 1, "reaction.json": 1}
        for path in ("candidate_0000.json", "results.json"):
            contents = json.loads((folder / "minimum_checks" / path).read_text())
            assert contents == (
                lc.neb_minimum_checks if path == "results.json" else lc.neb_minimum_checks[0]
            )

        published.clear()
        lc.atoms_neb_minimum_source_bands[0][0].positions[0, 0] = 2
        write(site, lc, step=105)
        assert published == {"candidate_0000_source_band.extxyz": 1}
        assert (
            read(folder / "minimum_checks/candidate_0000_source_band.extxyz", 0).positions[0, 0]
            == 2
        )

        published.clear()
        lc.invalid_reason = "updated failure"
        write(site, lc, step=106)
        assert published == {"reaction.json": 1}
    payload = json.loads((folder / "reaction.json").read_text())
    assert payload["discovery_step"] == 3
    assert payload["invalid_reason"] == "updated failure"
    definitions = load_reaction_index(tmp_path / "reactions/index.jsonl")
    assert len(definitions) == 1
    assert (
        definitions[payload["reaction_id"]]["definition"]["description"] == payload["description"]
    )


@pytest.mark.parametrize(
    "kind, endpoint, metadata",
    [
        ("adsorption", "occupied.extxyz", "diagnostic.json"),
        ("diffusion", "state_a.extxyz", "reaction.json"),
        ("bond", "state_ab.extxyz", "reaction.json"),
        ("bare", "state_ab.extxyz", "diagnostic.json"),
    ],
)
def test_checkpoint_reconciles_missing_files_once(tmp_path, published, kind, endpoint, metadata):
    site, lc = _failed_site()
    if kind == "bare":
        lc._seed_only = True
        lc.members = []

    def persist(writer, candidate, step):
        state = candidate.lateral_classes[0]
        if kind == "bare":
            return writer.write_bare_neb(candidate, state, kind="bond", step=step)
        return getattr(writer, "write_invalid_" + kind)(candidate, state, step=step)

    with ReactionWriter(tmp_path) as writer:
        folder = persist(writer, site, 7)
    graph = nx.Graph()
    graph.graph["candidate"] = site
    state = make_checkpoint_state(step=12, time_s=0, graph=graph, adsorbate_sites=[])
    saved = save_checkpoint(tmp_path / "cp.pkl", state)
    missing = [folder / endpoint]
    if kind != "adsorption":
        missing += [
            folder / "minimum_checks/candidate_0001.json",
            folder / "minimum_checks/results.json",
            folder / "minimum_checks/candidate_0000_source_band.extxyz",
        ]
    originals = {path: path.read_bytes() for path in missing}
    for path in missing:
        path.unlink()
    published.clear()
    restored = load_checkpoint(saved).graph.graph["candidate"]
    with ReactionWriter(tmp_path, append=True, checkpoint_step=12) as writer:
        assert persist(writer, restored, 12) == folder
        persist(writer, restored, 13)
    assert published == Counter(path.name for path in missing)
    assert all(path.read_bytes() == previous for path, previous in originals.items())
    assert json.loads((folder / metadata).read_text())["discovery_step"] == 7


def test_failed_publication_is_retried_and_changes_in_forces_are_seen(
    tmp_path, monkeypatch, published
):
    site, lc = _failed_site()
    with ReactionWriter(tmp_path) as writer:
        folder = writer.write_invalid_adsorption(site, lc, step=2)
        published.clear()
        lc.atoms_occupied.calc.results["forces"][0, 0] = 0.3
        writer.write_invalid_adsorption(site, lc, step=3)
        assert published == {"occupied.extxyz": 1}
        assert read(folder / "occupied.extxyz").get_forces()[0, 0] == pytest.approx(0.3)
        lc.energy_occupied = 0.5

        def fail(path, data):
            raise OSError("publication failed")

        with monkeypatch.context() as patch:
            patch.setattr(persistence, "_atomic_json", fail)
            with pytest.raises(OSError, match="publication failed"):
                writer.write_invalid_adsorption(site, lc, step=4)
        writer.write_invalid_adsorption(site, lc, step=5)
        payload = json.loads((folder / "diagnostic.json").read_text())
        assert payload["energies_ev"]["occupied"] == 0.5
        assert payload["discovery_step"] == 2
        assert published["diagnostic.json"] == 1


def test_diagnostic_queue_avoids_history_and_retries_failed_output():
    from ogkmc.kmc.models import KMCChannels, KMCObservers, KMCSettings, KMCSystem
    from ogkmc.kmc.outputs import KMCOutputManager
    from ogkmc.reactions._diagnostics import collect_diagnostics, note_diagnostic

    class History(list):
        locked = False

        def __iter__(self):
            if self.locked:
                raise AssertionError("historical classes scanned during a normal step")
            return super().__iter__()

    calls = []
    summary = []

    class Writer:
        fail = False

        def write_invalid_bond(self, site, lc, *, step):
            if self.fail:
                raise OSError("forced diagnostic failure")
            calls.append(("bond", lc.lateral_class, step))

        def write_bare_neb(self, site, lc, *, kind, step):
            calls.append(("bare", lc.lateral_class, step))

        def write_invalid_diffusion(self, site, lc, *, step):
            calls.append(("diffusion", lc.lateral_class, step))

        def write_invalid_adsorption(self, site, lc, *, step):
            calls.append(("adsorption", lc.lateral_class, step))

    writer = Writer()
    collector = SimpleNamespace(
        discover_invalid_bond=lambda site, lc: summary.append(lc.lateral_class),
    )
    channels = KMCChannels()
    system = KMCSystem(nx.Graph(), [], None, {})
    sites = [
        SimpleNamespace(
            lateral_classes=History(
                [SimpleNamespace(lateral_class=i, stable=False) for i in range(100)]
            )
        )
        for _ in range(3)
    ]
    ads, ds, bs = sites
    system.adsorbate_sites.append(ads)
    channels.diffusion_sites.append(ds)
    channels.bond_sites.append(bs)
    seed = SimpleNamespace(lateral_class=100, stable=False, _seed_only=True, members=[])
    bs.lateral_classes.append(seed)
    runtime = SimpleNamespace(start_step=8, reaction_index=SimpleNamespace(reactions=[]))
    outputs = KMCOutputManager(
        system,
        KMCSettings(temperature=300.0, n_steps=20),
        channels,
        KMCObservers(reaction_writer=writer, summary_collector=collector),
        runtime,
    )
    outputs.initialise()
    assert len(calls) == 301 and len(summary) == 100
    for site in sites:
        site.lateral_classes.locked = True
    calls.clear()
    summary.clear()

    def finish(step):
        outputs.finish_step(step=step, reactions=[], invalid_diffusion_sites=[])

    with collect_diagnostics(outputs.diagnostic_sink):
        for step in range(9, 19):
            note_diagnostic("bond", bs, bs.lateral_classes[0], changed=False)
            note_diagnostic("bond", bs, seed, changed=False)
            finish(step)
        assert not calls and not summary

        seed._seed_only = False
        seed.members = [0]
        note_diagnostic("bond", bs, seed, changed=False)
        finish(19)
        assert calls == [("bond", 100, 19)] and summary == [100]

        changed = bs.lateral_classes[0]
        changed.invalid_reason = "new evidence"
        note_diagnostic("bond", bs, changed)
        note_diagnostic("bond", bs, changed)
        writer.fail = True
        with pytest.raises(OSError, match="forced diagnostic failure"):
            finish(20)
        writer.fail = False
        finish(20)
        finish(21)
        assert calls[-1] == ("bond", 0, 20)
        assert summary == [100, 0]

        new_site, lc = _failed_site()
        channels.bond_sites.append(new_site)
        note_diagnostic("bond", new_site, lc)
        finish(22)
        assert calls[-1] == ("bond", 2, 22) and summary == [100, 0, 2]


def test_worker_failures_and_new_classes_reach_the_output_queue():
    from functools import partial
    from ogkmc.io.calculators import CalculatorPool
    from ogkmc.kmc.recompute import _evaluate_member_batch, _run_member_jobs
    from ogkmc.reactions._diagnostics import collect_diagnostics, note_diagnostic

    def evaluate(site, index):
        old = site.lateral_classes[0]
        old.stable = False
        note_diagnostic("adsorption", site, old)
        site.lateral_classes.append(SimpleNamespace(stable=False, lateral_class=1))

    sites = [SimpleNamespace(lateral_classes=[SimpleNamespace(lateral_class=0)]) for _ in range(2)]
    jobs = [partial(_evaluate_member_batch, "adsorption", site, [0], evaluate) for site in sites]
    pool = CalculatorPool([object(), object()])
    changes = []
    try:
        with collect_diagnostics(
            lambda kind, site, lc, changed: changes.append((id(site), lc.lateral_class))
        ):
            _run_member_jobs(jobs, pool, allow_parallel=True)
    finally:
        pool.shutdown()
    assert sorted(changes) == sorted((id(site), i) for site in sites for i in (0, 1))
    note_diagnostic("adsorption", sites[0], sites[0].lateral_classes[0])
    assert len(changes) == 4
