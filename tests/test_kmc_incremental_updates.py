"""Regression tests for local KMC updates with fixed reaction energies."""

from collections import Counter
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from ogkmc.kmc import index as index_module
from ogkmc.kmc.engine import run_kmc_steps
from ogkmc.kmc.index import _ReactionIndex
from ogkmc.kmc.sampling import _RateSegmentTree
from ogkmc.kmc.state import (
    _bond_lateral_shell_members,
    _diffusion_lateral_shell_members,
    _lateral_shell_members,
    _set_member_occupied,
)
from ogkmc.reactions import adsorption, bond, diffusion
from ogkmc.reactions._lateral import bare_class_cache
from ogkmc.sites.adsorbate import AdsorbateSite, rebuild_adsorbate_reverse_indexes
from ogkmc.sites.bond import BondReactionSite, BondReactionTemplate, rebuild_bond_reverse_indexes
from ogkmc.sites.diffusion import DiffusionSite, rebuild_diffusion_reverse_indexes
from ogkmc.sites.identity import site_identifier


def _network():
    graph = nx.path_graph(3)
    nx.set_node_attributes(graph, "surface", "type")
    nx.set_node_attributes(graph, "Pd", "element")
    # Member 2 shares one metal atom with member 0 but has a different clique.
    cliques = [frozenset(c) for c in [(0,), (1,), (0, 2)]]
    h = AdsorbateSite(
        "[H]",
        1,
        [cliques[0]],
        np.zeros((1, 3)),
        0,
        members=[[c] for c in cliques],
        member_node_ids=[[10], [11], [12]],
    )
    for i, clique in enumerate(cliques):
        graph.add_node(
            10 + i,
            type="adsorbate",
            element="H",
            reactant="[H]",
            iso_class=0,
            clique=clique,
            is_bonded=True,
            occupied=False,
        )
        for surface in clique:
            graph.add_edge(surface, 10 + i)
    graph.graph["adsorbate_sites"] = {"[H]": [h]}
    rebuild_adsorbate_reverse_indexes(graph)
    hops = DiffusionSite("[H]", 0)
    pairs = BondReactionSite(
        BondReactionTemplate("[H]", "[H]", "[H][H]"),
        0,
        gas_product=True,
        gas_reactant=SimpleNamespace(partial_pressure_bar=1.0),
    )
    for i in (0, 2):
        hops.members.append((h, i, h, 1))
        hops.member_node_ids.append(([10 + i], [11]))
        pairs.members.append((h, i, h, 1, None, -1))
        pairs.member_node_ids.append(([10 + i], [11], []))
        pairs._member_cliques.append(((cliques[i],), (cliques[1],), ()))
    graph.graph.update(
        diffusion_sites={"[H]": [hops]},
        bond_reaction_sites=[pairs],
        bond_registry={"expanded_species": {"[H]", "[H][H]"}},
    )
    rebuild_diffusion_reverse_indexes(graph)
    rebuild_bond_reverse_indexes(graph)
    return graph, h, hops, pairs


@pytest.mark.parametrize(
    "channel, lookup, prefix",
    [
        (1, _lateral_shell_members, ""),
        (2, _diffusion_lateral_shell_members, "diffusion_"),
        (3, _bond_lateral_shell_members, "bond_"),
    ],
)
def test_exact_dependencies_are_distinct_from_zero_shells(channel, lookup, prefix):
    network = _network()
    graph, site = network[0], network[channel]
    active = {site_identifier(site)}
    change = {frozenset({0})}
    assert lookup(graph, change, active, 0, False) == [(site, 0)]
    assert lookup(graph, change, set(), 0, False) == []
    assert [m for _, m in lookup(graph, change, active, 0, True)] == [0, 2 if channel == 1 else 1]
    # Duplicate hits from multiple endpoints must only refresh a member once.
    both = change | {frozenset({1})}
    assert sorted(m for _, m in lookup(graph, both, active, 0, False)) == [0, 1]
    # An empty index is authoritative. A missing one needs a safe fallback.
    graph.graph[prefix + "clique_to_members"] = {}
    assert lookup(graph, change, active, 0, False) == []
    del graph.graph[prefix + "clique_to_members"]
    assert len(lookup(graph, change, active, 0, False)) == 2
    del graph.graph[prefix + "surface_node_to_members"]
    assert lookup(graph, change, active, 0, False) is None


def _count_classifications(monkeypatch):
    calls = Counter()

    def wrap(fn):
        def classify(graph, site, member, **kwargs):
            calls[type(site), member] += 1
            lc = fn(graph, site, member, **kwargs)
            if isinstance(site, AdsorbateSite):
                lc.energy_occupied, lc.energy_unoccupied = 0.0, 0.0
            elif isinstance(site, DiffusionSite):
                lc.energy_a, lc.energy_b, lc.energy_ts = 0.0, 0.0, 0.1
            else:
                lc.energy_ab, lc.energy_c, lc.energy_ts = 0.0, 0.0, 0.1
            lc.stable = True
            return lc

        return classify

    for module, attr in (
        (adsorption, "check_adsorbate_site_lateral"),
        (diffusion, "check_diffusion_site_lateral"),
        (bond, "check_bond_site_lateral"),
    ):
        monkeypatch.setattr(module, attr, wrap(getattr(module, attr)))
    return calls


def test_bare_classes_are_per_member_and_per_session(monkeypatch):
    g, h, hops, pairs = _network()
    calls = _count_classifications(monkeypatch)
    expected = Counter((type(s), m) for s in (h, hops, pairs) for m in range(len(s.members)))
    for run in (1, 2):
        result = run_kmc_steps(
            g,
            [h],
            None,
            {"[H]": 0.0},
            diffusion_sites=[hops],
            bond_sites=[pairs],
            lateral_interactions=False,
            temperature=300.0,
            n_steps=100,
            rng=69,
            verbose=False,
        )
        assert result["steps_executed"] == 100
        assert all(result["reaction_counts"][k] > 0 for k in ("diffusion", "bond", "desorption"))
        assert calls == Counter({k: run * v for k, v in expected.items()})
    assert len(h.lateral_classes) == 2  # Top and bridge are distinct.


def test_cached_classes_recheck_blocking_pressure_direction_and_validity(monkeypatch):
    g, h, hops, pairs = _network()
    calls = _count_classifications(monkeypatch)
    options = dict(lateral_interactions=False, temperature=300.0)

    def gas():
        return bond.get_applicable_bond_reaction_for_member(g, pairs, 0, None, **options)

    def hop():
        return diffusion.get_applicable_diffusion_for_member(g, hops, 0, None, **options)

    with bare_class_cache(g):
        first = gas()
        assert first.direction == "dissoc"
        pairs.gas_reactant.partial_pressure_bar = 2.0
        assert gas().rate == pytest.approx(2 * first.rate)
        _set_member_occupied(g, h, 0, True)
        assert gas() is None
        assert hop().direction == "a_to_b"
        blockers = g.graph["occupied_by_clique"][frozenset({1})]
        blockers.add(99)
        assert hop() is None
        blockers.clear()
        _set_member_occupied(g, h, 0, False)
        _set_member_occupied(g, h, 1, True)
        reverse = hop()
        assert reverse.direction == "b_to_a"
        reverse.lateral_class.direct_event_status = "composite"
        assert hop() is None
        _set_member_occupied(g, h, 0, True)
        assert gas().direction == "couple"
    assert calls == {(BondReactionSite, 0): 1, (DiffusionSite, 0): 1}


def test_no_duplicate_transition_checks_without_saved_intermediates(monkeypatch):
    g, h, hops, pairs = _network()
    _count_classifications(monkeypatch)
    checked = []

    def validate(lc):
        checked.append(lc)
        return index_module.direct_event_is_admissible(lc)

    for channel in (bond, diffusion):
        monkeypatch.setattr(channel, "direct_event_is_admissible", validate)
    options = dict(lateral_interactions=False, temperature=300.0)
    with bare_class_cache(g):
        gas = bond.get_applicable_bond_reaction_for_member(g, pairs, 0, None, **options)
        _set_member_occupied(g, h, 0, True)
        hop = diffusion.get_applicable_diffusion_for_member(g, hops, 0, None, **options)
        assert checked == [gas.lateral_class, hop.lateral_class]
        # A cached classification cannot authorize a now-invalid peak.
        hop.lateral_class.energy_ts = -0.1
        assert diffusion.get_applicable_diffusion_for_member(g, hops, 0, None, **options) is None
        assert checked == [gas.lateral_class, hop.lateral_class, hop.lateral_class]


def test_one_tree_reduction_and_one_check_per_active_transition_class(monkeypatch):
    _, h, hops, pairs = _network()
    index = _ReactionIndex([h], [hops])
    index.extend_sites(bond_sites=[pairs])
    shared = SimpleNamespace(stable=True)
    other = SimpleNamespace(stable=True)

    def reaction(site, i, lc):
        return SimpleNamespace(site=site, member_index=i, lateral_class=lc, rate=1.0)

    hops.applicable_reactions = [reaction(hops, i, shared) for i in range(2)]
    pairs.applicable_reactions = [reaction(pairs, i, other) for i in range(2)]
    index.install_sites([hops, pairs])
    assert index.total_rate() == 4.0

    checked, reductions = [], []
    validate = index_module.direct_event_is_admissible
    propagate = _RateSegmentTree.update_many

    def count_check(lc):
        checked.append(id(lc))
        return validate(lc)

    def count_tree(tree, updates):
        reductions.append(tree)
        return propagate(tree, updates)

    monkeypatch.setattr(index_module, "direct_event_is_admissible", count_check)
    monkeypatch.setattr(_RateSegmentTree, "update_many", count_tree)
    shared.direct_event_status = "composite"
    # An unrefreshed sibling is suppressed too, and adsorption needs no check.
    changed = index.install_many(
        [
            (hops, 0, None),
            (h, 1, reaction(h, 1, None)),
            (pairs, 0, pairs.applicable_reactions[0]),
            (pairs, 1, pairs.applicable_reactions[1]),
        ]
    )
    assert reductions == [index.tree]
    assert sorted(checked) == sorted([id(shared), id(other)])
    assert hops.applicable_reactions == []
    assert index.reactions[index.leaf_id(hops, 1)] is None
    assert len(changed) == 3
    assert index.total_rate() == 3.0
    # Move one member to a new class and ensure suppressing the old one
    # cannot remove it or leave stale leaves after full-site replacement.
    new = SimpleNamespace(stable=True)
    other.direct_event_status = "composite"
    moved = reaction(pairs, 1, new)
    index.install(moved, pairs, 1)
    assert index.total_rate() == 2.0
    assert index.sample(0.9) is moved
    index.install_site(pairs, [])
    assert index.total_rate() == 1.0


@pytest.mark.parametrize("indexed", [True, False])
@pytest.mark.parametrize(
    "kind, direction, occupied, blocked",
    [
        ("diffusion", "a_to_b", [0], 1),
        ("diffusion", "b_to_a", [1], 0),
        ("bond", "couple", [0, 1], 2),
        ("bond", "dissoc", [2], 0),
        ("bond", "dissoc", [2], 1),
        ("gas", "dissoc", [], 1),
    ],
)
def test_clique_conflict_rejects_entire_event(indexed, kind, direction, occupied, blocked):
    from copy import deepcopy
    from ogkmc.kmc.execute import execute_reaction

    graph, site, hops, pairs = _network()
    if kind == "bond":
        pairs.gas_product = False
        pairs.members[0] = (site, 0, site, 1, site, 2)
    for index in occupied:
        _set_member_occupied(graph, site, index, True)
    reaction = SimpleNamespace(
        site=hops if kind == "diffusion" else pairs,
        kind="diffusion" if kind == "diffusion" else "bond",
        direction=direction,
        member_index=0,
    )
    clique = site._member_cliques[blocked][0]
    graph.add_node(99, occupied=True, type="adsorbate", clique=clique)
    graph.graph["occupied_by_clique"].setdefault(clique, set()).add(99)
    if not indexed:
        del graph.graph["occupied_by_clique"]
    before = deepcopy(graph.graph.get("occupied_by_clique"))
    with pytest.raises(ValueError, match="clique-blocked"):
        execute_reaction(graph, reaction)
    assert [i for i in range(3) if graph.nodes[10 + i]["occupied"]] == occupied
    assert graph.graph.get("occupied_by_clique") == before
    assert site._n_occupied == len(occupied)


def test_departing_atoms_do_not_block_their_own_product():
    from ogkmc.kmc.execute import execute_reaction

    graph, site, _, pairs = _network()
    pairs.gas_product = False
    pairs.members[0] = (site, 0, site, 1, site, 2)
    site._member_cliques[2] = site._member_cliques[0]
    graph.nodes[12]["clique"] = graph.nodes[10]["clique"]
    for index in (0, 1):
        _set_member_occupied(graph, site, index, True)
    reaction = SimpleNamespace(site=pairs, kind="bond", direction="couple", member_index=0)
    execute_reaction(graph, reaction)
    assert graph.nodes[12]["occupied"]
    reaction.direction = "dissoc"
    execute_reaction(graph, reaction)
    assert graph.nodes[10]["occupied"] and graph.nodes[11]["occupied"]


@pytest.mark.parametrize("tiny_first", [True, False])
@pytest.mark.parametrize(
    "evaluate, args, legacy_key",
    [
        (adsorption._energetics_cached, (0.0, False), (300.0, 0.0, 0.0, 0.0, 1.0, False, False)),
        (diffusion._diffusion_energetics_cached, ("a_to_b",), (300.0, 0.0, "a_to_b", False)),
        (bond._bond_energetics_cached, ("couple",), (300.0, 0.0, 0.0, "couple", False)),
    ],
)
def test_exact_rate_keys_ignore_legacy_cache_and_distinguish_zero(
    tiny_first, evaluate, args, legacy_key
):
    lc = SimpleNamespace(
        energy_occupied=0.0,
        energy_unoccupied=0.0,
        energy_ts=0.1,
        energy_a=0.0,
        energy_b=0.0,
        energy_ab=0.0,
        energy_c=0.0,
        _rate_cache={legacy_key: (0.0, 0.0, 123.0)},
    )

    def rate(coefficient):
        return evaluate(lc, *args, temperature=300.0, transmission_coefficient=coefficient)[2]

    for kappa in [1e-10, 0.0] if tiny_first else [0.0, 1e-10]:
        assert (rate(kappa) > 0.0) == (kappa > 0.0)
    assert rate(0.0) == 0.0
    assert rate(1e-10) == pytest.approx(rate(1.0) * 1e-10)
    with pytest.raises(ValueError):
        rate(-1e-10)


def test_zero_coefficient_cannot_fire_after_cached_positive_run(monkeypatch):
    graph, site, hops, pairs = _network()
    _count_classifications(monkeypatch)

    def simulate(kappa):
        return run_kmc_steps(
            graph,
            [site],
            None,
            {"[H]": 0.0},
            diffusion_sites=[hops],
            bond_sites=[pairs],
            temperature=300.0,
            n_steps=10,
            transmission_coefficient=kappa,
            rng=69,
            verbose=False,
            lateral_interactions=False,
        )

    assert simulate(1e-10)["steps_executed"] == 10
    assert simulate(0.0)["steps_executed"] == 0


def test_invalid_bonds_first_encountered_during_kmc_publish_once(monkeypatch):
    from ogkmc.sites.stability.bond import BondEndpointStabilityError

    graph, site, _, pairs = _network()
    # Neither gas reaction can fire initially. Later events repeatedly
    # make both pairs eligible for classification.
    _set_member_occupied(graph, site, 1, True)
    for member in range(len(site.members)):
        lc = adsorption.check_adsorbate_site_lateral(
            graph,
            site,
            member,
            n_shells=0,
            ignore_lateral=True,
        )
        lc.stable = True
        lc.energy_occupied = lc.energy_unoccupied = 0.0

    attempts, reports = [], []

    def reject(graph, reaction_site, member, lateral, *args, **kwargs):
        attempts.append(lateral.lateral_class)
        raise BondEndpointStabilityError("unstable reactants")

    def report(reaction_site, lateral, *, step):
        assert reaction_site is pairs
        assert "unstable reactants" in lateral.invalid_reason
        reports.append((step, lateral.lateral_class))

    monkeypatch.setattr(bond, "check_bond_site_stability", reject)
    writer = SimpleNamespace(
        ensure_reaction=lambda *args, **kwargs: None,
        record=lambda **kwargs: None,
        write_invalid_bond=report,
    )
    result = run_kmc_steps(
        graph,
        [site],
        object(),
        {"[H]": 0.0},
        bond_sites=[pairs],
        temperature=300.0,
        n_steps=100,
        rng=69,
        verbose=False,
        lateral_shells=0,
        lateral_interactions=False,
        reaction_writer=writer,
    )
    assert result["steps_executed"] == 100
    assert len(pairs.lateral_classes) == 2
    assert all(step > 0 for step, _ in reports)
    expected = Counter(lc.lateral_class for lc in pairs.lateral_classes)
    assert Counter(attempts) == Counter(number for _, number in reports) == expected


def test_clock_and_mapping_survive_a_real_checkpoint(tmp_path, monkeypatch):
    from math import fsum, log, ulp
    from ogkmc.io.checkpoint import CheckpointWriter, load_checkpoint
    from ogkmc.workflow.runtime import resolve_kmc_resume

    _count_classifications(monkeypatch)
    start = 1e6
    feed = {"[H]": 0.0, "[O]": 0.0}
    options = dict(temperature=300.0, verbose=False, lateral_interactions=False, rng=69)
    graph, site, _, _ = _network()
    whole = run_kmc_steps(
        graph,
        [site],
        None,
        feed,
        initial_time_s=start,
        n_steps=300,
        **options,
    )
    assert whole["time"] > start
    rate = site.applicable_reactions[0].rate * 3
    rng = np.random.default_rng(69)
    waits = [-log(draw) / rate for draw in rng.random((300, 2))[:, 1]]
    assert max(waits) < ulp(start) / 2
    assert whole["time"] == fsum([start, *waits])

    graph, site, _, _ = _network()
    path = tmp_path / "kmc.pkl"
    run_kmc_steps(
        graph,
        [site],
        None,
        feed,
        initial_time_s=start,
        n_steps=37,
        checkpoint_writer=CheckpointWriter(path, every_n_steps=37),
        **options,
    )
    state = load_checkpoint(path)
    assert state.reactants == feed
    resume = resolve_kmc_resume(SimpleNamespace(resume_state=state, event_commit=None))
    assert resume.time_residual_s != 0.0
    resumed = run_kmc_steps(
        state.graph,
        state.adsorbate_sites,
        None,
        state.reactants,
        n_steps=263,
        initial_step=resume.step,
        initial_time_s=resume.time_s,
        initial_time_residual_s=resume.time_residual_s,
        initial_rng_state=resume.rng_state,
        initial_history=resume.history,
        initial_reaction_counts=resume.reaction_counts,
        **options,
    )
    assert whole["history"] == resumed["history"]
    assert whole["time"] == resumed["time"]
    assert whole["time_residual_s"] == resumed["time_residual_s"]


def test_checkpoint_keeps_sampling_order_after_network_expansion(tmp_path, monkeypatch):
    from dataclasses import replace

    from ogkmc.io.checkpoint import CheckpointWriter, load_checkpoint
    from ogkmc.kmc import (
        KMCChannels,
        KMCObservers,
        KMCRunRequest,
        KMCSettings,
        KMCSystem,
        run_kmc,
    )
    from ogkmc.kmc.engine import default_kmc_functions
    from ogkmc.workflow.runtime import resolve_kmc_resume

    _count_classifications(monkeypatch)
    path = tmp_path / "expanded.pkl"

    def expand(g, reaction, **kwargs):
        g.graph["bond_registry"]["expanded_species"].add("[H]")
        return []

    functions = replace(default_kmc_functions(), expand_bond_network=expand)
    settings = KMCSettings(temperature=300.0, n_steps=20, verbose=False, lateral_interactions=False)

    def start(steps, writer=None):
        graph, site, hops, pairs = _network()
        # The first gas dissociation activates adsorption after diffusion and bond.
        graph.graph["bond_registry"].update(
            adsorbate_sites={"[H]": [site]},
            expanded_species={"[H][H]"},
        )
        return run_kmc(
            KMCRunRequest(
                system=KMCSystem(graph, [], None, {"[H]": 0.0}),
                channels=KMCChannels(diffusion_sites=[hops], bond_sites=[pairs]),
                settings=replace(settings, n_steps=steps),
                observers=KMCObservers(checkpoint_writer=writer),
                rng=69,
            ),
            functions=functions,
        )

    whole = start(20)
    start(1, CheckpointWriter(path))
    saved = load_checkpoint(path)
    assert saved.reaction_site_order == tuple(
        map(
            site_identifier,
            [
                *saved.diffusion_sites,
                *saved.bond_sites,
                *saved.adsorbate_sites,
            ],
        )
    )
    resume = resolve_kmc_resume(SimpleNamespace(resume_state=saved, event_commit=None))
    continued = run_kmc(
        KMCRunRequest(
            system=KMCSystem(saved.graph, saved.adsorbate_sites, None, saved.reactants),
            channels=KMCChannels(
                diffusion_sites=saved.diffusion_sites, bond_sites=saved.bond_sites
            ),
            settings=replace(settings, n_steps=19),
            resume=resume,
        ),
        functions=functions,
    )
    assert len(continued.history) == 20
    assert continued.history == whole.history
    assert continued.time_residual_s == whole.time_residual_s
    assert continued.final_occupancy == whole.final_occupancy
    with pytest.raises(ValueError, match="site order"):
        _ReactionIndex(saved.adsorbate_sites, initial_order=saved.reaction_site_order)


def test_clock_handles_long_wait_between_bursts_without_saving_nan():
    from math import fsum
    from sys import float_info
    from ogkmc.kmc.models import KMCRuntime

    runtime = KMCRuntime(
        rng=np.random.default_rng(69),
        reaction_index=_ReactionIndex([]),
        gas_energies={},
        gas_free_energies={},
        partial_pressures={},
        history=[],
        reaction_counts={},
        current_time_s=0.0,
        start_step=0,
    )
    waits = [1.0, 1e16, 0.5, 0.5, 0.5, 1.0]
    for i, delay in enumerate(waits):
        runtime.advance_time(delay)
        assert runtime.current_time_s == fsum(waits[: i + 1])
    runtime.advance_time(float_info.max)
    previous = (runtime.current_time_s, runtime.time_residual_s)
    with pytest.raises(OverflowError):
        runtime.advance_time(float_info.max)
    assert (runtime.current_time_s, runtime.time_residual_s) == previous


@pytest.mark.parametrize("in_feed", [False, True])
def test_dictionary_feed_recovers_registered_species_separately(tmp_path, monkeypatch, in_feed):
    from ogkmc.io.checkpoint import CheckpointWriter, load_checkpoint
    from ogkmc.kmc import KMCRunRequest, KMCSettings, KMCSystem, KMCSession
    from ogkmc.kmc.engine import default_kmc_functions

    _count_classifications(monkeypatch)
    graph, site, _, _ = _network()
    graph.graph["bond_registry"]["species"] = {
        "[H]": SimpleNamespace(
            smiles="[H]", energy=0.0, partial_pressure_bar=0.3, gibbs_energy=0.2
        ),
    }
    feed = {"[O]": 0.0, "[N]": 0.0}
    if in_feed:
        feed["[H]"] = -0.01
    path = tmp_path / "registry.pkl"
    run_kmc_steps(
        graph,
        [site],
        None,
        feed,
        temperature=300.0,
        n_steps=1,
        verbose=False,
        lateral_interactions=False,
        checkpoint_writer=CheckpointWriter(path),
    )
    state = load_checkpoint(path)
    assert state.reactants == feed
    session = KMCSession(
        request=KMCRunRequest(
            system=KMCSystem(state.graph, state.adsorbate_sites, None, state.reactants),
            settings=KMCSettings(
                temperature=300.0, n_steps=0, verbose=False, lateral_interactions=False
            ),
        ),
        functions=default_kmc_functions(),
    )
    session.run()
    assert session.runtime.gas_energies == {"[H]": 0.0, **feed}
    assert session.runtime.partial_pressures == ({} if in_feed else {"[H]": 0.3})
    assert session.runtime.gas_free_energies == ({} if in_feed else {"[H]": 0.2})
