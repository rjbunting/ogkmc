"""A no-neighbour band can also be the active KMC event."""

from types import SimpleNamespace

import networkx as nx
import pytest
from ase import Atoms

from ogkmc.io.calculators import CalculatorConfigError
from ogkmc.reactions import bond, diffusion
from ogkmc.sites.stability.intermediate_pruning import (
    DIRECT_EVENT_COMPOSITE,
    retain_periodic_minimum_check,
    retain_refinement_and_maybe_suppress,
)
from ogkmc.thermo.free_energy import FreeEnergyOptions


@pytest.fixture(params=["bond", "diffusion"])
def bare_channel(monkeypatch, request):
    graph = nx.Graph()
    graph.add_node(0, type="surface")
    graph.add_node(1, type="bulk")
    lc = SimpleNamespace(stable=None, members=[0], lateral_class=0, gas_product=False)
    site = SimpleNamespace(
        iso_class=0,
        _member_lc={},
        applicable_reactions=[],
        reactant="[O]",
        template=SimpleNamespace(smiles_a="[O]", smiles_b="[O]", smiles_c="O=O"),
    )
    if request.param == "bond":
        mod = bond
        entry = bond.get_applicable_bond_reaction_for_member
        fast = bond.fast_bond_reaction_for_member
        fields = ("ab", "c", "ts")
        direction = "couple"
        site.member_node_ids = [([2], [3], [4, 5])]
        structure = Atoms("Pd2O2")
        checker = "check_bond_site_stability"
    else:
        mod = diffusion
        entry = diffusion.get_applicable_diffusion_for_member
        fast = diffusion.fast_diffusion_for_member
        fields = ("a", "b", "ts")
        direction = "a_to_b"
        site.member_node_ids = [([2], [3])]
        structure = Atoms("Pd2O")
        checker = "check_diffusion_stability"
    monkeypatch.setattr(mod, "is_" + request.param + "_applicable", lambda *a: (True, direction))
    monkeypatch.setattr(mod, "get_" + request.param + "_bare_lateral", lambda *a, **kw: lc)
    monkeypatch.setattr(mod, "check_" + request.param + "_site_lateral", lambda *a, **kw: lc)

    def electronic(target):
        for label, e in zip(fields, (0.0, 0.2, 0.8)):
            setattr(target, "energy_" + label, e)
            setattr(target, "atoms_" + label, structure.copy())
        target.stable = True

    def evaluate(enabled=True, calculator=object()):
        return entry(
            graph,
            site,
            0,
            calculator,
            temperature=300.0,
            lateral_interactions=True,
            free_energy_options=FreeEnergyOptions(enabled=enabled),
        )

    return SimpleNamespace(
        lc=lc,
        site=site,
        graph=graph,
        fast=fast,
        channel=request.param,
        module=mod,
        checker=checker,
        evaluate=evaluate,
        electronic=electronic,
        fields=fields,
        n_atoms=len(structure),
    )


@pytest.mark.parametrize("enabled", [True, False])
def test_active_bare_event_runs_neb_once_with_requested_thermochemistry(
    bare_channel,
    monkeypatch,
    enabled,
):
    ch = bare_channel
    calls = []

    def check(g, site, index, lc, calc, **kw):
        assert lc is ch.lc
        assert kw["capture_neb_path"] is True
        with_thermo = getattr(kw["free_energy_options"], "enabled", False)
        calls.append(with_thermo)
        ch.electronic(lc)
        if with_thermo:
            for label, val in zip(ch.fields, (0.1, 0.3, 0.5)):
                setattr(lc, "g_" + label, val)

    monkeypatch.setattr(ch.module, ch.checker, check)
    event = ch.evaluate(enabled)
    assert event.barrier == pytest.approx(0.4 if enabled else 0.8)
    assert ch.evaluate(enabled).rate == event.rate
    assert calls == [enabled]


def test_previously_captured_seed_gets_thermochemistry_without_second_neb(
    bare_channel,
    monkeypatch,
):
    ch = bare_channel
    ch.electronic(ch.lc)
    ch.lc._warm_start_neb_path = [Atoms("O") for _ in range(3)]
    ch.lc._warm_start_member_index = 0
    calls = []

    def harmonic(atoms, indices, *, energy_ev, label, temperature_k, **kw):
        assert temperature_k == 300.0
        assert indices == list(range(2, ch.n_atoms))
        calls.append(label)
        correction = -0.3 if label == "ts" else 0.1
        return dict(
            g_total_ev=energy_ev + correction,
            g_corr_ev=correction,
            zpe_ev=0.0,
            entropy_ev_per_k=0.0,
            frequencies_ev=[0.06],
            imaginary_ev=[],
        )

    monkeypatch.setattr("ogkmc.thermo.free_energy.compute_harmonic_thermo", harmonic)
    monkeypatch.setattr(ch.module, ch.checker, lambda *a, **kw: pytest.fail("unnecessary NEB"))
    assert ch.evaluate(False).barrier == pytest.approx(0.8)
    assert ch.evaluate().barrier == pytest.approx(0.4)
    assert ch.evaluate().barrier == pytest.approx(0.4)
    assert calls == ["state_" + ch.fields[0], "state_" + ch.fields[1], "ts"]


def test_seed_without_saved_structure_is_recalculated(bare_channel, monkeypatch):
    ch = bare_channel
    ch.electronic(ch.lc)
    ch.lc.atoms_ts = None
    calls = []

    def check(g, site, index, lc, calc, **kw):
        assert lc.stable is None
        assert kw["free_energy_options"].enabled
        calls.append(index)
        ch.electronic(lc)
        for label, val in zip(ch.fields, (0.1, 0.3, 0.5)):
            setattr(lc, "g_" + label, val)

    monkeypatch.setattr(ch.module, ch.checker, check)
    assert ch.evaluate().barrier == pytest.approx(0.4)
    assert calls == [0]


def test_electronic_only_seed_cannot_supply_free_energy_rate_without_calculator(bare_channel):
    ch = bare_channel
    ch.electronic(ch.lc)
    with pytest.raises(CalculatorConfigError, match="free-energy rates"):
        ch.evaluate(calculator=None)


@pytest.mark.parametrize("bare_channel", ["bond"], indirect=True)
def test_promoted_gas_seed_uses_separate_surface_and_isolated_gas(bare_channel, monkeypatch):
    ch = bare_channel
    ch.electronic(ch.lc)
    ch.site.gas_product = ch.lc.gas_product = True
    ch.site.gas_reactant = SimpleNamespace(energy=0.1, gibbs_energy=-0.1)
    ch.lc.gas_pressure_bar = 1.0
    ch.lc.atoms_c_gas_reference = Atoms("Pd2")
    ch.lc.energy_c_gas_reference = 0.1
    ch.lc.energy_c_precursor = -0.9
    evaluated = []

    def harmonic(atoms, indices, *, label, energy_ev, **kwargs):
        evaluated.append((label, len(atoms), indices))
        return dict(
            g_total_ev=energy_ev,
            g_corr_ev=0.0,
            zpe_ev=0.0,
            entropy_ev_per_k=0.0,
            frequencies_ev=[],
            imaginary_ev=[],
        )

    monkeypatch.setattr("ogkmc.thermo.free_energy.compute_harmonic_thermo", harmonic)
    monkeypatch.setattr(ch.module, ch.checker, lambda *a, **kw: pytest.fail("unnecessary NEB"))
    event = ch.evaluate()
    assert evaluated == [("state_ab", 4, [2, 3]), ("state_c", 2, []), ("ts", 4, [2, 3])]
    assert event.delta_e == pytest.approx(0.0)
    assert ch.lc.g_c == pytest.approx(0.0)
    assert ch.lc.thermochemistry_c_components["isolated_gas"]["g_total_ev"] == -0.1


@pytest.mark.parametrize("missing", ["all", "ts", "endpoint"])
def test_incomplete_free_energy_result_never_supplies_an_electronic_rate(
    bare_channel, monkeypatch, missing,
):
    ch = bare_channel

    def check(g, site, index, lc, calc, **kw):
        ch.electronic(lc)
        if missing != "all":
            skip = "ts" if missing == "ts" else ch.fields[0]
            for label in ch.fields:
                if label != skip:
                    setattr(lc, "g_" + label, 0.5)

    monkeypatch.setattr(ch.module, ch.checker, check)
    with pytest.raises(CalculatorConfigError, match="Missing states"):
        ch.evaluate()
    assert ch.site.applicable_reactions == []
    assert ch.site._member_lc == {}

    ch.site._member_lc[0] = ch.lc
    args = (ch.graph, ch.site, 0)
    with pytest.raises(CalculatorConfigError, match="Missing states"):
        ch.fast(*args, temperature=300.0, free_energy_options=FreeEnergyOptions(enabled=True))
    assert ch.fast(*args, temperature=300.0).barrier == pytest.approx(0.8)


def _separate_bare(ch, monkeypatch, *, accepted):
    bare = SimpleNamespace(stable=None, lateral_class=0, members=[0, 1])
    if accepted:
        ch.electronic(bare)
        bare._warm_start_member_index = 1
        bare._warm_start_neb_path = [Atoms("O") for _ in range(3)]
    ch.lc.lateral_class = 3
    monkeypatch.setattr(
        ch.module, "get_" + ch.channel + "_bare_lateral", lambda *a, **kw: bare,
    )
    return bare


@pytest.mark.parametrize("accepted", [False, True])
@pytest.mark.parametrize("disabled", ["latched", "invalid", "composite"])
def test_disabled_target_skips_both_seed_and_main_neb(
    bare_channel, monkeypatch, accepted, disabled,
):
    ch = bare_channel
    bare = _separate_bare(ch, monkeypatch, accepted=accepted)
    if disabled == "latched":
        ch.lc.last_failure_reason = "NEB iteration limit"
    elif disabled == "invalid":
        ch.lc.stable = False
    else:
        ch.lc.direct_event_status = DIRECT_EVENT_COMPOSITE
    ch.site._member_lc[0] = bare
    monkeypatch.setattr(ch.module, ch.checker, lambda *a, **kw: pytest.fail("unnecessary NEB"))
    assert ch.evaluate() is None
    assert ch.evaluate(False) is None
    assert ch.site._member_lc == {}
    assert ch.site.applicable_reactions == []
    assert bare.stable is (True if accepted else None)


def test_recapturing_another_members_seed_preserves_accepted_diagnostics(
    bare_channel, monkeypatch,
):
    ch = bare_channel
    bare = _separate_bare(ch, monkeypatch, accepted=True)
    pos = Atoms("O")

    def append_diagnostics(lc, member):
        retain_periodic_minimum_check(lc, pos, pos, [pos] * 3, {"member": member})
        retain_refinement_and_maybe_suppress(lc, pos, pos, {"member": member}, None)

    append_diagnostics(bare, 1)
    bare.neb_minimum_check_count = 1
    calls = []

    def check(g, site, index, lc, calc, **kw):
        calls.append(lc)
        if lc is not ch.lc:
            assert lc is not bare and kw["capture_neb_path"]
            assert lc.neb_minimum_checks == []
            assert lc.neb_minimum_check_count == 0
            append_diagnostics(lc, index)
            lc._warm_start_member_index = index
            lc._warm_start_neb_path = [pos.copy() for _ in range(3)]
        else:
            assert kw["neb_seed_member_index"] == index
            assert len(kw["neb_seed_path"]) == 3
        ch.electronic(lc)

    monkeypatch.setattr(ch.module, ch.checker, check)
    assert ch.evaluate(False).barrier == pytest.approx(0.8)
    assert len(calls) == 2 and calls[-1] is ch.lc
    assert bare._warm_start_member_index == 0
    assert bare.neb_minimum_checks == [{"member": 1}]
    assert bare.neb_intermediate_refinement_history == [{"member": 1}]
    assert bare.neb_minimum_check_count == 1
    assert len(bare.atoms_neb_minimum_candidates) == 1
    assert len(bare.atoms_neb_minimum_relaxed) == 1
    assert len(bare.atoms_neb_minimum_source_bands) == 1
