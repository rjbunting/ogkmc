"""Regression tests for exact NEB-intermediate pruning."""

from __future__ import annotations

import json

import networkx as nx
import numpy as np
import pytest
from ase import Atoms

from ogkmc.io.persistence import ReactionWriter
from ogkmc.kmc.index import _ReactionIndex
from ogkmc.reactions.bond import _reclassify_persisted_bond_intermediate
from ogkmc.reactions.diffusion import (
    DiffusionReaction,
    _reclassify_persisted_diffusion_intermediate,
)
from ogkmc.sites.adsorbate import AdsorbateSite
from ogkmc.sites.bond import (
    BondReactionLateral,
    BondReactionSite,
    BondReactionTemplate,
    _prune_one_per_adsorption_triple,
)
from ogkmc.sites.diffusion import (
    DiffusionLateral, DiffusionSite, _prune_one_per_adsorption_pair,
)
from ogkmc.sites.identity import member_identifier
from ogkmc.sites.stability.intermediate_pruning import (
    CompositeDirectEventDetected,
    classify_bond_intermediate,
    classify_diffusion_intermediate,
    retain_refinement_and_maybe_suppress,
)


def _surface_graph(n_surface: int) -> nx.Graph:
    graph = nx.Graph()
    graph.graph["cell"] = np.diag([24.0, 20.0, 20.0])
    for index in range(n_surface):
        graph.add_node(
            index,
            type="surface",
            index=index,
            element="Cu",
            position=np.array([4.0 * index, 0.0, 0.0]),
        )
    return graph


def _h_site(
    graph: nx.Graph,
    *,
    surface_index: int,
    node_id: int,
    iso_class: int,
) -> AdsorbateSite:
    clique = frozenset({surface_index})
    position = np.array([4.0 * surface_index, 0.0, 1.5])
    graph.add_node(
        node_id,
        type="adsorbate",
        element="H",
        reactant_index=0,
        clique=clique,
        siblings=frozenset(),
        position=position,
    )
    graph.add_edge(surface_index, node_id)
    site = AdsorbateSite(
        reactant="[H]",
        n_atoms=1,
        atom_cliques=[clique],
        positions=np.array([position]),
        iso_class=iso_class,
        members=[[clique]],
        member_node_ids=[[node_id]],
    )
    site._member_cliques = [(clique,)]
    return site


def _state(graph: nx.Graph, *surface_indices: int) -> Atoms:
    slab = [
        graph.nodes[index]["position"]
        for index in range(len([n for n, d in graph.nodes(data=True) if d.get("type") == "surface"]))
    ]
    positions = [*slab]
    symbols = ["Cu"] * len(slab)
    for surface_index in surface_indices:
        positions.append(np.array([4.0 * surface_index, 0.0, 1.5]))
        symbols.append("H")
    return Atoms(
        symbols,
        positions=np.asarray(positions),
        cell=graph.graph["cell"],
        pbc=False,
    )


def _metadata(*, left: int = 0, right: int = 2) -> dict:
    return {
        "trigger": "converged_final_check",
        "source_stage": "ordinary",
        "left_state_image_index": left,
        "right_state_image_index": right,
        "stalled_profile_energies_ev": [0.0, 0.5, 0.1, 0.7, 0.2],
    }


def _molecular_hops():
    """A molecular hop to a top/bridge pose and its atom-order copy."""
    g = _surface_graph(4)
    g.nodes[1]["position"] = np.array([3., -1., 0.])
    g.nodes[2]["position"] = np.array([3., 1., 0.])
    xyz = np.array([[1., 0., 1.32], [1.83, 0., 1.32]])

    def molecule(iso, members):
        site = AdsorbateSite(
            reactant="[H][H]", n_atoms=2, iso_class=iso, positions=xyz.copy(),
            atom_cliques=members[0], members=members,
        )
        site._member_cliques = []
        for k, contacts in enumerate(members):
            start = 20 + 10 * iso + 2 * k
            nodes = [start, start + 1]
            site.member_node_ids.append(nodes)
            site._member_cliques.append(tuple(c for c in contacts if c))
            for j, n in enumerate(nodes):
                pos = xyz[j].copy()
                if k == 2:  # Same geometry in a different periodic image.
                    pos = xyz[1 - j] + g.graph["cell"][0]
                g.add_node(n, element="H", type="adsorbate", clique=contacts[j],
                           position=pos, reactant_index=j)
                for metal in contacts[j] or ():
                    g.add_edge(n, metal)
            g.add_edge(*nodes)
        return site

    top_bridge = [frozenset({0}), frozenset({1, 2})]
    origin = molecule(0, [[frozenset({0, 1, 2}), None]])
    intermediate = molecule(1, [
        [frozenset({1}), frozenset({0, 2})],  # different orientation
        top_bridge, top_bridge[::-1],
        [frozenset({0}), frozenset({2, 3})],  # different footprint
    ])
    other = molecule(2, [[frozenset({3}), None]])
    g.graph["adsorbate_sites"] = {"[H][H]": [origin, intermediate, other]}
    observed = _state(g) + Atoms("H2", positions=xyz)
    return g, origin, intermediate, other, observed


def _hop(iso, left, right, indices):
    return DiffusionSite(
        reactant=left.reactant, iso_class=iso,
        members=[(left, 0, right, i) for i in indices],
        member_node_ids=[(left.member_node_ids[0], right.member_node_ids[i]) for i in indices],
        ego_graph=nx.path_graph(3),
    )


def test_molecular_hop_is_not_counted_as_a_direct_bond_change():
    g, origin, intermediate, _, observed = _molecular_hops()
    # The union of A, B and C covers all four surface atoms for every
    # orientation below, even when C itself covers a different triangle.
    a = _h_site(g, surface_index=1, node_id=10, iso_class=0)
    b = _h_site(g, surface_index=3, node_id=11, iso_class=1)

    def bond(iso, product, indices, *, exchange=False):
        x, y = (b, a) if exchange else (a, b)
        return BondReactionSite(
            template=BondReactionTemplate("[H]", "[H]", "[H][H]"), iso_class=iso,
            members=[(x, 0, y, 0, product, i) for i in indices],
            member_node_ids=[
                (x.member_node_ids[0], y.member_node_ids[0], product.member_node_ids[i])
                for i in indices
            ],
            ego_graph=nx.path_graph(3),
        )

    def classify():
        return classify_bond_intermediate(
            g, direct, 0, observed, observed, _metadata(left=2, right=4),
            n_slab=4, n_lateral=0, n_reacting=2, nl_mult=0.9,
        )

    direct = bond(0, origin, [0])
    first = bond(1, intermediate, [0])
    correct = bond(2, intermediate, [1, 2], exchange=True)
    farther = bond(3, intermediate, [3])
    hops = [_hop(i, origin, intermediate, indices)
            for i, indices in enumerate(([0], [1, 2], [3]))]
    g.graph["bond_reaction_sites"] = _prune_one_per_adsorption_triple(
        [direct, first, correct, farther],
    )
    assert g.graph["bond_reaction_sites"] == [direct, first, correct]
    assert classify() is None  # A registered bond alone cannot replace the path.
    g.graph["diffusion_sites"] = {"[H][H]": _prune_one_per_adsorption_pair(hops)}
    assert g.graph["diffusion_sites"]["[H][H]"] == hops[:2]
    cert = classify()
    assert cert["changed_endpoint"] == "c"
    assert cert["bond_component_member_ids"] == [list(member_identifier(correct, 0))]
    assert cert["diffusion_component_member_ids"] == [list(member_identifier(hops[1], 0))]
    # Two demonstrably different poses with the same contact graph are ambiguous.
    g.nodes[intermediate.member_node_ids[2][0]]["position"][2] += 0.1
    assert classify() is None


def test_diffusion_label_swaps_require_two_hops_via_one_concrete_member():
    g, origin, intermediate, other, observed = _molecular_hops()
    direct = _hop(0, origin, other, [0])
    first = _hop(1, origin, intermediate, [1])
    second = _hop(2, other, intermediate, [2])
    hops = [direct, first, second]
    g.graph["diffusion_sites"] = {"[H][H]": hops}

    def classify():
        return classify_diffusion_intermediate(
            g, direct, 0, observed, observed, _metadata(),
            n_slab=4, n_lateral=0, n_reacting=2, nl_mult=0.9,
        )

    assert classify() is None
    hops.append(_hop(3, other, intermediate, [1]))
    cert = classify()
    assert cert["intermediate_placement_id"] == list(member_identifier(intermediate, 1))
    assert len(cert["component_member_ids"]) == 2


def test_symmetry_related_bond_cannot_prove_its_own_replacement():
    g, _, molecule, _, observed = _molecular_hops()
    a = _h_site(g, surface_index=0, node_id=10, iso_class=0)
    b = _h_site(g, surface_index=1, node_id=11, iso_class=1)
    bond = BondReactionSite(
        template=BondReactionTemplate("[H]", "[H]", "[H][H]"), iso_class=0,
        members=[(a, 0, b, 0, molecule, i) for i in (0, 1)],
        member_node_ids=[([10], [11], molecule.member_node_ids[i]) for i in (0, 1)],
    )
    g.graph["bond_reaction_sites"] = [bond]
    g.graph["diffusion_sites"] = {"[H][H]": [_hop(0, molecule, molecule, [1])]}
    assert classify_bond_intermediate(
        g, bond, 0, observed, observed, _metadata(left=2, right=4),
        n_slab=4, n_lateral=0, n_reacting=2, nl_mult=0.9,
    ) is None


def test_hops_sharing_the_direct_diffusion_class_cannot_replace_it():
    g = _surface_graph(3)
    sites = [_h_site(g, surface_index=i, node_id=10 + i, iso_class=0) for i in range(3)]
    site = sites[0]
    site.member_node_ids = [s.member_node_ids[0] for s in sites]
    site.members = [s.members[0] for s in sites]
    site._member_cliques = [s._member_cliques[0] for s in sites]
    pairs = [(0, 2), (0, 1), (1, 2)]
    hops = DiffusionSite(
        reactant=site.reactant, iso_class=0,
        members=[(site, i, site, j) for i, j in pairs],
        member_node_ids=[([10 + i], [10 + j]) for i, j in pairs],
    )
    g.graph["adsorbate_sites"] = {"[H]": [site]}
    g.graph["diffusion_sites"] = {"[H]": [hops]}
    assert classify_diffusion_intermediate(
        g, hops, 0, _state(g, 0), _state(g, 1), _metadata(),
        n_slab=3, n_lateral=0, n_reacting=1, nl_mult=1.25,
    ) is None


def test_diffusion_intermediate_requires_unique_registered_component():
    graph = _surface_graph(3)
    site_a = _h_site(graph, surface_index=0, node_id=10, iso_class=0)
    site_i = _h_site(graph, surface_index=1, node_id=11, iso_class=1)
    site_b = _h_site(graph, surface_index=2, node_id=12, iso_class=2)
    direct = DiffusionSite(
        reactant="[H]",
        iso_class=0,
        members=[(site_a, 0, site_b, 0)],
        member_node_ids=[([10], [12])],
    )
    component = DiffusionSite(
        reactant="[H]",
        iso_class=1,
        members=[(site_a, 0, site_i, 0)],
        member_node_ids=[([10], [11])],
    )
    component_2 = DiffusionSite(
        reactant="[H]",
        iso_class=2,
        members=[(site_i, 0, site_b, 0)],
        member_node_ids=[([11], [12])],
    )
    graph.graph["adsorbate_sites"] = {"[H]": [site_a, site_i, site_b]}
    graph.graph["diffusion_sites"] = {"[H]": [direct, component]}

    assert classify_diffusion_intermediate(
        graph,
        direct,
        0,
        _state(graph, 0),
        _state(graph, 1),
        _metadata(),
        n_slab=3,
        n_lateral=0,
        n_reacting=1,
        nl_mult=1.25,
    ) is None

    graph.graph["diffusion_sites"]["[H]"].append(component_2)

    certificate = classify_diffusion_intermediate(
        graph,
        direct,
        0,
        _state(graph, 0),
        _state(graph, 1),
        _metadata(),
        n_slab=3,
        n_lateral=0,
        n_reacting=1,
        nl_mult=1.25,
    )

    assert certificate is not None
    assert certificate["classification"] == "composite"
    assert certificate["reason"] == "registered_intermediate_diffusion_placement"
    assert len(certificate["component_member_ids"]) == 2


def test_diffusion_intermediate_ambiguity_does_not_prune():
    graph = _surface_graph(3)
    site_a = _h_site(graph, surface_index=0, node_id=10, iso_class=0)
    site_i = _h_site(graph, surface_index=1, node_id=11, iso_class=1)
    duplicate_i = _h_site(graph, surface_index=1, node_id=21, iso_class=2)
    site_b = _h_site(graph, surface_index=2, node_id=12, iso_class=3)
    direct = DiffusionSite(
        reactant="[H]",
        iso_class=0,
        members=[(site_a, 0, site_b, 0)],
        member_node_ids=[([10], [12])],
    )
    component = DiffusionSite(
        reactant="[H]",
        iso_class=1,
        members=[(site_a, 0, site_i, 0)],
        member_node_ids=[([10], [11])],
    )
    component_2 = DiffusionSite(
        reactant="[H]",
        iso_class=2,
        members=[(site_i, 0, site_b, 0)],
        member_node_ids=[([11], [12])],
    )
    graph.graph["adsorbate_sites"] = {
        "[H]": [site_a, site_i, duplicate_i, site_b]
    }
    graph.graph["diffusion_sites"] = {
        "[H]": [direct, component, component_2]
    }

    assert classify_diffusion_intermediate(
        graph,
        direct,
        0,
        _state(graph, 0),
        _state(graph, 1),
        _metadata(),
        n_slab=3,
        n_lateral=0,
        n_reacting=1,
        nl_mult=1.25,
    ) is None


def test_persisted_refinement_is_rechecked_after_network_expansion():
    graph = _surface_graph(3)
    site_a = _h_site(graph, surface_index=0, node_id=10, iso_class=0)
    site_i = _h_site(graph, surface_index=1, node_id=11, iso_class=1)
    site_b = _h_site(graph, surface_index=2, node_id=12, iso_class=2)
    direct = DiffusionSite(
        reactant="[H]",
        iso_class=0,
        members=[(site_a, 0, site_b, 0)],
        member_node_ids=[([10], [12])],
    )
    graph.graph["adsorbate_sites"] = {"[H]": [site_a, site_i, site_b]}
    # The original calculation predates discovery of the component member.
    graph.graph["diffusion_sites"] = {"[H]": [direct]}
    lateral = DiffusionLateral(
        lateral_class=0,
        stable=True,
        direct_event_status="elementary",
        neb_intermediate_refinement=_metadata(),
        atoms_neb_refinement_initial=_state(graph, 0),
        atoms_neb_refinement_final=_state(graph, 1),
    )
    _reclassify_persisted_diffusion_intermediate(
        graph,
        direct,
        0,
        lateral,
        nl_mult=1.25,
    )
    assert lateral.direct_event_status == "elementary"

    component = DiffusionSite(
        reactant="[H]",
        iso_class=1,
        members=[(site_a, 0, site_i, 0)],
        member_node_ids=[([10], [11])],
    )
    component_2 = DiffusionSite(
        reactant="[H]",
        iso_class=2,
        members=[(site_i, 0, site_b, 0)],
        member_node_ids=[([11], [12])],
    )
    graph.graph["diffusion_sites"]["[H]"].extend([component, component_2])
    _reclassify_persisted_diffusion_intermediate(
        graph,
        direct,
        0,
        lateral,
        nl_mult=1.25,
    )

    assert lateral.direct_event_status == "composite"
    assert lateral.stable is None


@pytest.mark.parametrize("kind", ["diffusion", "bond"])
@pytest.mark.parametrize(
    "source", ["identifier", "endpoints", "seed", "reindexed", "unknown", "missing"],
)
def test_saved_band_belongs_to_the_original_member_even_if_inactive(kind, source):
    graph = _surface_graph(5)
    sites = [_h_site(graph, surface_index=i, node_id=10+i, iso_class=i) for i in range(5)]
    graph.graph["adsorbate_sites"] = {"[H]": sites}

    def hop(iso, *pairs):
        return DiffusionSite(
            "[H]", iso,
            members=[(sites[a], 0, sites[b], 0) for a, b in pairs],
            member_node_ids=[([10+a], [10+b]) for a, b in pairs],
        )

    def bond(iso, *pairs):
        return BondReactionSite(
            BondReactionTemplate("[H]", "[H]", "[H][H]"), iso, gas_product=True,
            members=[(sites[a], 0, sites[b], 0, None, -1) for a, b in pairs],
            member_node_ids=[([10+a], [10+b], []) for a, b in pairs],
        )

    if kind == "diffusion":
        direct = hop(0, (3, 4), (0, 2))
        graph.graph["diffusion_sites"] = {"[H]": [direct, hop(1, (0, 1)), hop(2, (1, 2))]}
        lateral = DiffusionLateral(lateral_class=0, stable=True)
        initial, final = _state(graph, 0), _state(graph, 1)
        recheck = _reclassify_persisted_diffusion_intermediate
    else:
        direct = bond(0, (3, 4), (0, 1))
        graph.graph["bond_reaction_sites"] = [direct, bond(1, (0, 2))]
        graph.graph["diffusion_sites"] = {"[H]": [hop(1, (1, 2))]}
        lateral = BondReactionLateral(lateral_class=0, stable=True)
        initial, final = _state(graph, 0, 1), _state(graph, 0, 2)
        recheck = _reclassify_persisted_bond_intermediate

    metadata = _metadata()
    lateral.direct_event_status = "elementary"
    lateral.neb_intermediate_refinement = metadata
    lateral.atoms_neb_refinement_initial = initial
    lateral.atoms_neb_refinement_final = final
    if source == "identifier":
        metadata["source_member_id"] = list(member_identifier(direct, 1))
    if source in ("reindexed", "unknown"):
        metadata["source_member_id"] = ["old-site", "old-member"]
    if source in ("endpoints", "reindexed"):
        if kind == "diffusion":
            lateral.atoms_a, lateral.atoms_b = initial, _state(graph, 2)
        else:
            lateral.atoms_ab = initial
    if source == "seed":
        lateral._warm_start_member_index = 1

    # Member 0 triggers rechecking the shared rate, but the band came from
    # member 1. Never infer the origin from the shortened band alone.
    unverified = source in ("unknown", "missing")
    recheck(graph, direct, 1 if unverified else 0, lateral, nl_mult=1.25)
    if unverified:
        assert lateral.direct_event_status == "elementary"
        assert lateral.stable is True
    else:
        assert lateral.direct_event_status == "composite"
        assert lateral.direct_event_certificate["original_member_id"] == list(
            member_identifier(direct, 1)
        )


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize(
    "history", ["retained", "original", "gap", "different_segment", "other_member", "stale"],
)
def test_recheck_tracks_interior_minimum_retained_as_a_later_endpoint(side, history):
    graph = _surface_graph(3)
    a, mid, b = [_h_site(graph, surface_index=i, node_id=10+i, iso_class=i) for i in range(3)]
    direct = _hop(0, a, b, [0])
    graph.graph["adsorbate_sites"] = {"[H]": [a, mid, b]}
    graph.graph["diffusion_sites"] = {"[H]": [direct, _hop(1, a, mid, [0]), _hop(2, mid, b, [0])]}
    # The first split discovers mid. The second split keeps that end of
    # the shortened band and changes only the opposite end.
    first = dict(_metadata(left=0, right=4), refinement_index=1, trigger="valley")
    last = dict(_metadata(left=0, right=4), refinement_index=2, trigger="confirm")
    if history != "original":
        first[f"{side}_state_image_index"] = 2
    if history == "gap":
        first["refinement_index"] = 0
    if history == "different_segment":
        first["other_segments_refined"] = True
    if history == "other_member":
        first["source_member_id"] = ["different-site", "different-member"]
    last["right_state_image_index" if side == "left" else "left_state_image_index"] = 3
    lateral = DiffusionLateral(
        lateral_class=0, stable=True, direct_event_status="elementary",
        neb_intermediate_refinement=dict(last, refinement_count=2),
        neb_intermediate_refinement_history=[first, last],
        atoms_neb_refinement_initial=_state(graph, 1 if side == "left" else 0),
        atoms_neb_refinement_final=_state(graph, 1 if side == "right" else 2),
    )
    if history == "stale":
        last["stalled_profile_energies_ev"] = [0.0, 0.1, 1.0, 0.5, 0.2]

    _reclassify_persisted_diffusion_intermediate(graph, direct, 0, lateral, nl_mult=1.25)

    if history == "retained":
        assert lateral.direct_event_status == "composite"
        assert lateral.direct_event_certificate["refinement_side"] == side
        assert lateral.direct_event_certificate["intermediate_image_index"] == 2
        assert lateral.direct_event_certificate["trigger"] == "valley"
    else:
        assert lateral.direct_event_status == "elementary"


def test_bond_intermediate_matches_alternative_ab_pair_with_same_product():
    graph = _surface_graph(4)
    a0 = _h_site(graph, surface_index=0, node_id=10, iso_class=0)
    a1 = _h_site(graph, surface_index=1, node_id=11, iso_class=1)
    a2 = _h_site(graph, surface_index=2, node_id=12, iso_class=2)
    product = AdsorbateSite(
        reactant="[H][H]",
        n_atoms=2,
        atom_cliques=[frozenset({3}), frozenset({3})],
        positions=np.array([[12.0, 0.0, 1.5], [12.0, 0.0, 2.2]]),
        iso_class=3,
        members=[[frozenset({3}), frozenset({3})]],
        member_node_ids=[[20, 21]],
    )
    for node_id, reactant_index, z in ((20, 0, 1.5), (21, 1, 2.2)):
        graph.add_node(
            node_id,
            type="adsorbate",
            element="H",
            reactant_index=reactant_index,
            clique=frozenset({3}),
            siblings=frozenset({21 if node_id == 20 else 20}),
            position=np.array([12.0, 0.0, z]),
        )
        graph.add_edge(3, node_id)
    graph.add_edge(20, 21)
    product._member_cliques = [(frozenset({3}), frozenset({3}))]

    template = BondReactionTemplate("[H]", "[H]", "[H][H]")
    direct = BondReactionSite(
        template=template,
        iso_class=0,
        members=[(a0, 0, a1, 0, product, 0)],
        member_node_ids=[([10], [11], [20, 21])],
    )
    alternative = BondReactionSite(
        template=template,
        iso_class=1,
        members=[(a0, 0, a2, 0, product, 0)],
        member_node_ids=[([10], [12], [20, 21])],
    )
    graph.graph["bond_reaction_sites"] = [direct, alternative]
    assert classify_bond_intermediate(
        graph,
        direct,
        0,
        _state(graph, 0, 1),
        _state(graph, 0, 2),
        _metadata(),
        n_slab=4,
        n_lateral=0,
        n_reacting=2,
        nl_mult=1.25,
    ) is None

    diffusion_component = DiffusionSite(
        reactant="[H]",
        iso_class=0,
        members=[(a1, 0, a2, 0)],
        member_node_ids=[([11], [12])],
    )
    graph.graph["diffusion_sites"] = {"[H]": [diffusion_component]}

    certificate = classify_bond_intermediate(
        graph,
        direct,
        0,
        _state(graph, 0, 1),
        _state(graph, 0, 2),
        _metadata(),
        n_slab=4,
        n_lateral=0,
        n_reacting=2,
        nl_mult=1.25,
    )

    assert certificate is not None
    assert certificate["classification"] == "composite"
    assert certificate["changed_endpoint"] == "ab"


def test_suppression_latches_and_rate_index_zeros_composite(tmp_path):
    graph = _surface_graph(3)
    site_a = _h_site(graph, surface_index=0, node_id=10, iso_class=0)
    site_b = _h_site(graph, surface_index=2, node_id=12, iso_class=1)
    direct = DiffusionSite(
        reactant="[H]",
        iso_class=0,
        members=[(site_a, 0, site_b, 0)],
        member_node_ids=[([10], [12])],
    )
    lateral = DiffusionLateral(
        lateral_class=0,
        stable=True,
        energy_a=0.0,
        energy_b=0.1,
        energy_ts=0.5,
    )
    certificate = {
        "classification": "composite",
        "reason": "registered_intermediate_diffusion_placement",
    }
    with pytest.raises(CompositeDirectEventDetected):
        retain_refinement_and_maybe_suppress(
            lateral,
            _state(graph, 0),
            _state(graph, 1),
            _metadata(),
            certificate,
        )
    assert lateral.stable is None
    assert lateral.direct_event_status == "composite"
    assert len(lateral.neb_intermediate_refinement_history) == 1

    reaction = DiffusionReaction(
        kind="diffusion",
        direction="a_to_b",
        site=direct,
        member_index=0,
        lateral_class=lateral,
        delta_e=0.1,
        barrier=0.5,
        rate=1.0e6,
    )
    index = _ReactionIndex([], diffusion_sites=[direct])
    index.install(reaction, direct, 0)
    assert index.total_rate() == 0.0
    assert index.reactions[index.leaf_id(direct, 0)] is None

    folder = ReactionWriter(tmp_path).write_invalid_diffusion(direct, lateral)
    payload = json.loads((folder / "reaction.json").read_text())
    assert payload["diagnostic_status"] == "composite_direct_event"
    assert payload["direct_event_certificate"] == certificate
    assert payload["automatic_retry"] is False


def test_index_removes_sibling_members_sharing_suppressed_lateral():
    graph = _surface_graph(4)
    site_a = _h_site(graph, surface_index=0, node_id=10, iso_class=0)
    site_b = _h_site(graph, surface_index=1, node_id=11, iso_class=1)
    site_c = _h_site(graph, surface_index=2, node_id=12, iso_class=2)
    site_d = _h_site(graph, surface_index=3, node_id=13, iso_class=3)
    direct = DiffusionSite(
        reactant="[H]",
        iso_class=0,
        members=[
            (site_a, 0, site_b, 0),
            (site_c, 0, site_d, 0),
        ],
        member_node_ids=[([10], [11]), ([12], [13])],
    )
    lateral = DiffusionLateral(
        lateral_class=0,
        members=[0, 1],
        stable=True,
        direct_event_status="elementary",
    )
    direct.lateral_classes = [lateral]
    sibling = DiffusionReaction(
        kind="diffusion",
        direction="a_to_b",
        site=direct,
        member_index=1,
        lateral_class=lateral,
        delta_e=0.0,
        barrier=0.2,
        rate=100.0,
    )
    index = _ReactionIndex([], diffusion_sites=[direct])
    index.install(sibling, direct, 1)
    assert index.total_rate() == pytest.approx(100.0)

    lateral.direct_event_status = "composite"
    lateral.stable = None
    index.install(None, direct, 0)

    assert index.total_rate() == 0.0
    assert index.reactions == [None, None]


def test_nonmatching_refinement_is_retained_without_suppression():
    lateral = DiffusionLateral(lateral_class=0)
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])

    retain_refinement_and_maybe_suppress(
        lateral,
        atoms,
        atoms.copy(),
        _metadata(),
        None,
    )

    assert lateral.direct_event_status is None
    assert lateral.neb_intermediate_refinement == _metadata()
    assert lateral.neb_intermediate_refinement_history == [_metadata()]


@pytest.mark.parametrize("kind", ["diffusion", "bond"])
def test_expansion_removes_obsolete_direct_rate_before_next_draw(kind):
    """Adding component hops must invalidate an already installed direct rate."""
    from copy import deepcopy
    from dataclasses import replace
    from types import SimpleNamespace
    from ogkmc.kmc import KMCChannels, KMCRunRequest, KMCSession, KMCSettings, KMCSystem
    from ogkmc.kmc.engine import default_kmc_functions
    from ogkmc.kmc.network import DynamicNetworkExpander
    from ogkmc.reactions._diagnostics import collect_diagnostics
    from ogkmc.sites.diffusion import rebuild_diffusion_reverse_indexes
    from ogkmc.sites.stability.bond import check_bond_site_lateral
    from ogkmc.sites.stability.diffusion import check_diffusion_site_lateral

    graph = _surface_graph(3)
    sites = [_h_site(graph, surface_index=i, node_id=10+i, iso_class=i) for i in range(3)]
    graph.nodes[10]["occupied"] = True
    graph.graph["adsorbate_sites"] = {"[H]": sites}
    template = BondReactionTemplate("[H]", "[H]", "[H][H]")

    def hop(a, b, iso):
        site = DiffusionSite("[H]", iso, members=[(sites[a], 0, sites[b], 0)],
                             member_node_ids=[([10+a], [10+b])])
        lc = check_diffusion_site_lateral(graph, site, 0, ignore_lateral=True)
        lc.stable = True
        lc.energy_a = lc.energy_b = 0.
        lc.energy_ts = 0.7
        return site

    def pair(b, iso):
        site = BondReactionSite(
            template, iso, gas_product=True,
            members=[(sites[0], 0, sites[b], 0, None, -1)],
            member_node_ids=[([10], [10+b], [])],
        )
        site._member_cliques = [(sites[0]._member_cliques[0], sites[b]._member_cliques[0], ())]
        lc = check_bond_site_lateral(graph, site, 0, ignore_lateral=True)
        lc.stable = True
        lc.energy_ab = lc.energy_c = 0.
        lc.energy_ts = 0.7
        return site

    if kind == "diffusion":
        direct = hop(0, 2, 0)
        diffusion_sites = [direct]
        bond_sites = []
        added = [hop(0, 1, 1), hop(1, 2, 2)]
        initial, final = _state(graph, 0), _state(graph, 1)
    else:
        graph.nodes[11]["occupied"] = True
        direct = pair(1, 0)
        bond_sites = [direct, pair(2, 1)]
        diffusion_sites = []
        added = [hop(1, 2, 1)]
        initial, final = _state(graph, 0, 1), _state(graph, 0, 2)
    graph.graph["diffusion_sites"] = {"[H]": list(diffusion_sites)}
    graph.graph["bond_reaction_sites"] = bond_sites
    rebuild_diffusion_reverse_indexes(graph)
    lc = direct.lateral_classes[0]
    lc.direct_event_status = "elementary"
    lc.neb_intermediate_refinement = _metadata()
    lc.atoms_neb_refinement_initial = initial
    lc.atoms_neb_refinement_final = final

    def expand(g, reaction, **kwargs):
        g.graph["diffusion_sites"]["[H]"].extend(added)
        rebuild_diffusion_reverse_indexes(g)
        return []

    def build(g, hops, pairs):
        session = KMCSession(
            request=KMCRunRequest(
                system=KMCSystem(g, [], None, {}),
                channels=KMCChannels(diffusion_sites=hops, bond_sites=pairs,
                                     diffusion_kwargs={"nl_mult": 1.25}, bond_kwargs={"nl_mult": 1.25}),
                settings=KMCSettings(temperature=300., n_steps=0, verbose=False,
                                     lateral_interactions=False),
            ),
            functions=replace(default_kmc_functions(), expand_bond_network=expand),
        )
        session.run()
        return session

    session = build(graph, diffusion_sites, bond_sites)
    index = session.runtime.reaction_index
    assert index.sample(.25).site is direct
    expander = DynamicNetworkExpander(
        session.system, session.settings, session.channels, session.thermochemistry,
        session.functions, session.runtime,
    )
    # Build the independent reference without sharing any mutated lateral data.
    reference_graph, hops, pairs = deepcopy((graph, diffusion_sites + added, bond_sites))
    reference_graph.graph["diffusion_sites"]["[H]"] = hops
    rebuild_diffusion_reverse_indexes(reference_graph)
    reference = build(reference_graph, hops, pairs).runtime.reaction_index
    notifications = []
    with collect_diagnostics(lambda *args: notifications.append(args)):
        expander.expand(SimpleNamespace(
            kind="bond", direction="dissoc", site=SimpleNamespace(template=template),
        ))
    assert lc.direct_event_status == "composite"
    assert any(args[2] is lc for args in notifications)
    assert direct.applicable_reactions == []
    assert not direct._member_lc
    assert index.reactions[index.leaf_id(direct, 0)] is None
    assert index.total_rate() == reference.total_rate() > 0.
    assert index.sample(.25).site is added[0]


@pytest.mark.parametrize("first", [0, 1])
def test_replacement_cannot_cycle_through_another_member_of_the_same_rate(first):
    from ogkmc.reactions._lateral import needs_neb
    from ogkmc.sites.stability.diffusion import (
        _try_diffusion_mappings,
        check_diffusion_site_lateral,
        commit_diffusion_composite,
    )

    g = _surface_graph(4)
    placements = [_h_site(g, surface_index=i, node_id=10 + i, iso_class=i)
                  for i in range(4)]

    def hops(iso, *pairs):
        return DiffusionSite(
            reactant="[H]", iso_class=iso,
            members=[(placements[i], 0, placements[j], 0) for i, j in pairs],
            member_node_ids=[([10 + i], [10 + j]) for i, j in pairs],
        )

    # Each long hop has a physically valid two-leg route via placement 2.
    # Its second leg relies on another member of the opposite long hop.
    sites = [hops(0, (0, 1), (2, 3)), hops(1, (0, 3), (2, 1)), hops(2, (0, 2))]
    g.graph["adsorbate_sites"] = {"[H]": placements}
    g.graph["diffusion_sites"] = {"[H]": sites}
    rates, proofs = [], []
    for site in sites[:2]:
        rate = check_diffusion_site_lateral(g, site, 0, n_shells=0)
        assert check_diffusion_site_lateral(g, site, 1, n_shells=0) is rate
        rates.append(rate)
        proof = classify_diffusion_intermediate(
            g, site, 0, _state(g, 0), _state(g, 2), _metadata(),
            n_slab=4, n_lateral=0, n_reacting=1, nl_mult=1.25,
        )
        assert proof is not None
        proofs.append(proof)

    second = 1 - first
    assert list(member_identifier(sites[second], 1)) in proofs[first]["component_member_ids"]
    assert commit_diffusion_composite(g, sites[first], rates[first], proofs[first])
    assert not commit_diffusion_composite(g, sites[second], rates[second], proofs[second])
    assert rates[second].direct_event_status is None
    assert rates[second].direct_event_certificate is None
    assert rates[second].members == [0, 1]
    assert not sites[2].lateral_classes  # Dependency lookup never registers new events.

    def split(trial, _seed):
        retain_refinement_and_maybe_suppress(
            trial, _state(g, 0), _state(g, 2), _metadata(), proofs[second],
        )

    pending = rates[second]
    pending.atoms_b_initial = _state(g, 1)
    with pytest.raises(CompositeDirectEventDetected, match="awaiting"):
        _try_diffusion_mappings(
            g, sites[second], pending, pending.atoms_b_initial, [(0,)], None, split,
        )
    assert pending.direct_event_status == "pending"
    assert pending.stable is None and pending.last_failure_reason is None
    assert not needs_neb(pending)
    _reclassify_persisted_diffusion_intermediate(g, sites[second], 0, pending, nl_mult=1.25)
    assert pending.direct_event_status == "pending"

    rates[first].stable = True
    rates[first].direct_event_status = "elementary"
    rates[first].direct_event_certificate = None
    _reclassify_persisted_diffusion_intermediate(g, sites[second], 0, pending, nl_mult=1.25)
    assert pending.direct_event_status == "composite"
    assert pending.direct_event_certificate["component_member_ids"] == proofs[second]["component_member_ids"]


def test_old_single_mapping_suppression_reopens_only_when_remapping_is_possible():
    from ogkmc.sites.stability.diffusion_mapping import DIFFUSION_MAPPING_POLICY

    g, origin, _, other, observed = _molecular_hops()
    direct = _hop(0, origin, other, [0])
    lc = DiffusionLateral(0, direct_event_status="composite", atoms_a=observed, atoms_b=observed)
    lc.direct_event_certificate = {"diffusion_mapping_policy": DIFFUSION_MAPPING_POLICY}
    _reclassify_persisted_diffusion_intermediate(g, direct, 0, lc, nl_mult=1.25)
    assert lc.direct_event_status == "composite"
    lc.direct_event_certificate = {"classification": "composite"}
    _reclassify_persisted_diffusion_intermediate(g, direct, 0, lc, nl_mult=1.25)
    assert lc.direct_event_status == "pending"
    assert lc.direct_event_reason == "diffusion_remapping_required"


def test_replacement_uses_matching_spectators_and_allows_independent_parallel_legs():
    from ogkmc.sites.stability.diffusion import (
        check_diffusion_site_lateral,
        commit_diffusion_composite,
        get_diffusion_bare_lateral,
    )

    g = _surface_graph(3)
    a, middle, b = [_h_site(g, surface_index=i, node_id=10 + i, iso_class=i)
                    for i in range(3)]
    direct, left, right = _hop(0, a, b, [0]), _hop(1, a, middle, [0]), _hop(2, middle, b, [0])
    g.graph["adsorbate_sites"] = {"[H]": [a, middle, b]}
    g.graph["diffusion_sites"] = {"[H]": [direct, left, right]}
    proof = classify_diffusion_intermediate(
        g, direct, 0, _state(g, 0), _state(g, 1), _metadata(),
        n_slab=3, n_lateral=0, n_reacting=1, nl_mult=1.25,
    )
    assert proof is not None
    # A failed bare leg must not invalidate a laterally distinct rate.
    g.add_node(25, type="adsorbate", element="N", occupied=True, siblings=frozenset())
    g.add_edge(25, 2)
    failed = get_diffusion_bare_lateral(g, right, 0, n_shells=0)
    failed.stable = False
    available = check_diffusion_site_lateral(g, right, 0, n_shells=0)
    assert failed is not available
    available.stable = True
    bare = get_diffusion_bare_lateral(g, direct, 0, n_shells=0)
    active = check_diffusion_site_lateral(g, direct, 0, n_shells=0)
    assert not commit_diffusion_composite(g, direct, bare, proof)
    assert commit_diffusion_composite(g, direct, active, proof)
    assert g.nodes[25]["occupied"] is True and available.members == [0]

    # A separately registered mechanism for the same leg is sufficient.
    alternate = _hop(3, middle, b, [0])
    alternate.site_id = "independent-mechanism"
    g.graph["diffusion_sites"]["[H]"].append(alternate)
    proof["component_member_ids"].append(list(member_identifier(alternate, 0)))
    assert commit_diffusion_composite(g, direct, bare, proof)
