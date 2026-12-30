"""Whole anchor subsets, rather than individual atom orbits, define symmetry."""

from itertools import combinations

import networkx as nx
import numpy as np

from ogkmc.sites.adsorbate import (
    _inequivalent_anchor_subsets, _orbit_id_of, find_adsorbate_sites,
)
from ogkmc.sites.placement import same_placement
from ogkmc.species.reactant import build_reactant


def test_relabeling_requires_one_bond_preserving_map_for_the_whole_pose():
    ring = nx.cycle_graph(4)
    nx.set_node_attributes(ring, "C", "element")
    cell = np.array([[5., 0., 0.], [2.5, 4., 0.], [0., 0., 15.]])
    positions = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    cliques = [frozenset({0}), frozenset({1}), None, None]

    def same(order, shift=0.):
        trial = positions[order].copy()
        trial[0] += cell[1]
        trial[order.index(3), 2] += shift
        return same_placement(
            ring, range(4), range(4), cliques, [cliques[i] for i in order],
            positions, trial, cell, np.array([True, True, False]),
        )

    assert same([1, 0, 3, 2])
    assert not same([1, 0, 2, 3])  # Same individual orbits, broken ring adjacency.
    assert not same([1, 0, 3, 2], shift=.1)  # Different unanchored pose.
    ring.edges[0, 3]["bond_order"] = 2
    assert not same([1, 0, 3, 2])


def test_default_search_includes_off_center_oxygen_pair_on_neighboring_pd_tops():
    reactant = build_reactant("O=O", add_hydrogens=False, relax=False)
    reactant.atoms.set_distance(0, 1, 1.241)

    def has_pair(**options):
        graph = nx.Graph(cell=np.eye(3) * 20, pbc=[True, True, False])
        distance = 3.89 / np.sqrt(2)
        for index, x in enumerate([0., distance]):
            graph.add_node(index, type="surface", element="Pd", index=index,
                           position=np.array([x, 0., 0.]), covalent_radius=1.39)
        graph.add_edge(0, 1, distance=distance, offset=(0, 0, 0))
        sites = find_adsorbate_sites(
            graph, reactant, anchor_k_max=1, prune_stable_only=False,
            n_shells_anchor=1, n_shells_pair=1, repulsion_weight=0.0, **options,
        )
        return any(all(site.atom_cliques) for site in sites)

    assert has_pair()
    assert not has_pair(bond_tolerance=0.4)


def test_benzene_adjacent_meta_and_opposite_pairs_remain_distinct():
    reactant = build_reactant("c1ccccc1", relax=False)
    pairs = _inequivalent_anchor_subsets(
        reactant.graph, list(combinations(range(6), 2)), _orbit_id_of(reactant),
    )
    assert pairs == [(0, 1), (0, 2), (0, 3)]
    assert len(_inequivalent_anchor_subsets(
        reactant.graph, [(i,) for i in range(6)], _orbit_id_of(reactant),
    )) == 1


def test_real_enumeration_retains_opposite_carbon_binding_candidate():
    reactant = build_reactant("c1ccccc1", relax=False)
    graph = nx.Graph(cell=np.eye(3) * 20, pbc=[True, True, False])
    for index, x in enumerate([0, 2.8]):
        graph.add_node(index, type="surface", element="Pd",
                       position=np.array([x, 0., 0.]), index=index, covalent_radius=1.39)
    graph.add_edge(0, 1, distance=2.8, offset=(0, 0, 0))
    sites = find_adsorbate_sites(
        graph, reactant, anchor_k_max=1, prune_stable_only=False,
        bond_tolerance=.15, n_shells_anchor=1, n_shells_pair=1, repulsion_weight=0.0,
    )
    subsets = {
        tuple(i for i, clique in enumerate(site.atom_cliques) if clique is not None)
        for site in sites
    }
    assert (0, 3) in subsets
    assert (0,) in subsets


def test_metadata_breaks_apparent_element_only_subset_symmetry():
    graph = nx.cycle_graph(6)
    nx.set_node_attributes(graph, "C", "element")
    graph.nodes[0]["atom_arrays"] = {"masses": 13.0}
    # Even a coarse orbit bucket cannot authorize an incorrect subset merge.
    orbits = {node: ("C", 0) for node in graph}
    singletons = _inequivalent_anchor_subsets(graph, [(n,) for n in graph], orbits)
    assert singletons == [(0,), (1,), (2,), (3,)]
