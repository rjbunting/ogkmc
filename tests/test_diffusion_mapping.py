"""Regression tests for symmetry-aware atom pairing in diffusion bands."""

import networkx as nx
import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms

from ogkmc.sites.diffusion import DiffusionLateral
from ogkmc.sites.stability import diffusion
from ogkmc.sites.stability.diffusion_mapping import (
    mapped_endpoint,
    ranked_diffusion_mappings,
    seed_matches_mapping,
)
from ogkmc.sites.stability.intermediate_pruning import retain_refinement_and_maybe_suppress
from ogkmc.sites.stability.neb import make_neb_band


def _pair():
    g = nx.Graph()
    g.add_node(0, element="Cu")
    for a, b in [(1, 2), (3, 4)]:
        for node in (a, b):
            g.add_node(node, element="H", reactant_orbit=0, reactant_index=node - a)
        g.add_edge(a, b, bond_order=1)
        g.add_edge(a, 0)  # The two adsorbate atoms exchange contact roles.
    x = Atoms("CuNH2", positions=[[0, 0, 0], [3, 3, 2], [0, 0, 2], [.8, 0, 2]],
              cell=[10, 10, 10], pbc=[True, True, False], constraint=FixAtoms(indices=[0]))
    y = x.copy()
    theta = np.deg2rad(36)
    v = .4 * np.array([np.cos(theta), np.sin(theta), 0])
    y.positions[-2:] = [np.array([1., 0., 2.]) + sign * v for sign in (1, -1)]
    return g, x, y


@pytest.mark.parametrize("method", ["idpp", "linear"])
def test_short_turn_for_equivalent_atoms_without_changing_surface_or_spectator(method):
    g, x, y = _pair()
    forces = np.arange(12.).reshape(4, 3)
    y.calc = SinglePointCalculator(y, energy=-5., forces=forces)
    raw = y.positions.copy()
    mappings = ranked_diffusion_mappings(g, [1, 2], [3, 4], x, y)
    assert mappings == [(1, 0), (0, 1)]
    target = mapped_endpoint(y, mappings[0])
    assert target.get_potential_energy() == -5.
    np.testing.assert_array_equal(target.get_forces(apply_constraint=False), forces[[0, 1, 3, 2]])
    np.testing.assert_array_equal(target.positions[:2], raw[:2])
    np.testing.assert_array_equal(target.constraints[0].index, [0])
    np.testing.assert_array_equal(y.positions, raw)
    assert not seed_matches_mapping([x, y], y, mappings[0], mappings)
    assert seed_matches_mapping([x, target], y, mappings[0], mappings)
    _, images = make_neb_band(
        x, target, n_images=3, interpolation=method, spring_k=.1,
        climb=False, calculator=None, frozen_indices=[0],
    )
    vectors = np.array([image.positions[-1] - image.positions[-2] for image in images])
    angles = np.degrees(np.unwrap(np.arctan2(vectors[:, 1], vectors[:, 0])))
    assert angles[-1] == pytest.approx(36.)
    assert np.all((np.diff(angles) > 0) & (np.diff(angles) < 15))
    assert min(np.linalg.norm(vectors, axis=1)) > .7


def test_periodic_whole_molecule_and_distinct_chemical_identities():
    g, a, b = _pair()
    a.positions[-2:, 0] = [9.6, .4]
    b.positions[-2:, 0] = [.7, 9.9]
    b.positions[-2:, 1] = 0

    def orders():
        return ranked_diffusion_mappings(g, [1, 2], [3, 4], a, b)

    assert orders()[0] == (1, 0)
    for atoms in (a, b):
        masses = atoms.get_masses()
        masses[-1] = 2.014
        atoms.set_masses(masses)
    assert orders() == [(0, 1)]
    for atoms in (a, b):
        atoms.set_masses(None)
    for i in (2, 4):
        g.nodes[i]["reactant_orbit"] = 1
    assert orders() == [(0, 1)]
    for i in (2, 4):
        g.nodes[i].update(reactant_orbit=0, atom_arrays={"masses": 2.014})
    assert orders() == [(0, 1)]
    g.remove_edge(1, 2)
    assert orders() == [(0, 1)]  # Legacy graph without intramolecular edges.


def test_graph_automorphisms_preserve_bond_orders_and_ring_connectivity():
    g = nx.disjoint_union(nx.cycle_graph(4), nx.cycle_graph(4))
    nx.set_node_attributes(g, "C", "element")
    nx.set_node_attributes(g, 0, "reactant_orbit")
    for i in range(8):
        g.edges[i, i - i % 4 + (i + 1) % 4]["order"] = 1 + i % 2
    a = Atoms("C4", positions=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    b = a[[1, 0, 2, 3]]
    orders = ranked_diffusion_mappings(g, range(4), range(4, 8), a, b)
    assert len(orders) == 4
    assert (1, 0, 2, 3) not in orders  # Zero distance, but breaks the ring.
    assert (1, 2, 3, 0) not in orders  # Changes single and double bonds.
    assert (1, 0, 3, 2) in orders


def test_first_composite_does_not_suppress_a_later_direct_mapping():
    g, a, b = _pair()
    lateral = DiffusionLateral(0, atoms_b_initial=b)
    attempts = []
    result = object()

    def run_band(trial, seed):
        attempts.append(trial.atoms_b.positions.copy())
        assert lateral.direct_event_status is None
        if len(attempts) == 1:
            assert seed is None
            retain_refinement_and_maybe_suppress(
                trial, a, b, {"trigger": "valley"},
                {"reason": "intermediate", "component_member_ids": [["x", "1"], ["y", "2"]]},
            )
        assert seed is not None
        assert trial.neb_intermediate_refinement_history == []
        return result

    actual = diffusion._try_diffusion_mappings(
        g, None, lateral, b, [(1, 0), (0, 1)], [a, b], run_band,
    )
    assert len(attempts) == 2 and actual is result
    assert lateral.direct_event_status is None and lateral.direct_event_certificate is None
    assert lateral.neb_intermediate_refinement is None
    assert lateral.atoms_b is b


def test_solver_failure_is_not_an_intermediate():
    g, _, b = _pair()
    lateral = DiffusionLateral(0, atoms_b_initial=b)
    attempts = []

    def run_band(trial, seed):
        attempts.append(trial)
        raise diffusion.NEBNotConvergedError("solver failed")

    with pytest.raises(diffusion.NEBNotConvergedError, match="solver failed"):
        diffusion._try_diffusion_mappings(g, None, lateral, b, [(1, 0), (0, 1)], None, run_band)
    assert len(attempts) == 1
    assert lateral.direct_event_status is None


def test_workflow_validates_canonical_nodes_then_selects_spacing_after_pairing(monkeypatch):
    from types import SimpleNamespace

    from ogkmc.sites.stability.neb import resolve_neb_image_count

    graph, initial, final = _pair()
    graph.graph["cell"] = initial.cell.array
    graph.nodes[0].update(type="surface", position=initial.positions[0])
    for i, nodes in enumerate(([1, 2], [3, 4])):
        for j, node in enumerate(nodes):
            graph.nodes[node].update(
                type="adsorbate", position=(initial, final)[i].positions[2 + j],
            )
    placement = SimpleNamespace(_member_cliques=[(frozenset({0}),)])
    site = SimpleNamespace(
        iso_class=1, reactant="[H][H]", member_node_ids=[([1, 2], [3, 4])],
        members=[(placement, 0, placement, 0)],
    )
    lateral = DiffusionLateral(0)
    checked = []

    def relax(atoms, *, self_node_order, **kwargs):
        checked.append(self_node_order)
        assert self_node_order == ([1, 2] if len(checked) == 1 else [3, 4])
        np.testing.assert_allclose(
            atoms.positions[-2:], (initial, final)[len(checked) - 1].positions[-2:],
        )
        return atoms.copy(), 0.

    class Inspected(Exception):
        pass

    def inspect(a, b, **kwargs):
        assert checked == [[1, 2], [3, 4]]
        np.testing.assert_allclose(b.positions[-2:], final.positions[[-1, -2]])
        settings = dict(fixed_n_images=5, min_images=1, max_images=15, image_spacing=.25)
        expected = resolve_neb_image_count(a, b, **settings)
        original = resolve_neb_image_count(a, b[[0, 2, 1]], **settings)
        assert kwargs["n_images"] == expected.n_images < original.n_images
        assert kwargs["initial_path"] is None
        assert lateral.neb_initialization == "configured_interpolation_fallback"
        raise Inspected

    monkeypatch.setattr(diffusion, "_relax_endpoint", relax)
    monkeypatch.setattr(diffusion, "run_neb", inspect)
    x, y = (frame[[0, 2, 3]] for frame in (initial, final))
    diffusion_seed = [x, x.copy(), y]
    with pytest.raises(Inspected):
        diffusion.check_diffusion_stability(
            graph, site, 0, lateral, object(), n_images=5, image_spacing=.25,
            min_images=1, max_images=15, neb_seed_path=diffusion_seed, neb_seed_member_index=0,
        )
    assert site.member_node_ids == [([1, 2], [3, 4])]
    np.testing.assert_allclose(lateral.atoms_b_initial.positions[-2:], final.positions[[-1, -2]])
