"""Check atomic adsorption on a surface with more than one exposed Pd layer."""

import numpy as np
import pytest
from ase.build import fcc110

from ogkmc.core.graph import build_graph
from ogkmc.sites.adsorbate import (
    _adsorbate_pose_is_outward,
    _geometry_connectivity_mismatch_for_cliques,
    _propagate_adsorbate_member_positions,
    find_adsorbate_sites,
)
from ogkmc.species.reactant import build_reactant


def _trough():
    slab = fcc110("Pd", size=(4, 5, 6), a=3.89, vacuum=8)
    slab.set_array("surface", np.asarray(slab.get_tags() <= 2, dtype=np.int8))
    graph = build_graph(slab)
    atom = build_reactant("[H]", add_hydrogens=False)
    sites = find_adsorbate_sites(
        graph, atom, co_factor=1.15, anchor_k_max=4, prune_stable_only=False,
    )
    for site in sites:
        clique = site.atom_cliques[0]
        upper = [i for i in clique if slab.get_tags()[i] == 1]
        if len(clique) == 4 and len(upper) == 2 and slab.get_distance(*upper, mic=True) > 3.8:
            return graph, atom, site
    pytest.fail("Missing fourfold Pd(110) trough")


def test_h_in_corrugated_hollow_propagates_with_all_four_contacts():
    graph, atom, site = _trough()
    top = max(graph.nodes[i]["position"][2] for i in site.atom_cliques[0])
    # A shallow H trough on Pd(110) lies just under the two ridge atoms.
    positions = site.positions.copy()
    positions[0, 2] = top - 0.04
    assert _geometry_connectivity_mismatch_for_cliques(
        graph, site.atom_cliques, atom, positions, nl_mult=0.9,
    ) is None
    for member in site.members[1:]:
        mapped = _propagate_adsorbate_member_positions(
            graph, site.atom_cliques, member, positions, atom, n_shells=1, nl_mult=0.9,
        )
        assert mapped[0, 2] == pytest.approx(top - 0.04, abs=1e-5)
        assert _geometry_connectivity_mismatch_for_cliques(
            graph, member, atom, mapped, nl_mult=0.9,
        ) is None


@pytest.mark.parametrize("side, sign", [("top", 1), ("bottom", -1)])
def test_corrugated_hollow_preserves_inward_and_molecular_guards(side, sign):
    graph, _, site = _trough()
    graph.graph["surface_side"] = side
    pbc = graph.graph["pbc"]
    pos = site.positions.copy()
    center = np.mean([graph.nodes[i]["position"][2] for i in site.atom_cliques[0]])
    pos[0, 2] = center - sign * 0.1
    assert not _adsorbate_pose_is_outward(graph, site.atom_cliques, pos, pbc)
    pos[0, 2] = center + sign * 0.1
    assert _adsorbate_pose_is_outward(graph, site.atom_cliques, pos, pbc)
    molecule = np.vstack([pos, pos + [0.0, 0.0, sign]])
    assert not _adsorbate_pose_is_outward(graph, [*site.atom_cliques, None], molecule, pbc)
