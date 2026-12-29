"""Additional surface reactions joined by the two anchors of one parent."""

from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from ogkmc.io.config import BondCfg, ConfigError, RunConfig, load_config
from ogkmc.io.resume_contract import make_resume_contract, verify_resume_contract
from ogkmc.kmc.state import _set_member_occupied
from ogkmc.reactions.bond import is_bond_applicable
from ogkmc.sites.adsorbate import AdsorbateSite, rebuild_adsorbate_reverse_indexes
from ogkmc.sites.bond import (
    BondReactionTemplate,
    _prune_one_per_adsorption_triple,
    find_bond_sites,
)
from ogkmc.sites.identity import site_identifier


def _row(*, anchors=((2, 3), (4, 5)), middle=True):
    """Three squares in a row. The molecule spans the edges of the middle square."""
    g = nx.convert_node_labels_to_integers(nx.grid_2d_graph(4, 2))
    for n in g:
        g.nodes[n].update(type="surface", element="Pd", position=np.array([n // 2, n % 2, 0.0]))

    def materialise(name, members):
        cliques = [[frozenset(cl) if cl else None for cl in m] for m in members]
        site = AdsorbateSite(
            name, len(cliques[0]), cliques[0], np.zeros((len(cliques[0]), 3)), 0, members=cliques
        )
        for m in cliques:
            ids = []
            for i, cl in enumerate(m):
                nid = len(g)
                ids.append(nid)
                g.add_node(
                    nid,
                    type="adsorbate",
                    element="O",
                    reactant=name,
                    reactant_orbit=0,
                    reactant_index=i,
                    iso_class=0,
                    occupied=False,
                    position=np.array([i, 0.0, 1.0]),
                    clique=cl,
                )
                for p in cl or ():
                    g.add_edge(nid, p, anchor_bond=True)
            if len(ids) == 2:
                g.add_edge(*ids)
            site.member_node_ids.append(ids)
        return site

    placements = [[(0, 1, 2, 3)], [(4, 5, 6, 7)]]
    if middle:
        placements.append([(2, 3, 4, 5)])
    o = materialise("[O]", placements)
    mol = materialise("O=O", [anchors])
    g.graph["adsorbate_sites"] = {"[O]": [o], "O=O": [mol]}
    rebuild_adsorbate_reverse_indexes(g)
    return g, o, mol


def _find(g, o, mol, **opts):
    return find_bond_sites(
        g,
        [o, mol] if mol else [o],
        [BondReactionTemplate("[O]", "[O]", "O=O", "DOUBLE")],
        n_shells_pair=1,
        **opts,
    )


def _pairs(sites):
    return [(a, b) for s in sites for _, a, _, b, _, _ in s.members]


def test_parent_anchors_keep_a_disjoint_path_through_both_pruning_stages():
    g, o, mol = _row()
    old = _find(g, o, mol, max_hops=0, prune_by_triple=True)
    assert set(_pairs(old)) == {(0, 2), (1, 2)}
    raw = _find(g, o, mol, max_hops=0, include_parent_bridges=True, prune_by_triple=False)
    assert sorted(_pairs(raw)) == [(0, 1), (0, 2), (1, 2)]
    staged = _prune_one_per_adsorption_triple(raw, include_parent_bridges=True)
    direct = _find(g, o, mol, max_hops=0, include_parent_bridges=True, prune_by_triple=True)
    assert len(direct) == len(staged) == 2
    assert [site_identifier(s) for s in staged] == [site_identifier(s) for s in direct]
    assert site_identifier(direct[0]) == site_identifier(old[0])
    (bridge,) = [s for s in direct if (0, 1) in _pairs([s])]
    assert g.graph["bond_reaction_sites"] is direct
    for cl in (o.members[0][0], o.members[1][0], *mol.members[0]):
        assert any(s is bridge and i == 0 for s, i in g.graph["bond_clique_to_members"][cl])
    assert is_bond_applicable(g, bridge, 0) == (False, None)
    _set_member_occupied(g, mol, 0, True)
    assert is_bond_applicable(g, bridge, 0) == (True, "dissoc")
    _set_member_occupied(g, o, 0, True)
    assert is_bond_applicable(g, bridge, 0) == (False, None)
    _set_member_occupied(g, mol, 0, False)
    _set_member_occupied(g, o, 1, True)
    assert is_bond_applicable(g, bridge, 0) == (True, "couple")


@pytest.mark.parametrize("dedup", [True, False])
def test_parent_bridge_is_not_emitted_twice_when_direct_hops_also_allow_it(dedup):
    g, o, mol = _row(anchors=((4, 5), (2, 3)))
    opts = dict(max_hops=1, deduplicate_iso=dedup, prune_by_triple=False)
    old = _find(g, o, mol, **opts)
    new = _find(g, o, mol, include_parent_bridges=True, **opts)
    assert sorted(_pairs(new)) == sorted(_pairs(old)) == [(0, 1), (0, 2), (1, 2)]
    assert (
        _pairs(_prune_one_per_adsorption_triple(new, include_parent_bridges=True)).count((0, 1))
        == 1
    )


@pytest.mark.parametrize(
    "anchors",
    [
        ((2, 4), None),  # One molecular anchor cannot represent both fragments.
        ((2,), (3,)),  # Only the left fragment is connected.
        ((2, 4), (3, 5)),  # Both anchors would be broken across the products.
    ],
)
def test_non_preserving_parent_geometry_does_not_expand_zero_hops(anchors):
    g, o, mol = _row(anchors=anchors, middle=False)
    assert not _find(g, o, mol, include_parent_bridges=True, max_hops=0)


def test_direct_gas_dissociation_still_uses_the_fragment_distance():
    g, o, mol = _row()
    opts = dict(gas_species={"O=O": object()}, max_hops=0, prune_by_triple=False)
    old = _find(g, o, None, **opts)
    new = _find(g, o, None, include_parent_bridges=True, **opts)
    assert _pairs(new) == _pairs(old) == [(0, 2), (1, 2)]
    assert all(s.gas_product for s in new)
    assert [site_identifier(s) for s in new] == [site_identifier(s) for s in old]


def test_parent_bridge_compatibility_and_yaml_validation(tmp_path):
    cfg = RunConfig()
    assert not cfg.bond.include_parent_bridges
    legacy = make_resume_contract(cfg)
    assert "include_parent_bridges" not in legacy["scientific_config"]["bond"]
    assert verify_resume_contract(cfg, legacy) is None
    cfg.bond = BondCfg(include_parent_bridges=True)
    with pytest.raises(ValueError, match=r"bond\.include_parent_bridges"):
        verify_resume_contract(cfg, legacy)
    enabled = make_resume_contract(cfg)
    with pytest.raises(ValueError, match=r"bond\.include_parent_bridges"):
        verify_resume_contract(RunConfig(), enabled)
    example = Path(__file__).resolve().parents[1] / "example" / "h2_oxidation_pd100_uma.yaml"
    assert load_config(example).bond.include_parent_bridges
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        example.read_text().replace("include_parent_bridges: true", 'include_parent_bridges: "yes"')
    )
    with pytest.raises(ConfigError, match=r"bond\.include_parent_bridges"):
        load_config(bad)


def test_each_parent_anchor_must_be_preserved_by_one_atom():
    from ogkmc.sites.bond import _is_parent_bridge

    a = (frozenset({0, 1}), frozenset({2, 3}))
    b = (frozenset({4, 5, 6, 7}),)
    c = (frozenset({0}), frozenset({2, 3}), frozenset({4, 5}))
    assert _is_parent_bridge(a, b, c)
    assert _is_parent_bridge(b, a, c[::-1])
    # The contact spanning two atoms in A cannot be recovered from their union.
    assert not _is_parent_bridge(a, b, (frozenset({0, 2}), c[-1]))
    assert not _is_parent_bridge(a, b, (*c, frozenset({9})))
    assert not _is_parent_bridge(a, (*b, frozenset({1})), c)
