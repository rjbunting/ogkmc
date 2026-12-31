"""Intramolecular shared-site enumeration on different lattices and adsorbates."""

from itertools import combinations

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc100, fcc111

from ogkmc.core.graph import build_graph
from ogkmc.io.config import ConfigError, RunConfig, load_config
from ogkmc.io.resume_contract import make_resume_contract, verify_resume_contract
from ogkmc.kmc.state import _set_member_occupied
from ogkmc.reactions.adsorption import is_clique_blocked
from ogkmc.sites.adsorbate import (
    _orbit_id_of,
    _shared_anchor_patterns,
    find_adsorbate_sites,
    rebuild_adsorbate_reverse_indexes,
)
from ogkmc.sites.bond import BondReactionSite, BondReactionTemplate, rebuild_bond_reverse_indexes
from ogkmc.sites.diffusion import DiffusionSite, rebuild_diffusion_reverse_indexes
from ogkmc.sites.stability.intermediate_pruning import classify_bond_intermediate
from ogkmc.species.reactant import build_reactant
from ogkmc.workflow.stages import configured_adsorbate_site_kwargs


def slab(builder=fcc100, element="Ni", lattice=3.52):
    a = builder(element, size=(3, 3, 3), a=lattice, vacuum=8)
    a.set_array("surface", (a.get_tags() == 1).astype("int8"))
    return build_graph(a)


def search(g, species, enabled, **options):
    return find_adsorbate_sites(
        g,
        species,
        prune_stable_only=False,
        allow_shared_anchor_cliques=enabled,
        anchor_k_max=options.pop("anchor_k_max", 1),
        **options,
    )


def shared(s):
    cliques = [c for c in s.atom_cliques if c]
    return len(cliques) > len(set(cliques))


def signatures(sites):
    return {(s.iso_class, tuple(m)) for s in sites for m in s.members}


@pytest.mark.parametrize("builder,metal,lattice", [(fcc100, "Pd", 3.89), (fcc111, "Cu", 3.61)])
@pytest.mark.parametrize("smiles", ["[H][H]", "O=O", "[C-]#[O+]", "C=C", "OO"])
def test_adds_intramolecular_pair_preserving_old_sites_and_geometry(
    builder, metal, lattice, smiles
):
    g = slab(builder, metal, lattice)
    species = build_reactant(smiles, relax=False)
    original = signatures(search(g, species, False))
    sites = search(g, species, True)
    assert signatures([s for s in sites if not shared(s)]) == original
    # Ethene and peroxide can also share a site through C-H and O-H.
    # Check every two-anchor class separately from any additional anchors.
    pairs = [s for s in sites if shared(s) and sum(map(bool, s.atom_cliques)) == 2]
    assert len(pairs) == (2 if smiles in {"C=C", "OO"} else 1)
    pair_types = set()
    for pair in pairs:
        assert len(pair.members) == 9
        seen = set()
        for m, nodes in zip(pair.members, pair.member_node_ids, strict=True):
            i, j = (k for k, c in enumerate(m) if c)
            assert m[i] == m[j] and species.graph.has_edge(i, j)
            pair_types.add(tuple(sorted((species.atoms[i].symbol, species.atoms[j].symbol))))
            assert m[i] not in seen
            seen.add(m[i])
            xyz = np.array([g.nodes[n]["position"] for n in nodes])
            assert np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1) == pytest.approx(
                species.atoms.get_all_distances(), abs=1.0e-7
            )
    assert len(pair_types) == len(pairs)
    assert signatures(search(g, species, False)) == original


def test_occupation_and_reverse_indexes_count_one_molecule_with_two_contacts():
    g = slab()
    h2 = build_reactant("[H][H]", relax=False)
    [pair] = [s for s in search(g, h2, True) if shared(s)]
    [atom] = search(g, build_reactant("[H]", relax=False), True)
    for i, nodes in enumerate(pair.member_node_ids):
        clq = pair.members[i][0]
        j = next(k for k, m in enumerate(atom.members) if m[0] == clq)
        assert g.has_edge(*nodes)
        assert len(nodes) == 2 and all(g.nodes[n]["clique"] == clq for n in nodes)
        for key, bucket in [("clique_to_members", clq), ("surface_node_to_members", min(clq))]:
            assert sum(s is pair and j == i for s, j in g.graph[key][bucket]) == 1
        _set_member_occupied(g, pair, i, True)
        assert g.graph["n_occupied"] == 1 and g.graph["occupied_by_clique"][clq] == set(nodes)
        assert not is_clique_blocked(g, pair, i)
        assert is_clique_blocked(g, atom, j)
        rebuild_adsorbate_reverse_indexes(g)
        assert g.graph["n_occupied"] == 1 and g.graph["occupied_by_clique"][clq] == set(nodes)
        _set_member_occupied(g, pair, i, False)
        assert not g.graph["n_occupied"] and not g.graph["occupied_by_clique"][clq]
        assert not is_clique_blocked(g, atom, j)
        _set_member_occupied(g, atom, j, True)
        assert is_clique_blocked(g, pair, i)
        _set_member_occupied(g, atom, j, False)


def test_across_bridge_axis_is_transverse_even_at_periodic_seam():
    from ogkmc.core.pbc import minimum_image_vectors

    g = slab()
    pair = build_reactant("N#N", relax=False)
    sites = search(g, pair, True, anchor_k_max=2, bond_tolerance=0.001)
    [bridge] = [s for s in sites if shared(s) and len(s.atom_cliques[0]) == 2]
    cell = np.asarray(g.graph["cell"])
    pbc = np.asarray(g.graph["pbc"])
    seam = False
    for m, nodes in zip(bridge.members, bridge.member_node_ids):
        raw = np.diff([g.nodes[n]["position"] for n in sorted(m[0])], axis=0)
        line = minimum_image_vectors(raw, cell, pbc)[0]
        seam |= not np.allclose(line, raw[0])
        bond = np.diff([g.nodes[n]["position"] for n in nodes], axis=0)[0]
        assert abs(np.dot(line, bond)) < 1.0e-7
        assert np.linalg.norm(bond) == pytest.approx(pair.atoms.get_distance(0, 1))
    assert seam


def test_shared_molecular_intermediate_requires_a_registered_route():
    g = slab()
    slab_positions = [d["position"] for _, d in g.nodes(data=True)]
    [atom] = search(g, build_reactant("[N]", relax=False), True)
    [top] = [s for s in search(g, build_reactant("N#N", relax=False), True) if shared(s)]
    template = BondReactionTemplate("[N]", "[N]", "N#N")

    def event(i):
        return BondReactionSite(
            template=template,
            iso_class=i,
            members=[(atom, 2, atom, 3, top, i)],
            member_node_ids=[
                (atom.member_node_ids[2], atom.member_node_ids[3], top.member_node_ids[i])
            ],
            _member_cliques=[
                (atom._member_cliques[2], atom._member_cliques[3], top._member_cliques[i])
            ],
        )

    direct, alternative = event(0), event(1)
    contact = top.members[1][0]
    center = np.asarray(g.nodes[next(iter(contact))]["position"]) + [0.0, 0.0, 1.72]
    pair = center + np.array([[-0.55, 0, 0], [0.55, 0, 0]])
    state = Atoms(
        f"Ni{len(slab_positions)}N2",
        positions=np.vstack([slab_positions, pair]),
        cell=g.graph["cell"],
        pbc=g.graph["pbc"],
    )
    metadata = dict(
        left_state_image_index=0,
        right_state_image_index=2,
        stalled_profile_energies_ev=[0.0, 0.5, 0.2, 0.4, 0.0],
    )

    def classify():
        return classify_bond_intermediate(
            g,
            direct,
            0,
            state,
            state,
            metadata,
            n_slab=len(slab_positions),
            n_lateral=0,
            n_reacting=2,
            nl_mult=0.9,
        )

    g.graph["bond_reaction_sites"] = [direct]
    assert classify() is None
    g.graph["bond_reaction_sites"].append(alternative)
    assert classify() is None
    hop = DiffusionSite(
        reactant=top.reactant,
        iso_class=0,
        members=[(top, 0, top, 1)],
        member_node_ids=[(top.member_node_ids[0], top.member_node_ids[1])],
    )
    g.graph["diffusion_sites"] = {top.reactant: [hop]}
    proof = classify()
    assert proof["changed_endpoint"] == "c" and len(proof["component_member_ids"]) == 2
    rebuild_bond_reverse_indexes(g)
    rebuild_diffusion_reverse_indexes(g)
    assert g.graph["bond_clique_to_members"][contact] == [(alternative, 0)]
    assert g.graph["diffusion_clique_to_members"][contact] == [(hop, 0)]


@pytest.mark.parametrize("exclude_h", [False, True])
def test_methanol_single_anchor_placements_after_symmetry_reduction(exclude_h):
    mol = build_reactant("CO", relax=False, exclude_hydrogen_anchors=exclude_h)
    sites = search(slab(fcc111, "Cu", 3.615), mol, False)
    anchors = {
        i for s in sites if sum(map(bool, s.atom_cliques)) == 1
        for i, clique in enumerate(s.atom_cliques) if clique
    }
    # The three methyl H atoms are equivalent. The hydroxyl H is distinct.
    assert len(anchors) == (1 if exclude_h else 3)
    assert {mol.anchor_orbit[i] for i in anchors} == set(mol.anchor_orbit.values())
    assert all(s.atom_cliques[0] is None for s in sites)


def test_never_joins_unbonded_atoms_or_bypasses_anchor_selection():
    for smiles in ["C", "[H]", "[O]"]:
        mol = build_reactant(smiles, relax=False)
        assert not any(shared(s) for s in search(slab(), mol, True))
    water = build_reactant("O", relax=False)
    assert any(shared(s) for s in search(slab(), water, True))
    filtered = build_reactant("O", relax=False, exclude_hydrogen_anchors=True)
    assert not any(shared(s) for s in search(slab(), filtered, True))
    co2 = build_reactant("O=C=O", relax=False)
    co2.anchor_atoms = [0, 2]
    assert not any(shared(s) for s in search(slab(), co2, True))


def test_shared_pair_marked_separately_and_other_anchors_remain_on_distinct_sites():
    co2 = build_reactant("O=C=O", relax=False)
    subsets = [p for k in (2, 3) for p in combinations(range(3), k)]
    patterns = list(_shared_anchor_patterns(co2.graph, subsets, _orbit_id_of(co2)))
    assert patterns == [((0, 1), ()), ((0, 1), (2,))]
    sites = search(slab(), co2, True, include_partial=False, bond_tolerance=2.0)
    found = [s for s in sites if shared(s)]
    assert found
    for s in found:
        a, b, c = s.atom_cliques
        assert a and b and c and a == b and c != a


def test_opt_in_is_validated_and_affects_checkpoint_compatibility(tmp_path):
    cfg = RunConfig()
    legacy = make_resume_contract(cfg)
    assert not configured_adsorbate_site_kwargs(cfg)["allow_shared_anchor_cliques"]
    assert "allow_shared_anchor_cliques" not in legacy["scientific_config"]["adsorption"]
    cfg.adsorption.allow_shared_anchor_cliques = True
    assert configured_adsorbate_site_kwargs(cfg)["allow_shared_anchor_cliques"]
    with pytest.raises(ValueError, match=r"adsorption\.allow_shared_anchor_cliques"):
        verify_resume_contract(cfg, legacy)
    active = make_resume_contract(cfg)
    with pytest.raises(ValueError, match=r"adsorption\.allow_shared_anchor_cliques"):
        verify_resume_contract(RunConfig(), active)
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        'schema_version: "1"\n'
        'calculator:\n  import_path: ase.calculators.emt.EMT\n'
        'reactants:\n  - smiles: "O=O"\n'
        'adsorption:\n  allow_shared_anchor_cliques: "yes"\n'
    )
    with pytest.raises(ConfigError, match=r"adsorption\.allow_shared_anchor_cliques"):
        load_config(bad)
