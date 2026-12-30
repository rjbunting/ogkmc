"""Focused tests for shared structure-builder helpers."""

from collections import Counter
from pathlib import Path

from ase import Atoms
from ase.build import fcc100, fcc111, make_supercell
from ase.calculators.emt import EMT
import numpy as np
import pytest

from ogkmc.core.graph import build_graph
from ogkmc.io.calculators import CalculatorConfigError
from ogkmc.io.config import load_config
from ogkmc.sites.adsorbate import (
    _geometry_connectivity_mismatch,
    _geometry_connectivity_mismatch_for_cliques,
    find_adsorbate_sites,
    optimise_adsorbate_site_positions,
)
from ogkmc.species.reactant import build_reactant
from ogkmc.structure import find_surface_atoms
from ogkmc.structure.builders import _apply_composition
from ogkmc.structure.slab import build_surface
from ogkmc.workflow.stages import configured_adsorbate_site_kwargs


def _build_example_surface(filename: str):
    cfg = load_config(
        Path(__file__).parents[1]
        / "example"
        / filename
    )
    structure = cfg.structure
    atoms = build_surface(
        composition=structure.composition,
        crystal_structure=structure.crystal_structure,
        miller_index=structure.miller_index,
        lattice_constant=structure.lattice_constant,
        min_slab_size=structure.min_slab_size,
        min_vacuum_size=structure.min_vacuum_size,
        goal_x=structure.goal_x,
        goal_y=structure.goal_y,
        n_freeze_layers=structure.n_freeze_layers,
        calculator=EMT(),
        fmax=1.0e9,
        max_steps=1,
        verbose=False,
        **structure.extra_kwargs,
    )
    return cfg, atoms


def _build_pd_example_surface(facet: str):
    return _build_example_surface(f"h2_oxidation_pd{facet}_uma.yaml")


def test_apply_composition_uses_exact_constrained_largest_remainder_counts():
    atoms = Atoms("Pt10")
    composition = {"Pt": 0.40, "Pd": 0.25, "Au": 0.25, "Ag": 0.10}

    alloy = _apply_composition(atoms, composition, seed=17, verbose=False)

    assert Counter(alloy.get_chemical_symbols()) == {
        "Pt": 4,
        "Pd": 3,
        "Au": 2,
        "Ag": 1,
    }


def test_surface_builder_requires_an_explicit_calculator(monkeypatch):
    import ogkmc.structure.slab as slab_module

    monkeypatch.setattr(slab_module, "_PMG_AVAILABLE", True)

    with pytest.raises(CalculatorConfigError, match="explicit calculator"):
        slab_module.build_surface(calculator=None)


@pytest.mark.parametrize(
    ("filename", "repeat"),
    [
        ("h2_oxidation_pd111_uma.yaml", 5),
        ("h2_oxidation_pd100_uma.yaml", 5),
        ("h2_oxidation_pd111_dft.yaml", 4),
        ("co_adsorption_diffusion_cu111_uma.yaml", 4),
        ("all_options.yaml", 4),
    ],
)
def test_surface_examples_build_expected_four_layer_slabs(filename, repeat):
    cfg, atoms = _build_example_surface(filename)

    fractional_layers = np.unique(
        np.round(atoms.get_scaled_positions(wrap=False)[:, 2], decimals=8)
    )
    atoms_per_layer = repeat**2
    assert len(atoms) == atoms_per_layer * 4
    assert len(fractional_layers) == 4
    assert len(atoms.info["frozen_indices"]) == atoms_per_layer * 2
    if cfg.structure.miller_index == (1, 1, 1):
        np.testing.assert_allclose(atoms.cell.angles(), [90.0, 90.0, 60.0])
        normal = np.cross(atoms.cell[0], atoms.cell[1])
        normal /= np.linalg.norm(normal)
        np.testing.assert_allclose(normal, [0.0, 0.0, 1.0], atol=1.0e-12)
    elif cfg.structure.miller_index == (1, 0, 0):
        np.testing.assert_allclose(atoms.cell.angles(), [90.0, 90.0, 90.0])


@pytest.mark.parametrize("facet", ["100", "111"])
@pytest.mark.parametrize("shear", [-2, -1, 1])
def test_surface_tiling_uses_shortest_in_plane_basis(monkeypatch, facet, shear):
    import ogkmc.structure.slab as slab_module

    builder = fcc100 if facet == "100" else fcc111
    reference = builder("Pd", size=(1, 1, 4), a=3.89, vacuum=12.0, periodic=True)
    sheared = make_supercell(reference, [[1, 0, 0], [shear, 1, 0], [0, 0, 1]])
    # Primitive-cell generation may return any equivalent integer-sheared
    # basis. Reproduce that independently of the installed pymatgen version.
    pmg_slab = slab_module.AseAtomsAdaptor.get_structure(sheared)

    class ShearedSlabGenerator:
        def __init__(self, *args, **kwargs):
            pass

        def get_slabs(self):
            return [pmg_slab]

    monkeypatch.setattr(slab_module, "SlabGenerator", ShearedSlabGenerator)
    _, atoms = _build_pd_example_surface(facet)
    repeat = 5
    atoms_per_layer = repeat**2

    heights, layer_counts = np.unique(
        np.round(atoms.positions[:, 2], decimals=8), return_counts=True
    )
    assert len(atoms) == atoms_per_layer * 4
    assert len(heights) == 4
    np.testing.assert_array_equal(layer_counts, [atoms_per_layer] * 4)
    assert len(atoms.info["frozen_indices"]) == atoms_per_layer * 2
    np.testing.assert_allclose(
        atoms.cell.lengths()[:2],
        repeat * reference.cell.lengths()[:2],
    )
    np.testing.assert_allclose(atoms.cell[2], reference.cell[2])
    np.testing.assert_allclose(np.diff(heights), np.diff(np.unique(reference.positions[:, 2])))
    np.testing.assert_allclose(atoms.get_volume(), atoms_per_layer * reference.get_volume())
    # Square surfaces stay square; hexagonal surfaces retain their skew.
    expected_cosine = 0.0 if facet == "100" else 0.5
    np.testing.assert_allclose(
        abs(np.cos(np.deg2rad(atoms.cell.angles()[2]))), expected_cosine, atol=1.0e-12
    )


@pytest.mark.parametrize("tolerance", [0.4, 1.6])
def test_skew_pd111_o_sites_are_local_and_connectivity_consistent(tolerance):
    cfg, atoms = _build_pd_example_surface("111")
    constants = cfg.constants
    structure = cfg.structure
    find_surface_atoms(
        atoms,
        nl_mult=constants.neighbor_list_multiplier,
        surf_radius_factor=structure.surface_radius_factor,
        coverage_threshold=constants.raycast_coverage_threshold,
        n_disc_sample=constants.raycast_disc_samples,
        which=structure.surface_side,
        tag_atoms=True,
    )
    graph = build_graph(
        atoms,
        nl_mult=constants.neighbor_list_multiplier,
    )
    reactant = build_reactant("[O]", add_hydrogens=False, relax=False)
    site_kwargs = configured_adsorbate_site_kwargs(cfg)
    site_kwargs["bond_tolerance"] = tolerance
    site_kwargs["prune_stable_only"] = False
    sites = find_adsorbate_sites(
        graph,
        reactant,
        calculator=None,
        verbose=False,
        **site_kwargs,
    )

    assert sorted(len(site.atom_cliques[0]) for site in sites) == [1, 2, 3, 3]
    assert len(graph.graph["raw_cliques"]["O"][3]) == 2 * 5**2
    assert all(
        _geometry_connectivity_mismatch(
            graph,
            site,
            reactant,
            site.positions,
            nl_mult=constants.neighbor_list_multiplier,
        )
        is None
        for site in sites
    )

    # The wider search adds two hollow--bridge pairs before geometry checks.
    o2_reactant = build_reactant("O=O", add_hydrogens=False, relax=False)
    o2_sites = find_adsorbate_sites(
        graph,
        o2_reactant,
        calculator=None,
        verbose=False,
        **site_kwargs,
    )
    full_coordination_sizes = Counter(
        tuple(sorted(len(clique) for clique in site.atom_cliques))
        for site in o2_sites
        if all(clique is not None for clique in site.atom_cliques)
    )
    assert full_coordination_sizes[(2, 3)] == (2 if tolerance == 0.4 else 4)
    assert {
        graph.nodes[node_id]["reactant_orbit"]
        for site in o2_sites
        for member_node_ids in site.member_node_ids
        for node_id in member_node_ids
    } == {0}

    optimise_adsorbate_site_positions(
        graph,
        "O=O",
        o2_reactant,
        repulsion_weight=site_kwargs["repulsion_weight"],
        repulsion_cutoff=site_kwargs["repulsion_cutoff"],
        contact_factor=site_kwargs["contact_factor"],
        standoff_factor=site_kwargs["standoff_factor"],
        n_restarts=site_kwargs["n_restarts"],
        n_shells_pair=site_kwargs["n_shells_pair"],
        nl_mult=site_kwargs["nl_mult"],
        kabsch_max_mappings=site_kwargs["kabsch_max_mappings"],
        verbose=False,
    )
    valid_members_by_coordination = Counter()
    shared_members_by_coordination = Counter()
    seen_placements = set()
    for site in o2_sites:
        coordination = tuple(
            sorted(
                len(clique)
                for clique in site.atom_cliques
                if clique is not None
            )
        )
        for member_index, member_cliques in enumerate(site.members):
            # On this symmetric diatomic, exchanging the two labels at
            # fixed anchors must not create a second KMC member.
            placement = frozenset(member_cliques)
            assert placement not in seen_placements
            seen_placements.add(placement)
            node_ids = site.member_node_ids[member_index]
            positions = np.asarray(
                [graph.nodes[node_id]["position"] for node_id in node_ids],
                dtype=float,
            )
            assert all(graph.nodes[node_id]["optimised"] for node_id in node_ids)
            assert _geometry_connectivity_mismatch_for_cliques(
                graph,
                member_cliques,
                o2_reactant,
                positions,
                nl_mult=constants.neighbor_list_multiplier,
            ) is None
            if member_cliques[0] and member_cliques[0] == member_cliques[1]:
                shared_members_by_coordination[coordination] += 1
            else:
                valid_members_by_coordination[coordination] += 1

    # Each atop, bridge and hollow can also host a bonded pair on one clique.
    assert shared_members_by_coordination == {(1, 1): 25, (2, 2): 75, (3, 3): 50}
    expected = {
        (1,): 25, (2,): 75, (3,): 50,
        (1, 2): 150, (2, 2): 150, (2, 3): 150,
    }
    if tolerance == 1.6:
        expected.update({(1, 2): 300, (1, 3): 150, (3, 3): 75})
    assert valid_members_by_coordination == expected


def test_nanoparticle_helpers_require_an_explicit_calculator(monkeypatch):
    import ogkmc.structure.nanoparticle as nanoparticle_module

    monkeypatch.setattr(nanoparticle_module, "_WULFF_AVAILABLE", True)

    with pytest.raises(CalculatorConfigError, match="explicit calculator"):
        nanoparticle_module.build_nanoparticle(calculator=None)
    with pytest.raises(CalculatorConfigError, match="explicit calculator"):
        nanoparticle_module.calculate_surface_energies(calculator=None)


def test_optimisation_requires_an_explicit_or_attached_calculator():
    from ogkmc.structure.optimization import optimise_bulk, optimise_structure

    with pytest.raises(CalculatorConfigError, match="explicit calculator"):
        optimise_bulk("Cu", calculator=None)
    with pytest.raises(CalculatorConfigError, match="explicit calculator"):
        optimise_structure(Atoms("Cu"), calculator=None)

    atoms = Atoms("Cu")
    atoms.calc = EMT()
    relaxed = optimise_structure(atoms, calculator=None, verbose=False)

    assert isinstance(relaxed.calc, EMT)


def test_pd111_in_plane_repeats_are_removed_before_rounding_slab_size(monkeypatch):
    import ogkmc.structure.slab as slab_module

    # Depending on pymatgen, SlabGenerator may supply a nonprimitive slab.
    repeated = fcc111("Pd", size=(2, 2, 4), a=3.89, vacuum=12.0, periodic=True)
    pmg = slab_module.AseAtomsAdaptor.get_structure(repeated)

    class RepeatedSlabGenerator:
        def __init__(self, *args, **kwargs):
            pass

        def get_slabs(self):
            return [pmg]

    monkeypatch.setattr(slab_module, "SlabGenerator", RepeatedSlabGenerator)
    _, atoms = _build_pd_example_surface("111")
    assert len(atoms) == 100
    assert len(atoms.info["frozen_indices"]) == 50
    np.testing.assert_allclose(atoms.cell.lengths()[:2], 5 * 3.89 / np.sqrt(2))
    np.testing.assert_allclose(atoms.cell[2], repeated.cell[2])
