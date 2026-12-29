"""Regression tests for fourfold-site discovery and reuse of anchor graphs."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from ase.build import fcc100, fcc111

from ogkmc.core.graph import build_graph
from ogkmc.io.config import load_config
from ogkmc.sites.adsorbate import find_adsorbate_sites
from ogkmc.sites.anchors import ANCHOR_CO_FACTOR_BY_ELEMENT
from ogkmc.species.reactant import build_reactant
from ogkmc.workflow.stages import configured_adsorbate_site_kwargs


def _graph(builder):
    slab = builder("Pd", size=(4, 4, 4), a=3.89, vacuum=8)
    slab.set_array("surface", np.asarray(slab.get_tags() == 1, dtype=np.int8))
    return build_graph(slab)


def _sites(graph, reactant, factor):
    return find_adsorbate_sites(
        graph, reactant, co_factor=factor, anchor_k_max=4, prune_stable_only=False,
    )


@pytest.fixture
def pd100_site_kwargs():
    path = Path(__file__).resolve().parents[1] / "example/h2_oxidation_pd100_uma.yaml"
    kwargs = configured_adsorbate_site_kwargs(load_config(path))
    kwargs["prune_stable_only"] = False
    return kwargs


@pytest.mark.parametrize("element", ["H", "O"])
def test_pd100_example_finds_hollows_on_fresh_and_reused_graphs(element, pd100_site_kwargs):
    atom = build_reactant(f"[{element}]", add_hydrogens=False)
    graph = _graph(fcc100)
    original = _sites(graph, atom, 0.90)
    assert all(len(site.atom_cliques[0]) < 4 for site in original)
    for material in (graph, _graph(fcc100)):
        sites = find_adsorbate_sites(material, atom, **pd100_site_kwargs)
        hollows = [s for s in sites if len(s.atom_cliques[0]) == 4]
        assert len(hollows) == 1
        assert len({member[0] for member in hollows[0].members}) == 16
    restored = _sites(graph, atom, 0.90)
    assert {m[0] for s in restored for m in s.members} == {
        m[0] for s in original for m in s.members
    }


@pytest.mark.parametrize("element, below, above", [("H", 1.14, 1.15), ("O", 0.94, 0.95)])
def test_pd100_missing_cutoff_metadata_forces_rediscovery(element, below, above):
    atom = build_reactant(f"[{element}]", add_hydrogens=False)
    graph = _graph(fcc100)
    assert all(len(s.atom_cliques[0]) < 4 for s in _sites(graph, atom, below))
    # Simulate an older graph with a recorded cap but no recorded co-bond factor.
    del graph.graph[ANCHOR_CO_FACTOR_BY_ELEMENT]
    assert any(len(s.atom_cliques[0]) == 4 for s in _sites(graph, atom, above))


@pytest.mark.parametrize("element", ["H", "O"])
def test_pd111_preserves_both_hollows_at_pd100_cutoff(element, pd100_site_kwargs):
    atom = build_reactant(f"[{element}]", add_hydrogens=False)
    old = _sites(_graph(fcc111), atom, 0.90)
    new = find_adsorbate_sites(_graph(fcc111), atom, **pd100_site_kwargs)
    expected = Counter({(1, 16): 1, (2, 48): 1, (3, 16): 2})
    assert Counter((len(s.atom_cliques[0]), len(s.members)) for s in new) == expected
    assert {frozenset(m[0] for m in s.members) for s in new} == {
        frozenset(m[0] for m in s.members) for s in old
    }
