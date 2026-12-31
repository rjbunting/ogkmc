"""Atom correspondence for diffusion of one intact adsorbate on a fixed surface."""

from __future__ import annotations

from collections.abc import Sequence

import networkx as nx
import numpy as np
from ase import Atoms

from ogkmc.core.atom_metadata import atom_metadata, atom_metadata_key, physical_node_match
from ogkmc.core.pbc import minimum_image_vectors
from ogkmc.io.atoms import copy_atoms_with_results

DIFFUSION_MAPPING_POLICY = "molecular_isomorphism_mic_rms_v1"


def _node_match(a: dict, b: dict) -> bool:
    return physical_node_match(a, b) and a.get("reactant_orbit") == b.get("reactant_orbit")


def _edge_match(a: dict, b: dict) -> bool:
    return all(a.get(key) == b.get(key) for key in ("order", "bond_order", "bond_type"))


def _identities(atoms: Atoms, n: int) -> list[tuple[int, str]]:
    """Also protect physical labels carried only by the relaxed ASE structures."""
    return [
        (int(atoms.numbers[i]), atom_metadata_key({
            "element": atoms.symbols[i], "atom_arrays": atom_metadata(atoms, i),
        }))
        for i in range(len(atoms) - n, len(atoms))
    ]


def _molecule(atoms: Atoms, graph: nx.Graph, order: Sequence[int]) -> np.ndarray:
    """Unwrap along bonds, so opposite ends cannot pick different cell translations."""
    idx = {nid: i for i, nid in enumerate(order)}
    xyz = atoms.positions[-len(order):].copy()
    bonds = [(idx[a], idx[b]) for a, b in nx.bfs_edges(graph, order[0])]
    vectors = minimum_image_vectors(
        [xyz[j] - xyz[i] for i, j in bonds], atoms.cell, atoms.pbc,
    )
    for (i, j), vector in zip(bonds, vectors):
        xyz[j] = xyz[i] + vector
    return xyz


def ranked_diffusion_mappings(
    graph: nx.Graph,
    nodes_a: Sequence[int],
    nodes_b: Sequence[int],
    a: Atoms,
    b: Atoms,
) -> list[tuple[int, ...]]:
    """Return B indices in A order, ranked in the surface frame without rotation.

    Only intramolecular edges belong to the isomorphism. Surface contacts can
    change in a hop. Orbit membership alone cannot authorize independent swaps
    (for example in a ring). Preserve index order for unresolved legacy graphs.
    """
    n = len(nodes_a)
    identity = tuple(range(n))
    if n != len(nodes_b):
        raise ValueError("Unequal numbers of migrating atoms in diffusion endpoints")
    if n < 2:
        return [identity]
    left, right = graph.subgraph(nodes_a), graph.subgraph(nodes_b)
    if len(left) != n or len(right) != n or not nx.is_connected(left) or not nx.is_connected(right):
        return [identity]

    x = _molecule(a, left, nodes_a)
    y = _molecule(b, right, nodes_b)
    shift = y.mean(axis=0) - x.mean(axis=0)
    y += minimum_image_vectors(shift, a.cell, a.pbc) - shift
    labels_a, labels_b = _identities(a, n), _identities(b, n)
    b_index = {node: i for i, node in enumerate(nodes_b)}
    matcher = nx.isomorphism.GraphMatcher(left, right, node_match=_node_match, edge_match=_edge_match)
    scores = []
    for mapping in matcher.isomorphisms_iter():
        perm = tuple(b_index[mapping[node]] for node in nodes_a)
        if any(labels_a[i] != labels_b[j] for i, j in enumerate(perm)):
            continue
        squared = np.sum((x - y[list(perm)]) ** 2, axis=1)
        # Ignore floating-point error when two symmetry-related mappings tie.
        scores.append((round(float(squared.mean()), 12), round(float(squared.max()), 12), perm))
    if not scores:
        raise ValueError("No chemistry-preserving atom mapping for diffusion endpoints")
    return [perm for _, _, perm in sorted(scores)]


def mapped_endpoint(atoms: Atoms, order: tuple[int, ...]) -> Atoms:
    """Relabel only the migrating suffix, including its ASE arrays and cached forces."""
    if order == tuple(range(len(order))):
        return atoms
    offset = len(atoms) - len(order)
    indices = [*range(offset), *(offset + i for i in order)]
    source = copy_atoms_with_results(atoms)
    cached = {} if source.calc is None else source.calc.results
    forces = cached.get("forces")
    return copy_atoms_with_results(
        source[indices],
        energy=cached.get("energy"),
        forces=None if forces is None else forces[indices],
    )


def seed_matches_mapping(
    seed: Sequence[Atoms], target: Atoms, order: tuple[int, ...], mappings: list[tuple[int, ...]],
) -> bool:
    """Do not transfer a bare band's curvature across an atom reassignment."""
    n = len(order)
    if len(mappings) == 1:
        return True
    if not seed or not isinstance(seed[-1], Atoms) or len(seed[-1]) < n:
        return False
    old = seed[-1].positions[-n:]
    new = target.positions[-n:]

    def distance(perm: tuple[int, ...]) -> float:
        diff = minimum_image_vectors(new[list(perm)] - old, target.cell, target.pbc)
        return float(np.sum(diff**2))

    return distance(order) <= min(map(distance, mappings)) + 1.e-12
