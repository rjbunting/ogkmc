"""Compare poses on fixed surface atoms, independently of molecular atom order."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, TypeVar

import networkx as nx
import numpy as np

from ogkmc.core.atom_metadata import physical_node_match
from ogkmc.core.pbc import minimum_image_vectors

if TYPE_CHECKING:
    from ogkmc.sites.adsorbate import AdsorbateSite
    from ogkmc.sites.bond import BondReactionSite
    from ogkmc.sites.diffusion import DiffusionSite


# Allow roundoff from rigid alignment and periodic wrapping, not a relaxation
# tolerance. A different pose on exactly the same anchors is still a new seed.
_COINCIDENCE_TOLERANCE = 1e-6  # Å


def same_placement(
    graph: nx.Graph,
    left: Sequence[int],
    right: Sequence[int],
    left_cliques: Sequence,
    right_cliques: Sequence,
    left_positions: np.ndarray,
    right_positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
) -> bool:
    """Require one bijection preserving positions, contacts, atom labels and bonds.

    Node IDs may refer to the same gas molecule in two trial poses, or to
    separate copies of it in a materialized surface graph. Surface atom IDs
    are fixed: an isometry taking one surface site to another is not allowed.
    """
    if (
        len(left) == 0 or len(left) != len(right)
        or left_positions.shape != (len(left), 3)
        or right_positions.shape != (len(right), 3)
    ):
        return False
    delta = left_positions[:, None, :] - right_positions[None, :, :]
    delta = minimum_image_vectors(delta, cell, pbc)
    match = np.einsum("ijk,ijk->ij", delta, delta) <= _COINCIDENCE_TOLERANCE**2
    # Ambiguous/coincident atomic centers cannot establish a unique mapping.
    if not (np.all(match.sum(axis=0) == 1) and np.all(match.sum(axis=1) == 1)):
        return False
    mapping = {}
    for i, j in enumerate(match.argmax(axis=1)):
        u, v = left[i], right[j]
        if left_cliques[i] != right_cliques[j]:
            return False
        source, target = graph.nodes[u], graph.nodes[v]
        if not physical_node_match(source, target):
            return False
        if source.get("reactant_orbit") != target.get("reactant_orbit"):
            return False
        mapping[u] = v
    # Matching independent atom orbits is insufficient for e.g. a ring.
    for i, u in enumerate(left):
        for w in left[:i]:
            a = graph.get_edge_data(u, w)
            b = graph.get_edge_data(mapping[u], mapping[w])
            if (a is None) != (b is None):
                return False
            if a is not None and any(
                a.get(k) != b.get(k) for k in ("order", "bond_order", "bond_type")
            ):
                return False
    return True


def member_clique_union(site: AdsorbateSite, m_idx: int) -> frozenset[int]:
    """Return all substrate atoms contacted by this adsorbate member."""
    members = getattr(site, "_member_cliques", None)
    if members is None or m_idx < 0 or m_idx >= len(members):
        return frozenset()
    return frozenset().union(*members[m_idx])


def _endpoint_footprints(member: tuple, symmetric: bool) -> tuple | None:
    """Hold each endpoint fixed separately, allowing exchangeable fragments."""
    endpoints = []
    for site, index in zip(member[::2], member[1::2]):
        if site is None:  # A gas product has no surface footprint.
            continue
        contacts = member_clique_union(site, index)
        if not contacts:
            return None
        endpoints.append((site.reactant, site.iso_class, tuple(sorted(contacts))))
    if symmetric:
        endpoints[:2] = sorted(endpoints[:2])
    return tuple(endpoints)


_Process = TypeVar("_Process", "BondReactionSite", "DiffusionSite")


def compact_orientations(
    candidates: Sequence[_Process], best: _Process, *, symmetric: bool,
) -> list[_Process]:
    """Retain distinct molecular orientations on the chosen compact sites.

    The smallest ego graph selects the spatial arrangement. Its other
    orientations can have different atom-to-surface bonds and connect
    different intermediate states. Compare all symmetry-related members,
    since representatives need not be on the same part of the slab.
    """
    if len(candidates) == 1 or not any(
        getattr(site, "n_atoms", 0) > 1 for site in best.members[0][::2]
    ):
        return [best]
    selected = {_endpoint_footprints(m, symmetric) for m in best.members}
    selected.discard(None)
    return [
        candidate for candidate in candidates
        if candidate is best or any(
            _endpoint_footprints(m, symmetric) in selected for m in candidate.members
        )
    ]
