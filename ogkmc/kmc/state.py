"""Graph occupancy and affected-member lookup helpers for KMC."""

from __future__ import annotations

from collections.abc import Iterable

import networkx as nx

from ogkmc.core.graph_state import (
    BOND_CLIQUE_TO_MEMBERS,
    BOND_SURFACE_NODE_TO_MEMBERS,
    CLIQUE_TO_MEMBERS,
    DIFFUSION_CLIQUE_TO_MEMBERS,
    DIFFUSION_SURFACE_NODE_TO_MEMBERS,
    OCCUPIED_BY_CLIQUE,
    SURFACE_NODE_TO_MEMBERS,
    get_clique_to_members,
    get_n_occupied,
    get_occupied_by_clique,
    set_n_occupied,
)
from ogkmc.sites.adsorbate import AdsorbateSite
from ogkmc.sites.bond import BondReactionSite
from ogkmc.sites.diffusion import DiffusionSite
from ogkmc.sites.identity import (
    SiteId,
    SiteMemberId,
    member_identifier,
    site_identifier,
)
from ogkmc.sites.stability.adsorption import _surface_bfs_shells


def _set_member_occupied(
    G: nx.Graph,
    site: AdsorbateSite,
    member_index: int,
    value: bool,
) -> None:
    """Toggle one adsorbate member and update graph-level occupancy indexes."""
    occupied_by_clique = (
        get_occupied_by_clique(G)
        if OCCUPIED_BY_CLIQUE in G.graph
        else None
    )
    if not hasattr(site, "_n_occupied"):
        site._n_occupied = 0

    new_state = bool(value)
    was_occupied = any(
        nid in G and G.nodes[nid].get("occupied", False)
        for nid in site.member_node_ids[member_index]
    )

    for nid in site.member_node_ids[member_index]:
        if nid not in G:
            continue
        G.nodes[nid]["occupied"] = new_state
        if occupied_by_clique is not None:
            clique = G.nodes[nid].get("clique")
            if clique is not None:
                bucket = occupied_by_clique.setdefault(clique, set())
                if new_state:
                    bucket.add(nid)
                else:
                    bucket.discard(nid)

    if was_occupied != new_state:
        delta = 1 if new_state else -1
        site._n_occupied = max(0, int(site._n_occupied) + delta)
        set_n_occupied(G, get_n_occupied(G) + delta)


def _affected_surface_cliques(
    G: nx.Graph,
    site: AdsorbateSite,
    member_index: int,
) -> set:
    """Return surface cliques bonded by a member."""
    member_cliques = getattr(site, "_member_cliques", None)
    if member_cliques is not None:
        return set(member_cliques[member_index])

    out: set = set()
    for nid in site.member_node_ids[member_index]:
        if nid not in G:
            continue
        clique = G.nodes[nid].get("clique")
        if clique is not None:
            out.add(clique)
    return out


def _affected_members_for_cliques(
    G: nx.Graph,
    affected_cliques: set,
) -> list[tuple[AdsorbateSite, int]]:
    """Return unique adsorbate ``(site, member)`` pairs touching cliques."""
    return _indexed_members(get_clique_to_members(G), affected_cliques, None)


def _indexed_members(
    index: dict,
    keys: Iterable,
    active_site_ids: set[SiteId] | None,
) -> list:
    """A multidentate placement or transition can occur in several buckets."""
    seen: set[SiteMemberId] = set()
    out = []
    for key in keys:
        for site, m_idx in index.get(key, ()):
            if (
                active_site_ids is not None
                and site_identifier(site) not in active_site_ids
            ):
                continue
            member_id = member_identifier(site, m_idx)
            if member_id in seen:
                continue
            seen.add(member_id)
            out.append((site, m_idx))
    return out


def _affected_members(
    G: nx.Graph,
    affected_cliques: set,
    active_site_ids: set[SiteId] | None,
    max_n_shells: int,
    lateral_interactions: bool,
    clique_index: str,
    surface_index: str,
) -> list | None:
    """Use exact blocking dependencies only when spectators are excluded.

    With interactions enabled, even a zero-shell environment sees other
    cliques sharing just one surface atom. Older graphs without a clique
    index can safely use that broader lookup. None asks for a full scan.
    """
    if not lateral_interactions and clique_index in G.graph:
        return _indexed_members(G.graph[clique_index], affected_cliques, active_site_ids)
    if surface_index not in G.graph:
        return None
    index = G.graph[surface_index]
    if not index or not affected_cliques:
        return []
    seed = frozenset(surface for clique in affected_cliques for surface in clique)
    expanded = _surface_bfs_shells(G, seed, max_n_shells if lateral_interactions else 0)
    return _indexed_members(index, expanded, active_site_ids)


def _lateral_shell_members(
    G: nx.Graph,
    affected_cliques: set,
    active_site_ids: set[SiteId] | None,
    max_n_shells: int,
    lateral_interactions: bool = True,
) -> list[tuple[AdsorbateSite, int]] | None:
    """Return adsorbate members whose occupancy or environment may have changed."""
    return _affected_members(
        G, affected_cliques, active_site_ids, max_n_shells, lateral_interactions,
        CLIQUE_TO_MEMBERS, SURFACE_NODE_TO_MEMBERS,
    )


def _diffusion_lateral_shell_members(
    G: nx.Graph,
    affected_cliques: set,
    active_diffusion_ids: set[SiteId] | None,
    max_n_shells: int,
    lateral_interactions: bool = True,
) -> list[tuple[DiffusionSite, int]] | None:
    """Diffusion analogue of :func:`_lateral_shell_members`."""
    return _affected_members(
        G, affected_cliques, active_diffusion_ids, max_n_shells, lateral_interactions,
        DIFFUSION_CLIQUE_TO_MEMBERS, DIFFUSION_SURFACE_NODE_TO_MEMBERS,
    )


def _bond_lateral_shell_members(
    G: nx.Graph,
    affected_cliques: set,
    active_bond_ids: set[SiteId] | None,
    max_n_shells: int,
    lateral_interactions: bool = True,
) -> list[tuple[BondReactionSite, int]] | None:
    """Bond-reaction analogue of :func:`_lateral_shell_members`."""
    return _affected_members(
        G, affected_cliques, active_bond_ids, max_n_shells, lateral_interactions,
        BOND_CLIQUE_TO_MEMBERS, BOND_SURFACE_NODE_TO_MEMBERS,
    )


__all__ = [
    "_set_member_occupied",
    "_affected_surface_cliques",
    "_affected_members_for_cliques",
    "_lateral_shell_members",
    "_diffusion_lateral_shell_members",
    "_bond_lateral_shell_members",
]
