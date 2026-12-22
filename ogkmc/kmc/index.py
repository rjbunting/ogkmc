"""Reaction leaf indexing for incremental KMC rate updates."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, TypeAlias

from ogkmc.kmc.sampling import _RateSegmentTree
from ogkmc.reactions.adsorption import AdsorptionReaction
from ogkmc.reactions.bond import BondReaction
from ogkmc.reactions.diffusion import DiffusionReaction
from ogkmc.sites.adsorbate import AdsorbateSite
from ogkmc.sites.bond import BondReactionSite
from ogkmc.sites.diffusion import DiffusionSite
from ogkmc.sites.identity import (
    SiteId,
    SiteMemberId,
    member_identifier,
    site_identifier,
)
from ogkmc.sites.stability.intermediate_pruning import (
    direct_event_is_admissible,
)

IndexedReaction: TypeAlias = AdsorptionReaction | DiffusionReaction | BondReaction
MemberResult: TypeAlias = tuple[Any, int, IndexedReaction | None]


class _ReactionIndex:
    """Flat ``(site, member)`` to leaf-id map plus a segment-tree of rates."""

    __slots__ = (
        "base",
        "n_total",
        "tree",
        "reactions",
        "site_order",
        "diffusion_site_order",
        "bond_site_order",
        "_adsorbate_ids",
        "_diffusion_ids",
        "_bond_ids",
        "_site_leaves",
        "_member_leaves",
        "_active_classes",
    )

    def __init__(
        self,
        sites: list[AdsorbateSite],
        diffusion_sites: list[DiffusionSite] | None = None,
        bond_sites: list[BondReactionSite] | None = None,
        *,
        initial_order: tuple[SiteId, ...] | None = None,
    ):
        self.site_order: list[AdsorbateSite] = []
        self.diffusion_site_order: list[DiffusionSite] = []
        self.bond_site_order: list[BondReactionSite] = []
        self.base: dict[SiteId, int] = {}
        self._adsorbate_ids: set[SiteId] = set()
        self._diffusion_ids: set[SiteId] = set()
        self._bond_ids: set[SiteId] = set()
        self._site_leaves: dict[SiteId, list[int]] = {}
        self._member_leaves: dict[SiteMemberId, int] = {}
        # Only live transitions need sibling invalidation. A class is a
        # shared mutable object, so group its leaves by object identity
        # inside this index. These groups are rebuilt on every restart.
        self._active_classes: dict[SiteId, dict[int, tuple[Any, set[int]]]] = {}
        self.n_total = 0
        self.tree = _RateSegmentTree(0)
        self.reactions: list[IndexedReaction | None] = []
        self.extend_sites(
            adsorbate_sites=sites,
            diffusion_sites=diffusion_sites,
            bond_sites=bond_sites,
            site_order=initial_order,
        )

    def extend_sites(
        self,
        *,
        adsorbate_sites: list[AdsorbateSite] | None = None,
        diffusion_sites: list[DiffusionSite] | None = None,
        bond_sites: list[BondReactionSite] | None = None,
        site_order: tuple[SiteId, ...] | None = None,
    ) -> int:
        """Append new site/member leaves without reinstalling existing rates.

        Returns the number of leaves added.  Duplicate stable IDs are rejected
        so a dynamically reconstructed object cannot silently shadow an active
        scientific site.
        """
        groups = (
            (
                list(adsorbate_sites or []),
                self.site_order,
                self._adsorbate_ids,
                "adsorbate",
            ),
            (
                list(diffusion_sites or []),
                self.diffusion_site_order,
                self._diffusion_ids,
                "diffusion",
            ),
            (
                list(bond_sites or []),
                self.bond_site_order,
                self._bond_ids,
                "bond",
            ),
        )
        pending: list[
            tuple[Any, list[Any], set[SiteId], SiteId, list[SiteMemberId]]
        ] = []
        pending_site_ids: set[SiteId] = set()
        pending_member_ids: set[SiteMemberId] = set()
        for sites, order, identifiers, label in groups:
            for site in sites:
                identifier = site_identifier(site)
                if identifier in self.base or identifier in pending_site_ids:
                    raise ValueError(
                        f"duplicate {label} site identifier {identifier!r}"
                    )
                pending_site_ids.add(identifier)
                member_ids = [
                    member_identifier(site, member_index)
                    for member_index in range(len(site.member_node_ids))
                ]
                duplicate_members: set[SiteMemberId] = set()
                for member_id in member_ids:
                    if (
                        member_id in self._member_leaves
                        or member_id in pending_member_ids
                    ):
                        duplicate_members.add(member_id)
                    pending_member_ids.add(member_id)
                if duplicate_members:
                    raise ValueError(
                        f"duplicate concrete member identifier(s) for "
                        f"{label} site {identifier!r}"
                    )
                pending.append(
                    (site, order, identifiers, identifier, member_ids)
                )

        if site_order is not None:
            # A draw selects an interval in leaf order. Expansion can append
            # adsorption sites after bond sites, so grouping by channel on
            # resume would assign the same draw to a different reaction.
            if len(site_order) != len(pending) or set(site_order) != pending_site_ids:
                raise ValueError("checkpoint reaction site order does not match the network")
            by_id = {entry[3]: entry for entry in pending}
            pending = [by_id[identifier] for identifier in site_order]

        old_total = self.n_total
        offset = old_total
        for site, order, identifiers, identifier, member_ids in pending:
            self.base[identifier] = offset
            identifiers.add(identifier)
            order.append(site)
            leaves = list(range(offset, offset + len(member_ids)))
            self._site_leaves[identifier] = leaves
            if identifiers is not self._adsorbate_ids:
                self._active_classes[identifier] = {}
            self._member_leaves.update(zip(member_ids, leaves))
            offset += len(member_ids)

        self.n_total = offset
        self.tree.grow(offset)
        self.reactions.extend([None] * (offset - old_total))
        return offset - old_total

    def contains(self, site) -> bool:
        """Return whether the stable scientific site is already indexed."""
        return site_identifier(site) in self.base

    def leaf_id(self, site, m_idx: int) -> int:
        return self._member_leaves[member_identifier(site, m_idx)]

    def active_refinements(self) -> Iterable[IndexedReaction]:
        """Yield one live representative per class with a saved refinement."""
        for groups in self._active_classes.values():
            for lateral, leaves in groups.values():
                if getattr(lateral, "neb_intermediate_refinement", None) is None:
                    continue
                reaction = self.reactions[min(leaves)]
                if reaction is not None:
                    yield reaction

    def install(
        self,
        rxn: IndexedReaction | None,
        site,
        m_idx: int,
    ) -> None:
        """Replace one member and invalidate any suppressed siblings."""
        self.install_many(((site, m_idx, rxn),))

    def install_many(
        self,
        results: Iterable[MemberResult],
        *,
        replace_sites: Iterable[Any] = (),
    ) -> list[IndexedReaction]:
        """Commit a member batch, optionally replacing complete sites."""
        updates: dict[int, float] = {}
        touched: dict[SiteId, Any] = {}
        for site in replace_sites:
            identifier = site_identifier(site)
            if identifier in self._active_classes:
                self._active_classes[identifier].clear()
            for leaf in self._site_leaves[identifier]:
                self.reactions[leaf] = None
                updates[leaf] = 0.0

        for site, member_index, reaction in results:
            member = member_identifier(site, member_index)
            identifier = member[0]
            leaf = self._member_leaves[member]
            old = self.reactions[leaf]
            groups = self._active_classes.get(identifier)
            if groups is not None:
                touched[identifier] = site
                if old is not None:
                    old_key = id(getattr(old, "lateral_class", None))
                    siblings = groups[old_key][1]
                    siblings.remove(leaf)
                    if not siblings:
                        del groups[old_key]
                if reaction is not None:
                    lateral = getattr(reaction, "lateral_class", None)
                    key = id(lateral)
                    if key not in groups:
                        groups[key] = (lateral, set())
                    groups[key][1].add(leaf)
            if old is None and reaction is None:
                continue
            self.reactions[leaf] = reaction
            updates[leaf] = reaction.rate if reaction is not None else 0.0

        # Evaluations can suppress a previously live class shared with
        # siblings outside the neighborhood. Check each active class once.
        for identifier, site in touched.items():
            groups = self._active_classes[identifier]
            suppressed = {
                key for key, (lateral, _) in groups.items()
                if not direct_event_is_admissible(lateral)
            }
            for key in suppressed:
                _, leaves = groups.pop(key)
                for leaf in leaves:
                    existing = self.reactions[leaf]
                    cached = getattr(site, "_member_lc", None)
                    if existing is not None and cached is not None:
                        cached.pop(existing.member_index, None)
                    self.reactions[leaf] = None
                    updates[leaf] = 0.0
            if suppressed and getattr(site, "applicable_reactions", None):
                site.applicable_reactions = [
                    r for r in site.applicable_reactions
                    if id(r.lateral_class) not in suppressed
                ]

        if updates:
            if len(updates) == self.n_total:
                self.tree.build(updates[i] for i in range(self.n_total))
            else:
                self.tree.update_many(updates.items())
        return [r for leaf in updates if (r := self.reactions[leaf]) is not None]

    def install_site(self, site, reactions: list) -> None:
        """Refresh every leaf for *site* from a freshly computed reaction list."""
        self.install_many(
            ((r.site, r.member_index, r) for r in reactions if r is not None),
            replace_sites=(site,),
        )

    def install_sites(self, sites: list[Any] | tuple[Any, ...]) -> None:
        """Refresh several complete sites with one batched tree reduction."""
        results = (
            (r.site, r.member_index, r)
            for site in sites
            for r in (getattr(site, "applicable_reactions", None) or [])
            if r is not None
        )
        self.install_many(results, replace_sites=sites)

    def total_rate(self) -> float:
        return self.tree.total

    def sample(self, u: float) -> IndexedReaction | None:
        i = self.tree.sample(u)
        if i < 0:
            return None
        return self.reactions[i]


__all__ = ["_ReactionIndex", "IndexedReaction"]
