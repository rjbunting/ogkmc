"""Conservative classification of NEB intermediates as composite KMC events.

An optimized local minimum along a direct NEB is only actionable when it can
be identified with a materialized adsorption placement and the corresponding
shorter reaction is already present in the enumerated network.  This module
performs that exact, topology-aware match.  It deliberately returns ``None``
for missing or ambiguous matches: uncertainty must never delete a KMC event.
"""

from __future__ import annotations

from hashlib import sha256
import itertools
import json
from typing import Any, Iterable

import networkx as nx
import numpy as np
from ase import Atoms
from ase.neighborlist import NeighborList, natural_cutoffs

from ogkmc.io.atoms import copy_atoms_with_results
from ogkmc.sites.anchors import _effective_pbc
from ogkmc.sites.identity import SiteMemberId, member_identifier, site_identifier
from ogkmc.sites.placement import same_placement
from ogkmc.sites.stability.transition_energy import stored_peak_is_valid


DIRECT_EVENT_ELEMENTARY = "elementary"
DIRECT_EVENT_COMPOSITE = "composite"
DIRECT_EVENT_PENDING = "pending"
INTERMEDIATE_PRUNING_POLICY = "materialized_component_exact_v3"


class CompositeDirectEventDetected(RuntimeError):
    """Raised internally to stop an NEB once a composite event is proven."""

    def __init__(self, reason: str, certificate: dict[str, Any]):
        super().__init__(reason)
        self.certificate = certificate


def direct_event_is_admissible(lateral_class: Any) -> bool:
    """Return whether a lateral result may be installed in the KMC index."""
    return (
        getattr(lateral_class, "direct_event_status", None)
        not in (DIRECT_EVENT_COMPOSITE, DIRECT_EVENT_PENDING)
        and (getattr(lateral_class, "stable", None) is not True or stored_peak_is_valid(lateral_class))
    )


def mark_composite_direct_event(
    lateral_class: Any,
    certificate: dict[str, Any],
) -> None:
    """Latch a proven composite classification without changing failure state."""
    lateral_class.direct_event_status = DIRECT_EVENT_COMPOSITE
    lateral_class.direct_event_certificate = dict(certificate)
    lateral_class.direct_event_reason = str(certificate["reason"])
    lateral_class.stable = None


def _identifier_payload(identifier: tuple[str, str]) -> list[str]:
    return [str(identifier[0]), str(identifier[1])]


def _placement_key(site: Any, member_index: int) -> tuple[str, str]:
    return member_identifier(site, int(member_index))


class _MatchedPlacements:
    """Compare matching members without changing the network's concrete IDs.

    Older or externally materialized networks may contain both atom orders
    of a molecular pose. Group these only for the ambiguity test. Component
    connectivity and certificates always refer to actual registered members.
    """

    def __init__(self, graph: nx.Graph):
        self.graph = graph
        self.representatives: dict[str, list[int]] = {}

    def key(self, site: Any, index: int) -> SiteMemberId:
        key = _placement_key(site, index)
        members = getattr(site, "member_node_ids", ())
        if not 0 <= index < len(members):
            return key
        nodes = members[index]
        if len(nodes) < 2:
            return key
        representatives = self.representatives.setdefault(key[0], [])
        for other in representatives:
            if index == other or self._same_pose(members[other], nodes):
                return _placement_key(site, other)
        representatives.append(index)
        return key

    def bond_key(self, member: tuple) -> tuple:
        a, ia, b, ib, c, ic = member
        ab = tuple(sorted((self.key(a, ia), self.key(b, ib))))
        return ab, self.key(c, ic) if c is not None and ic >= 0 else None

    def _same_pose(self, left: list[int], right: list[int]) -> bool:
        graph = self.graph
        if any(
            n not in graph or graph.nodes[n].get("position") is None
            for n in (*left, *right)
        ):
            return False
        cell = np.asarray(graph.graph.get("cell", np.zeros((3, 3))), dtype=float)
        pbc = _effective_pbc(graph, cell)
        return same_placement(
            graph, left, right,
            [graph.nodes[n].get("clique") for n in left],
            [graph.nodes[n].get("clique") for n in right],
            np.asarray([graph.nodes[n]["position"] for n in left]),
            np.asarray([graph.nodes[n]["position"] for n in right]),
            cell, pbc,
        )


def _ordered_nodes(G: nx.Graph, node_ids: Iterable[int]) -> list[int]:
    return sorted(
        (int(node_id) for node_id in node_ids if int(node_id) in G),
        key=lambda node_id: (
            int(G.nodes[node_id].get("reactant_index", node_id)),
            int(node_id),
        ),
    )


def _expected_graph(G: nx.Graph, node_ids: Iterable[int]) -> nx.Graph:
    """Return the element/topology/surface-coordination graph of a placement."""
    ordered = _ordered_nodes(G, node_ids)
    out = nx.Graph()
    for local_index, node_id in enumerate(ordered):
        out.add_node(
            local_index,
            element=str(G.nodes[node_id].get("element", "")),
            clique=frozenset(
                int(value)
                for value in (G.nodes[node_id].get("clique") or ())
            ),
        )
    for left, left_id in enumerate(ordered):
        for right in range(left + 1, len(ordered)):
            right_id = ordered[right]
            if G.has_edge(left_id, right_id):
                out.add_edge(left, right)
    return out


def _observed_graph(
    G: nx.Graph,
    atoms: Atoms,
    *,
    n_slab: int,
    n_lateral: int,
    n_reacting: int,
    nl_mult: float,
) -> nx.Graph | None:
    """Extract the reacting block using the same neighbor rule as stability."""
    start = int(n_slab) + int(n_lateral)
    stop = start + int(n_reacting)
    if start < 0 or stop > len(atoms) or n_reacting < 1:
        return None

    slab_nodes = sorted(
        (
            int(node_id)
            for node_id, data in G.nodes(data=True)
            if data.get("type") in ("bulk", "surface")
        ),
        key=lambda node_id: G.nodes[node_id].get("index", node_id),
    )
    if len(slab_nodes) != int(n_slab):
        return None

    cutoffs = natural_cutoffs(atoms, mult=float(nl_mult))
    neighbors = NeighborList(
        cutoffs,
        self_interaction=False,
        bothways=True,
    )
    neighbors.update(atoms)

    out = nx.Graph()
    symbols = atoms.get_chemical_symbols()
    for local_index, ase_index in enumerate(range(start, stop)):
        bonded = {int(value) for value in neighbors.get_neighbors(ase_index)[0]}
        clique = frozenset(
            slab_nodes[slab_index]
            for slab_index in bonded
            if 0 <= slab_index < int(n_slab)
            and G.nodes[slab_nodes[slab_index]].get("type") == "surface"
        )
        out.add_node(
            local_index,
            element=str(symbols[ase_index]),
            clique=clique,
        )
    for left in range(int(n_reacting)):
        left_ase = start + left
        bonded = {int(value) for value in neighbors.get_neighbors(left_ase)[0]}
        for right in range(left + 1, int(n_reacting)):
            if start + right in bonded:
                out.add_edge(left, right)
    return out


def _same_endpoint(observed: nx.Graph, expected: nx.Graph) -> bool:
    if observed.number_of_nodes() != expected.number_of_nodes():
        return False

    def node_match(left: dict[str, Any], right: dict[str, Any]) -> bool:
        return (
            left.get("element") == right.get("element")
            and left.get("clique") == right.get("clique")
        )

    return nx.is_isomorphic(observed, expected, node_match=node_match)


def _refinement_source(
    G: nx.Graph,
    site: Any,
    member_index: int,
    metadata: dict[str, Any],
    saved_lateral: Any | None,
    *,
    n_slab: int,
    n_lateral: int,
    n_reacting: int,
    nl_mult: float,
) -> int | None:
    """Use the placement that supplied the band, even if it is no longer active.

    A lateral class shares rates across members. Its saved coordinates still
    refer to one set of substrate atoms. Recover older or reindexed records
    from the original endpoints, never from the shortened segment.
    """
    source = metadata.get("source_member_id")
    if isinstance(source, (list, tuple)) and len(source) == 2:
        identifier = tuple(source)
        for i in range(len(site.member_node_ids)):
            if member_identifier(site, i) == identifier:
                return i
    if saved_lateral is None:
        try:
            index = int(member_index)
        except (TypeError, ValueError, OverflowError):
            return None
        return index if source is None and 0 <= index < len(site.members) else None

    bond = hasattr(site, "template")
    fields: tuple[str, ...] = ("atoms_a", "atoms_b")
    if bond:
        fields = ("atoms_ab",) if getattr(site, "gas_product", False) else ("atoms_ab", "atoms_c")
    states = [getattr(saved_lateral, name, None) for name in fields]
    if not all(isinstance(state, Atoms) for state in states):
        # Some older checkpoints kept a seed member but no endpoint frames.
        seed = getattr(saved_lateral, "_warm_start_member_index", None)
        if source is None and isinstance(seed, int) and 0 <= seed < len(site.members):
            return seed
        return 0 if source is None and len(site.members) == 1 else None

    observed = []
    for atoms in states:
        state = _observed_graph(
            G, atoms, n_slab=n_slab, n_lateral=n_lateral,
            n_reacting=n_reacting, nl_mult=nl_mult,
        )
        if state is None:
            return None
        observed.append(state)
    match = None
    for index, nodes in enumerate(site.member_node_ids):
        expected = ([*nodes[0], *nodes[1]], nodes[2]) if bond else nodes
        if all(
            _same_endpoint(state, _expected_graph(G, ids))
            for state, ids in zip(observed, expected)
        ):
            if match is not None:
                return None
            match = index
    return match


def _interior_refinements(
    refinement_initial: Atoms,
    refinement_final: Atoms,
    metadata: dict[str, Any],
    saved_lateral: Any | None,
) -> list[tuple[str, int, Atoms, dict[str, Any]]]:
    """Trace each surviving minimum to the split that introduced it.

    Image indices are local to a segment. A minimum found inside the first
    band may be image zero or the last image of every subsequent band. Only
    follow consecutive splits of a single interval, and stop as soon as
    that side changed. Earlier, discarded geometries cannot prove a route.
    """
    chain = [metadata]
    count = metadata.get("refinement_count")
    history = getattr(saved_lateral, "neb_intermediate_refinement_history", None)
    if (
        isinstance(history, (list, tuple)) and isinstance(count, int)
        and 1 < count <= len(history)
        and not metadata.get("other_segments_refined")
    ):
        steps = history[-count:]
        final_keys = (
            "left_state_image_index", "right_state_image_index",
            "stalled_profile_energies_ev",
        )
        if all(
            isinstance(step, dict) and step.get("refinement_index") == i
            and not step.get("other_segments_refined")
            and step.get("source_member_id") == metadata.get("source_member_id")
            for i, step in enumerate(steps, start=1)
        ) and all(steps[-1].get(k) == metadata.get(k) for k in final_keys):
            chain.extend(reversed(steps[:-1]))

    out = []
    for side, atoms in (("left", refinement_initial), ("right", refinement_final)):
        for step in chain:
            last = len(step.get("stalled_profile_energies_ev") or []) - 1
            try:
                index = int(step[f"{side}_state_image_index"])
            except (KeyError, TypeError, ValueError, OverflowError):
                break
            if 0 < index < last:
                out.append((side, index, atoms, step))
                break
            if last < 2 or index != (0 if side == "left" else last):
                break
    return out


def _adsorbate_sites_for(G: nx.Graph, smiles: str) -> list[Any]:
    sites_by_smiles = G.graph.get("adsorbate_sites", {}) or {}
    if not isinstance(sites_by_smiles, dict):
        return []
    return list(sites_by_smiles.get(smiles, ()) or ())


def classify_diffusion_intermediate(
    G: nx.Graph,
    diffusion_site: Any,
    member_index: int,
    refinement_initial: Atoms,
    refinement_final: Atoms,
    metadata: dict[str, Any],
    *,
    n_slab: int,
    n_lateral: int,
    n_reacting: int,
    nl_mult: float,
    saved_lateral: Any | None = None,
) -> dict[str, Any] | None:
    """Prove that a direct hop contains a registered diffusion placement."""
    source = _refinement_source(
        G, diffusion_site, member_index, metadata, saved_lateral, n_slab=n_slab,
        n_lateral=n_lateral, n_reacting=n_reacting, nl_mult=nl_mult,
    )
    if source is None:
        return None
    try:
        site_a, member_a, site_b, member_b = diffusion_site.members[source]
    except (IndexError, TypeError, ValueError):
        return None
    original = {
        _placement_key(site_a, member_a),
        _placement_key(site_b, member_b),
    }
    original_id = member_identifier(diffusion_site, source)
    physical = _MatchedPlacements(G)
    physical.key(site_a, member_a)
    physical.key(site_b, member_b)

    for side, image_index, atoms, split in _interior_refinements(
        refinement_initial,
        refinement_final,
        metadata,
        saved_lateral,
    ):
        observed = _observed_graph(
            G,
            atoms,
            n_slab=n_slab,
            n_lateral=n_lateral,
            n_reacting=n_reacting,
            nl_mult=nl_mult,
        )
        if observed is None:
            continue
        matches: dict[SiteMemberId, list[SiteMemberId]] = {}
        for candidate_site in _adsorbate_sites_for(
            G,
            diffusion_site.reactant,
        ):
            for candidate_member, node_ids in enumerate(
                candidate_site.member_node_ids
            ):
                key = _placement_key(candidate_site, candidate_member)
                if key in original:
                    continue
                if _same_endpoint(observed, _expected_graph(G, node_ids)):
                    pose = physical.key(candidate_site, candidate_member)
                    if pose not in original:
                        matches.setdefault(pose, []).append(key)
        # A geometric minimum must identify one physical placement uniquely.
        if len(matches) != 1:
            continue
        # Both hops must go through the same concrete member. Two disconnected
        # copies of a pose cannot supply one leg each.
        for intermediate_key in next(iter(matches.values())):
            legs = [
                _diffusion_component_members(
                    G, endpoint, intermediate_key, diffusion_site.reactant,
                    exclude_site_id=original_id[0],
                )
                for endpoint in original
            ]
            if all(legs):
                components = list(itertools.chain.from_iterable(legs))
                break
        else:
            continue
        return {
            "policy": INTERMEDIATE_PRUNING_POLICY,
            "classification": DIRECT_EVENT_COMPOSITE,
            "channel": "diffusion",
            "reason": "registered_intermediate_diffusion_placement",
            "original_member_id": _identifier_payload(original_id),
            "intermediate_placement_id": _identifier_payload(intermediate_key),
            "component_member_ids": sorted(components),
            "refinement_side": side,
            "intermediate_image_index": int(image_index),
            "source_stage": split.get("source_stage"),
            "trigger": split.get("trigger"),
        }
    return None


def _template_key(template: Any) -> tuple[Any, ...]:
    return (
        getattr(template, "smiles_a", None),
        getattr(template, "smiles_b", None),
        getattr(template, "smiles_c", None),
        getattr(template, "bond_type", None),
    )


def intermediate_pruning_network_signature(
    G: nx.Graph,
    channel: str,
    site: Any,
) -> str:
    """Hash the materialized members relevant to one pruning decision."""
    identifiers: list[list[str]] = []
    diffusion_store = G.graph.get("diffusion_sites", {}) or {}
    if channel == "diffusion":
        smiles = str(site.reactant)
        for adsorbate_site in _adsorbate_sites_for(G, smiles):
            identifiers.extend(
                _identifier_payload(
                    member_identifier(adsorbate_site, member_index)
                )
                for member_index in range(len(adsorbate_site.member_node_ids))
            )
        if isinstance(diffusion_store, dict):
            for diffusion_site in diffusion_store.get(smiles, ()) or ():
                identifiers.extend(
                    _identifier_payload(
                        member_identifier(diffusion_site, member_index)
                    )
                    for member_index in range(len(diffusion_site.member_node_ids))
                )
    elif channel == "bond":
        template = _template_key(site.template)
        gas_product = bool(getattr(site, "gas_product", False))
        for bond_site in G.graph.get("bond_reaction_sites", []) or []:
            if (
                _template_key(bond_site.template) == template
                and bool(getattr(bond_site, "gas_product", False)) == gas_product
            ):
                identifiers.extend(
                    _identifier_payload(
                        member_identifier(bond_site, member_index)
                    )
                    for member_index in range(len(bond_site.member_node_ids))
                )
        if isinstance(diffusion_store, dict):
            for smiles in {str(value) for value in template[:3] if value}:
                for diffusion_site in diffusion_store.get(smiles, ()) or ():
                    identifiers.extend(
                        _identifier_payload(
                            member_identifier(diffusion_site, member_index)
                        )
                        for member_index in range(
                            len(diffusion_site.member_node_ids)
                        )
                    )
    else:
        raise ValueError(f"unsupported pruning channel {channel!r}")
    encoded = json.dumps(
        [INTERMEDIATE_PRUNING_POLICY, sorted(identifiers)],
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _ab_key(member: tuple[Any, ...]) -> frozenset[tuple[str, str]]:
    return frozenset(
        (
            _placement_key(member[0], member[1]),
            _placement_key(member[2], member[3]),
        )
    )


def _c_key(member: tuple[Any, ...]) -> tuple[str, str] | None:
    if member[4] is None or int(member[5]) < 0:
        return None
    return _placement_key(member[4], member[5])


def _diffusion_component_members(
    G: nx.Graph,
    left: tuple[str, str],
    right: tuple[str, str],
    smiles: str,
    *,
    exclude_site_id: str | None = None,
) -> list[list[str]]:
    target = {left, right}
    found: list[list[str]] = []
    sites_by_smiles = G.graph.get("diffusion_sites", {}) or {}
    if not isinstance(sites_by_smiles, dict):
        return found
    for diffusion_site in sites_by_smiles.get(smiles, ()) or ():
        # Symmetry-related members can share the very rate we would disable.
        if exclude_site_id is not None and site_identifier(diffusion_site) == exclude_site_id:
            continue
        for member_index, member in enumerate(diffusion_site.members):
            pair = {
                _placement_key(member[0], member[1]),
                _placement_key(member[2], member[3]),
            }
            if pair == target:
                found.append(
                    _identifier_payload(
                        member_identifier(diffusion_site, member_index)
                    )
                )
    return sorted(found)


def _diffusion_links_for_changed_placements(
    G: nx.Graph,
    original: list[tuple[Any, int]],
    alternative: list[tuple[Any, int]],
) -> list[list[str]] | None:
    original_by_key = {
        _placement_key(site, member_index): (site, int(member_index))
        for site, member_index in original
    }
    alternative_by_key = {
        _placement_key(site, member_index): (site, int(member_index))
        for site, member_index in alternative
    }
    shared = set(original_by_key) & set(alternative_by_key)
    old = [value for key, value in original_by_key.items() if key not in shared]
    new = [value for key, value in alternative_by_key.items() if key not in shared]
    if not old or len(old) != len(new):
        return None

    for old_order in itertools.permutations(old):
        component_ids: list[list[str]] = []
        valid = True
        for (new_site, new_member), (old_site, old_member) in zip(
            new,
            old_order,
        ):
            if str(new_site.reactant) != str(old_site.reactant):
                valid = False
                break
            links = _diffusion_component_members(
                G,
                _placement_key(old_site, old_member),
                _placement_key(new_site, new_member),
                str(new_site.reactant),
            )
            if not links:
                valid = False
                break
            component_ids.extend(links)
        if valid:
            return sorted(component_ids)
    return None


def classify_bond_intermediate(
    G: nx.Graph,
    bond_site: Any,
    member_index: int,
    refinement_initial: Atoms,
    refinement_final: Atoms,
    metadata: dict[str, Any],
    *,
    n_slab: int,
    n_lateral: int,
    n_reacting: int,
    nl_mult: float,
    saved_lateral: Any | None = None,
) -> dict[str, Any] | None:
    """Prove diffusion-before/after-barrier through an alternative site pair."""
    source = _refinement_source(
        G, bond_site, member_index, metadata, saved_lateral, n_slab=n_slab,
        n_lateral=n_lateral, n_reacting=n_reacting, nl_mult=nl_mult,
    )
    if source is None:
        return None
    try:
        original_member = bond_site.members[source]
    except (IndexError, TypeError, ValueError):
        return None
    original_ab = _ab_key(original_member)
    original_c = _c_key(original_member)
    physical = _MatchedPlacements(G)
    original_pose = physical.bond_key(original_member)
    original_id = member_identifier(bond_site, source)
    candidates = [
        site
        for site in (G.graph.get("bond_reaction_sites", []) or [])
        if _template_key(site.template) == _template_key(bond_site.template)
        and bool(getattr(site, "gas_product", False))
        == bool(getattr(bond_site, "gas_product", False))
        # Require an independent bond class. Suppression applies to the
        # lateral class shared by symmetry-equivalent members.
        and site_identifier(site) != original_id[0]
    ]

    for side, image_index, atoms, split in _interior_refinements(
        refinement_initial,
        refinement_final,
        metadata,
        saved_lateral,
    ):
        observed = _observed_graph(
            G,
            atoms,
            n_slab=n_slab,
            n_lateral=n_lateral,
            n_reacting=n_reacting,
            nl_mult=nl_mult,
        )
        if observed is None:
            continue
        routes: dict[tuple, dict[str, Any]] = {}
        for candidate_site in candidates:
            for candidate_index, member in enumerate(candidate_site.members):
                candidate_ab = _ab_key(member)
                candidate_c = _c_key(member)
                changed_side: str | None = None
                diffusion_components: list[list[str]] | None = None
                if candidate_ab != original_ab and candidate_c == original_c:
                    a_nodes = member[0].member_node_ids[int(member[1])]
                    b_nodes = member[2].member_node_ids[int(member[3])]
                    if not _same_endpoint(observed, _expected_graph(G, [*a_nodes, *b_nodes])):
                        continue
                    changed_side = "ab"
                    diffusion_components = _diffusion_links_for_changed_placements(
                        G,
                        [
                            (original_member[0], int(original_member[1])),
                            (original_member[2], int(original_member[3])),
                        ],
                        [
                            (member[0], int(member[1])),
                            (member[2], int(member[3])),
                        ],
                    )
                elif (
                    candidate_c is not None
                    and candidate_c != original_c
                    and candidate_ab == original_ab
                ):
                    c_nodes = member[4].member_node_ids[int(member[5])]
                    if not _same_endpoint(observed, _expected_graph(G, c_nodes)):
                        continue
                    changed_side = "c"
                    if original_member[4] is not None and member[4] is not None:
                        diffusion_components = (
                            _diffusion_links_for_changed_placements(
                                G,
                                [(original_member[4], int(original_member[5]))],
                                [(member[4], int(member[5]))],
                            )
                        )
                if changed_side is None or not diffusion_components:
                    continue
                # Only collapse label swaps after proving the two connected
                # components. Keep one complete, concrete witness per route.
                pose = physical.bond_key(member)
                if pose == original_pose or pose in routes:
                    continue
                candidate_id = member_identifier(candidate_site, candidate_index)
                routes[pose] = {
                    "changed_endpoint": changed_side,
                    "diffusion_component_member_ids": diffusion_components,
                    "bond_component_member_ids": [
                        _identifier_payload(candidate_id)
                    ],
                    "alternative_ab_placement_ids": [
                        _identifier_payload(value)
                        for value in sorted(candidate_ab)
                    ],
                    "alternative_c_placement_id": (
                        None
                        if candidate_c is None
                        else _identifier_payload(candidate_c)
                    ),
                }
        # Multiple physical alternative routes are ambiguous even if each
        # independently resembles a known reaction member.
        if len(routes) != 1:
            continue
        details = next(iter(routes.values()))
        return {
            "policy": INTERMEDIATE_PRUNING_POLICY,
            "classification": DIRECT_EVENT_COMPOSITE,
            "channel": "bond",
            "reason": "registered_alternative_bond_endpoint",
            "original_member_id": _identifier_payload(original_id),
            "component_member_ids": sorted(
                details["bond_component_member_ids"] + details["diffusion_component_member_ids"]
            ),
            **details,
            "refinement_side": side,
            "intermediate_image_index": int(image_index),
            "source_stage": split.get("source_stage"),
            "trigger": split.get("trigger"),
        }
    return None


def retain_refinement_and_maybe_suppress(
    lateral_class: Any,
    refinement_initial: Atoms,
    refinement_final: Atoms,
    metadata: dict[str, Any],
    certificate: dict[str, Any] | None,
) -> None:
    """Persist every check and stop immediately on a proven composite event."""
    lateral_class.atoms_neb_refinement_initial = refinement_initial
    lateral_class.atoms_neb_refinement_final = refinement_final
    lateral_class.neb_intermediate_refinement = dict(metadata)
    history = getattr(
        lateral_class,
        "neb_intermediate_refinement_history",
        None,
    )
    if not isinstance(history, list):
        history = []
        lateral_class.neb_intermediate_refinement_history = history
    history.append(dict(metadata))
    if certificate is None:
        return

    mark_composite_direct_event(lateral_class, certificate)
    raise CompositeDirectEventDetected(
        "NEB contains a registered intermediate; the direct event is "
        "composite and has been suppressed from KMC",
        dict(certificate),
    )


def retain_periodic_minimum_check(
    lateral_class: Any,
    candidate: Atoms,
    relaxed: Atoms,
    source_band: list[Atoms],
    metadata: dict[str, Any],
) -> None:
    """Retain force-converged, unstable and failed candidates without a rate."""
    for attribute, value in (
        ("neb_minimum_checks", dict(metadata)),
        ("atoms_neb_minimum_candidates", copy_atoms_with_results(candidate)),
        ("atoms_neb_minimum_relaxed", copy_atoms_with_results(relaxed)),
        ("atoms_neb_minimum_source_bands", [copy_atoms_with_results(a) for a in source_band]),
    ):
        rows = getattr(lateral_class, attribute, None)
        if rows is None:
            rows = []
            setattr(lateral_class, attribute, rows)
        rows.append(value)


__all__ = [
    "CompositeDirectEventDetected",
    "DIRECT_EVENT_COMPOSITE",
    "DIRECT_EVENT_ELEMENTARY",
    "DIRECT_EVENT_PENDING",
    "INTERMEDIATE_PRUNING_POLICY",
    "classify_bond_intermediate",
    "classify_diffusion_intermediate",
    "direct_event_is_admissible",
    "intermediate_pruning_network_signature",
    "mark_composite_direct_event",
    "retain_refinement_and_maybe_suppress",
    "retain_periodic_minimum_check",
]
