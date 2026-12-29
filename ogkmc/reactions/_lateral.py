"""Run-local reuse of member classifications and bare electronic results."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from typing import Any, TypeVar

import networkx as nx
from ase import Atoms

from ogkmc.io.calculators import CalculatorConfigError
from ogkmc.sites.identity import SiteMemberId, member_identifier
from ogkmc.sites.stability.intermediate_pruning import direct_event_is_admissible


_Lateral = TypeVar("_Lateral")
_Cache = dict[SiteMemberId, tuple[Any, int, Any]]
_CURRENT: ContextVar[tuple[nx.Graph, _Cache] | None] = ContextVar(
    "ogkmc_bare_classes", default=None,
)


def needs_neb(lateral: Any) -> bool:
    """Apply the same eligibility rule to an event and any work done to seed it."""
    return (
        lateral.stable is None
        and not getattr(lateral, "last_failure_reason", None)
        and direct_event_is_admissible(lateral)
    )


def new_seed_capture(bare: Any) -> Any:
    """Keep temporary band diagnostics separate from the accepted bare event."""
    capture = copy(bare)
    capture.stable = None
    # Refinement and minimum callbacks append to these lists in place. A
    # shallow copy alone would add diagnostics from other members to bare.
    capture.neb_intermediate_refinement_history = []
    capture.neb_minimum_checks = []
    capture.atoms_neb_minimum_candidates = []
    capture.atoms_neb_minimum_relaxed = []
    capture.atoms_neb_minimum_source_bands = []
    capture.neb_minimum_check_count = 0
    capture.neb_minimum_candidate_limit_reached = False
    return capture


def require_rate_thermochemistry(lateral: Any, options: Any, states: tuple[str, ...]) -> None:
    """An explicit free-energy request must not silently publish an electronic rate."""
    if not getattr(options, "enabled", False):
        return
    missing = [s for s in states if getattr(lateral, f"g_{s}", None) is None]
    if missing:
        raise CalculatorConfigError(
            "Free-energy rates require complete thermochemistry. "
            f"Missing states {', '.join(missing)} for lateral class {lateral.lateral_class}."
        )


def prepare_seed_thermochemistry(
    lateral: Any, options: Any, calculator: Any, states: tuple[str, ...],
) -> bool:
    """Promote a previously validated electronic seed when it becomes active.

    A warm start for a neighbouring event has no vibrational corrections.
    Reuse its structures if available. A legacy result missing structures
    must pass the normal stability calculation again before supplying a rate.
    """
    if not lateral.stable or not getattr(options, "enabled", False):
        return False
    if all(getattr(lateral, f"g_{s}", None) is not None for s in states):
        return False
    if not direct_event_is_admissible(lateral):
        return False
    if calculator is None:
        raise CalculatorConfigError(
            "A calculator is required to complete a stored electronic "
            "reaction before using free-energy rates."
        )
    if getattr(lateral, "gas_product", False):
        states = (*states, "c_gas_reference")
    if any(
        not isinstance(getattr(lateral, f"atoms_{s}", None), Atoms)
        or getattr(lateral, f"energy_{s}", None) is None
        for s in states
    ):
        lateral.stable = None
        return False
    return True


@contextmanager
def bare_class_cache(graph: nx.Graph | None) -> Iterator[None]:
    """Isolate one KMC run, including its per-site calculator pool jobs.

    Jobs inherit the context and own disjoint sites. Keeping this off the
    graph avoids persisting derived lookups or reusing them across restarts.
    """
    token = _CURRENT.set((graph, {}) if graph is not None else None)
    try:
        yield
    finally:
        _CURRENT.reset(token)


def classify_member(
    classify: Callable[..., _Lateral],
    graph: nx.Graph,
    site: Any,
    member: int,
    *,
    n_shells: int,
    ignore_lateral: bool,
) -> _Lateral:
    """Reuse only the class object. Applicability and rates remain dynamic."""
    context = _CURRENT.get() if ignore_lateral else None
    if context is None or context[0] is not graph:
        return classify(graph, site, member, n_shells=n_shells, ignore_lateral=ignore_lateral)

    cache = context[1]
    key = member_identifier(site, member)
    hit = cache.get(key)
    # A reconstructed site can share a scientific ID but owns its own
    # lateral classes. It must establish membership on the new object.
    if hit is not None and hit[0] is site and hit[1] == n_shells:
        return hit[2]

    lateral = classify(graph, site, member, n_shells=n_shells, ignore_lateral=True)
    cache[key] = (site, n_shells, lateral)
    return lateral
