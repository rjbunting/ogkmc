"""Run-local reuse of member classifications on an immutable bare surface."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, TypeVar

import networkx as nx

from ogkmc.sites.identity import SiteMemberId, member_identifier


_Lateral = TypeVar("_Lateral")
_Cache = dict[SiteMemberId, tuple[Any, int, Any]]
_CURRENT: ContextVar[tuple[nx.Graph, _Cache] | None] = ContextVar(
    "ogkmc_bare_classes", default=None,
)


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
