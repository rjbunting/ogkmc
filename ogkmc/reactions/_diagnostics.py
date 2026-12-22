"""Notify the KMC output manager of diagnostic changes during member evaluation."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

DiagnosticSink = Callable[[str, Any, Any, bool], None]
_sink: ContextVar[DiagnosticSink | None] = ContextVar("kmc_diagnostic_sink", default=None)


@contextmanager
def collect_diagnostics(sink: DiagnosticSink | None) -> Iterator[None]:
    """Scope the sink to one session, including copied calculator job contexts."""
    token = _sink.set(sink)
    try:
        yield
    finally:
        _sink.reset(token)


def diagnostic_sink() -> DiagnosticSink | None:
    return _sink.get()


def note_diagnostic(kind: str, site: Any, lateral: Any, *, changed: bool = True) -> None:
    """Queue the class by reference. Publish its final state after jobs complete."""
    sink = _sink.get()
    if sink is not None:
        sink(kind, site, lateral, changed)
