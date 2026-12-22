"""Persistence, trajectory, summary, and checkpoint handling for KMC."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ogkmc.io.event_transitions import reaction_transition
from ogkmc.io.reaction_index import stable_event_id
from ogkmc.kmc.models import KMCChannels, KMCObservers, KMCRuntime, KMCSettings, KMCSystem
from ogkmc.kmc.restart import capture_rng_state, reactants_for_checkpoint
from ogkmc.reactions._diagnostics import DiagnosticSink
from ogkmc.sites.diffusion import DiffusionSite


def persist_bare_neb_calculations(writer, channels: KMCChannels, *, step: int) -> None:
    """Flush internal reference calculations during normal and failed sweeps."""
    write_bare = getattr(writer, "write_bare_neb", None)
    if not callable(write_bare):
        return
    for kind, sites in (
        ("diffusion", channels.diffusion_sites),
        ("bond", channels.bond_sites),
    ):
        for site in sites:
            for lateral_class in site.lateral_classes:
                if (
                    getattr(lateral_class, "_seed_only", False)
                    and not getattr(lateral_class, "members", None)
                ):
                    write_bare(site, lateral_class, kind=kind, step=step)


class KMCDiagnosticQueue:
    """Reconcile saved classes once, then publish only incoming changes."""

    def __init__(
        self,
        system: KMCSystem,
        channels: KMCChannels,
        observers: KMCObservers,
    ) -> None:
        self.system = system
        self.channels = channels
        self.observers = observers
        self._site_counts: dict[str, int] = {}
        # These object identities are local to a session. Sites and their
        # classes remain live in the append-only channel lists.
        self._pending: dict[tuple[str, int, int], tuple[Any, Any]] = {}
        self._published: set[tuple[str, int, int, bool]] = set()

    @property
    def diagnostic_sink(self) -> DiagnosticSink | None:
        if self.observers.reaction_writer is None and self.observers.summary_collector is None:
            return None
        return self.queue_diagnostic

    @staticmethod
    def _seed_only(lc) -> bool:
        return bool(getattr(lc, "_seed_only", False) and not getattr(lc, "members", None))

    @staticmethod
    def _invalid(lc) -> bool:
        return (
            getattr(lc, "stable", None) is False
            or bool(getattr(lc, "last_failure_reason", None))
            or getattr(lc, "direct_event_status", None) == "composite"
        )

    def queue_diagnostic(self, kind: str, site, lc, changed: bool = True) -> None:
        """Deduplicate notifications from symmetry-equivalent members."""
        key = (kind, id(site), id(lc))
        if changed or (*key, self._seed_only(lc)) not in self._published:
            self._pending[key] = (site, lc)

    def _collect_new_sites(self) -> None:
        # Initialisation (including resume) visits the entire network. Later
        # network expansion only appends sites, so visit just the new suffix.
        for kind, sites in (
            ("diffusion", self.channels.diffusion_sites),
            ("adsorption", self.system.adsorbate_sites),
            ("bond", self.channels.bond_sites),
        ):
            start = self._site_counts.get(kind, 0)
            if start == len(sites):
                continue
            for site in sites[start:]:
                for lc in site.lateral_classes:
                    if self._invalid(lc) or self._seed_only(lc):
                        self.queue_diagnostic(kind, site, lc)
            self._site_counts[kind] = len(sites)

    def flush(self, step: int) -> None:
        if self.diagnostic_sink is None:
            return
        self._collect_new_sites()
        writer = self.observers.reaction_writer
        collector = self.observers.summary_collector
        # Worker jobs have finished. Use the final role of every class, even
        # if a bare seed became an active channel during the same sweep.
        for key, (site, lc) in self._pending.items():
            kind = key[0]
            seed = self._seed_only(lc)
            if seed:
                write_bare = getattr(writer, "write_bare_neb", None)
                if callable(write_bare):
                    write_bare(site, lc, kind=kind, step=step)
            elif self._invalid(lc):
                write = getattr(writer, f"write_invalid_{kind}", None)
                if callable(write):
                    write(site, lc, step=step)
                discover = getattr(collector, f"discover_invalid_{kind}", None)
                if callable(discover):
                    discover(site, lc)
            else:
                continue
            self._published.add((*key, seed))
        self._pending.clear()


class KMCOutputManager:
    """Keep optional output callbacks out of the scientific event loop."""

    def __init__(
        self,
        system: KMCSystem,
        settings: KMCSettings,
        channels: KMCChannels,
        observers: KMCObservers,
        runtime: KMCRuntime,
    ) -> None:
        self.system = system
        self.settings = settings
        self.channels = channels
        self.observers = observers
        self.runtime = runtime
        self._last_checkpoint_step: int | None = None
        self._last_event_id: str | None = None
        self.diagnostics = KMCDiagnosticQueue(system, channels, observers)

    @property
    def diagnostic_sink(self) -> DiagnosticSink | None:
        return self.diagnostics.diagnostic_sink

    def persist_reactions(self, reactions: Iterable, *, step: int) -> None:
        writer = self.observers.reaction_writer
        collector = self.observers.summary_collector
        for reaction in reactions:
            if reaction is None:
                continue
            if writer is not None:
                writer.ensure_reaction(
                    reaction,
                    step=step,
                    gas_energies=self.runtime.gas_energies,
                    gas_free_energies=self.runtime.gas_free_energies,
                )
            discover = getattr(collector, "discover", None)
            if callable(discover):
                discover(reaction, valid=True)

    def initialise(self) -> None:
        """Materialise discovered reactions and the optional initial frame."""
        collector = self.observers.summary_collector
        set_run_id = getattr(collector, "set_run_id", None)
        if callable(set_run_id):
            reaction_writer = self.observers.reaction_writer
            set_run_id(
                self.system.graph.graph.get("run_id")
                or getattr(reaction_writer, "run_id", None)
            )
        self.persist_reactions(
            (
                reaction
                for reaction in self.runtime.reaction_index.reactions
                if reaction is not None
            ),
            step=self.runtime.start_step,
        )
        self.diagnostics.flush(self.runtime.start_step)

        trajectory_writer = self.observers.trajectory_writer
        if (
            trajectory_writer is not None
            and not getattr(trajectory_writer, "append", False)
        ):
            self._write_trajectory(
                step=self.runtime.start_step,
                frame_kind="initial",
            )

    def _write_trajectory(
        self,
        *,
        step: int,
        frame_kind: str | None = None,
        force: bool = False,
    ) -> None:
        """Write one due frame without eagerly materialising skipped snapshots."""
        writer = self.observers.trajectory_writer
        if writer is None:
            return

        should_write = getattr(writer, "should_write", None)
        if not force and callable(should_write) and not should_write(step=step):
            return

        from ogkmc.io.atoms import atoms_from_graph

        metadata = {
            "run_id": self.system.graph.graph.get("run_id"),
            "simulated_time_s": float(self.runtime.current_time_s),
            "event_id": self._last_event_id,
            "frame_kind": (
                frame_kind
                or ("initial" if int(step) == self.runtime.start_step else "periodic")
            ),
            "segment_start_step": int(self.runtime.start_step),
        }
        metadata = {
            key: value for key, value in metadata.items() if value is not None
        }
        write_snapshot = getattr(
            writer,
            "write_final_snapshot" if force else "maybe_write_snapshot",
            None,
        )
        if callable(write_snapshot):
            kwargs: dict[str, object] = {"step": step}
            if getattr(writer, "supports_frame_metadata", False):
                kwargs["metadata"] = metadata
            write_snapshot(lambda: atoms_from_graph(self.system.graph), **kwargs)
            return
        # Compatibility path for third-party trajectory observers.
        if not force:
            writer.maybe_write(atoms_from_graph(self.system.graph), step=step)

    def capture_transition(self, reaction):
        """Capture pre-event state only when an event writer needs it."""
        if self.observers.reaction_writer is None:
            return None
        return reaction_transition(reaction)

    def record_event(
        self,
        reaction,
        *,
        step: int,
        time_s: float,
        tau_s: float,
        transition,
    ) -> None:
        writer = self.observers.reaction_writer
        record = None
        if writer is not None:
            record = writer.record(
                step=step,
                time_s=time_s,
                tau_s=tau_s,
                reaction=reaction,
                gas_energies=self.runtime.gas_energies,
                gas_free_energies=self.runtime.gas_free_energies,
                transition=transition,
            )
        collector = self.observers.summary_collector
        if collector is not None:
            add_event = getattr(collector, "add_event", None)
            if record is not None and callable(add_event):
                add_event(record.to_jsonable(include_static=False))
            else:
                collector.add(reaction, step=step)
        self._last_event_id = (
            getattr(record, "event_id", None)
            or stable_event_id(
                self.system.graph.graph.get("run_id"),
                int(step),
            )
        )

    def finish_step(
        self,
        *,
        step: int,
        reactions: Iterable,
        invalid_diffusion_sites: Iterable[DiffusionSite],
    ) -> None:
        """Persist newly discovered states, frame, and periodic checkpoint."""
        self.persist_reactions(reactions, step=step)
        # Custom recompute functions can still report diffusion sites using
        # the old two-list interface. Native jobs submit individual classes.
        if self.diagnostic_sink is not None:
            for site in invalid_diffusion_sites:
                for lc in site.lateral_classes:
                    self.diagnostics.queue_diagnostic("diffusion", site, lc)
        self.diagnostics.flush(step)

        requested_final_step = self.runtime.start_step + int(self.settings.n_steps)
        self._write_trajectory(
            step=step,
            frame_kind=("final" if int(step) == requested_final_step else "periodic"),
        )
        self.write_checkpoint(step=step)

    def write_checkpoint(self, *, step: int, force: bool = False) -> None:
        writer = self.observers.checkpoint_writer
        if writer is None:
            return
        should_write = getattr(writer, "should_write", None)
        if callable(should_write) and not should_write(step=step, force=force):
            return

        committed_event_count = None
        committed_event_offset = None

        # A checkpoint is only authoritative after every output derived from
        # its state has reached durable storage.
        trajectory = self.observers.trajectory_writer
        sync_trajectory = getattr(trajectory, "sync_for_checkpoint", None)
        if callable(sync_trajectory):
            sync_trajectory()
        reaction_writer = self.observers.reaction_writer
        sync_events = getattr(reaction_writer, "sync_for_checkpoint", None)
        if callable(sync_events):
            commit = sync_events()
            committed_event_count = int(commit.count)
            committed_event_offset = int(commit.offset)
            self._mark_history_committed(commit)
        payload = dict(
            step=step,
            time_s=self.runtime.current_time_s,
            time_residual_s=self.runtime.time_residual_s,
            reaction_site_order=tuple(self.runtime.reaction_index.base),
            graph=self.system.graph,
            adsorbate_sites=self.system.adsorbate_sites,
            diffusion_sites=self.channels.diffusion_sites,
            bond_sites=self.channels.bond_sites,
            reactants=reactants_for_checkpoint(
                self.system.reactants,
                self.system.graph,
            ),
            frozen_indices=self.settings.frozen_indices,
            reaction_counts=self.runtime.reaction_counts,
            rng_state=capture_rng_state(self.runtime.rng),
        )
        if committed_event_count is not None:
            payload["committed_event_count"] = committed_event_count
            payload["committed_event_offset"] = committed_event_offset
        else:
            # Standalone API users may provide checkpoints without an event
            # writer. In that compatibility mode there is no reconstructible
            # source of truth, so retaining history is required for correctness.
            payload["history"] = list(self.runtime.history)
        trajectory_offset = getattr(trajectory, "committed_offset", None)
        if isinstance(trajectory_offset, int):
            payload["committed_trajectory_offset"] = trajectory_offset
        if force:
            result = writer.maybe_write(force=True, **payload)
        else:
            result = writer.maybe_write(**payload)
        # The built-in writer exposes should_write and may return a Path.
        # Supporting either convention keeps lightweight observer fakes and
        # third-party writers compatible.
        if result is not None or callable(should_write):
            self._last_checkpoint_step = int(step)

    def close(self) -> None:
        """Commit final persistence state and close the trajectory."""
        trajectory = self.observers.trajectory_writer
        final_step = self.runtime.start_step + self.runtime.steps_executed
        try:
            self._write_trajectory(
                step=final_step,
                frame_kind="final",
                force=True,
            )
            if (
                self.runtime.steps_executed > 0
                and self.observers.checkpoint_writer is not None
            ):
                if self._last_checkpoint_step != final_step:
                    self.write_checkpoint(step=final_step, force=True)
            else:
                reaction_writer = self.observers.reaction_writer
                sync_events = getattr(reaction_writer, "sync_for_checkpoint", None)
                if callable(sync_events):
                    self._mark_history_committed(sync_events())
        finally:
            if trajectory is not None:
                trajectory.close()

    def _mark_history_committed(self, commit) -> None:
        """Release a lazy history suffix once its event rows are durable."""
        mark_committed = getattr(self.runtime.history, "mark_committed", None)
        if callable(mark_committed):
            mark_committed(
                count=int(commit.count),
                offset=int(commit.offset),
            )


__all__ = ["KMCDiagnosticQueue", "KMCOutputManager"]
