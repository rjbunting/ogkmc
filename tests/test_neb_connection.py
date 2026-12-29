"""Connected chains, partial results and untrusted saddle guesses."""

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms

from ogkmc.sites.stability import Connection, connect_minima
from ogkmc.sites.stability import connection
from tests.test_anchored_neb import Wells, pose


class SoftWells(Wells):
    """The endpoints pass at 0.05 eV/Å while a soft coordinate is still moving."""

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        y = self.atoms.positions[1, 1]
        self.results["energy"] -= 0.95 * y**2
        self.results["forces"][1, 1] = -0.1 * y


@pytest.mark.parametrize("identity", ["stable", "transient", "missing", "ambiguous"])
def test_match_only_by_independent_descent_of_both_original_anchors(identity):
    original = [pose(0, 0.42), pose(1, 0.42)]
    positions = [x.positions.copy() for x in original]
    rows = []
    traces = {}

    def site(x):
        u, v = x.positions[1, :2]
        # A temporary site change on just one descent disqualifies the match
        # even if the initial and final contact sets are identical.
        if identity == "transient" and u > 0.5 and 0.20 < v < 0.28:
            return 2
        return round(u) if identity != "ambiguous" else 0

    result = connect_minima(
        *original,
        SoftWells(),
        max_links=1,
        adsorbate_indices=(1,),
        bond_hint=lambda *_: (0, 1, True),
        same_basin=None if identity == "missing" else lambda a, b: site(a) == site(b),
        record=rows.append,
        save_release=lambda label, side, frames: traces.update({(label, side): frames}),
    )
    for x, before in zip(original, positions):
        np.testing.assert_array_equal(x.positions, before)
    checks = [r for r in rows if r.get("stage") == "endpoint_descent"]
    if identity != "stable":
        assert result.status == "incomplete" and result.maximum_eV is None
        assert len(result.gaps) == 2
        if identity == "transient":
            assert [r["matched"] for r in checks] == [True, False]
        else:
            assert not checks
        return
    assert result.status == "direct" and result.maximum_eV == pytest.approx(1.0)
    [link] = result.segments
    assert link.climb and link.fmax <= 0.05
    assert len(checks) == 2
    for i, check in enumerate(checks):
        samples = traces["1_tangent_endpoint", i]
        released = traces["1_tangent", i][-1]
        np.testing.assert_array_equal(samples[0].positions, positions[i])
        np.testing.assert_array_equal(link.path[-i].positions, positions[i])
        assert np.all(np.diff([x.get_potential_energy() for x in samples]) < 0)
        assert connection._norm(connection._delta(original[i], released)) > 0.25
        assert check["matched"] and check["physical"] <= 0.01 and check["distance"] <= 0.25


class CoupledBond(Calculator):
    """Transfer one atom toward a pair with a stiff internal coordinate."""

    implemented_properties = ["energy", "forces"]
    initial = np.array([[0, 0, -2], [0, 0, 0], [2, 0, 0], [3, 0, 0]], dtype=float)

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        q = self.atoms.positions - self.initial
        x, q[1, 0] = q[1, 0], 0
        t = np.pi / 1.2
        w = np.sin(t * x)
        # Both atoms move together along the curved valley. Omitting one
        # from the measured block creates a spurious negative eigenvalue.
        q[2:, 1] -= 0.45 * w
        d = q[3, 1] - q[2, 1]
        f = -3 * q
        f[1, 0] = -t * np.cos(t * x) * (2 * w + 0.45 * f[2:, 1].sum())
        f[2, 1] += 45 * d
        f[3, 1] -= 45 * d
        self.results = dict(energy=w * w + 1.5 * np.sum(q * q) + 22.5 * d * d, forces=f)


def coupled_endpoints():
    a = Atoms(
        "PdHOH",
        positions=CoupledBond.initial,
        cell=[8, 8, 15],
        pbc=[True, True, False],
        constraint=FixAtoms(indices=[0]),
    )
    b = a.copy()
    b.positions[1, 0] = 1.2
    return a, b


@pytest.mark.parametrize("reverse", [False, True])
def test_recover_ordinary_band_from_endpoints_only(reverse):
    a, b = coupled_endpoints()
    if reverse:
        a, b = b, a
    rows = []
    result = connect_minima(
        a,
        b,
        CoupledBond(),
        adsorbate_indices=[1, 2, 3],
        steps=8,
        record=rows.append,
    )
    [handoff] = [r for r in rows if r.get("stage") == "handoff"]
    assert not handoff["climb"] and handoff["fmax"] > 0.05
    assert [r["method"] for r in rows if r.get("stage") == "attempt"] == ["local"]
    assert result.status == "direct" and not result.gaps
    assert result.maximum_eV == pytest.approx(1.0, abs=1e-5)
    [band] = result.segments
    assert band.climb and band.fmax <= 0.05
    assert connection._norm(band.path[band.peak].get_forces()) <= 0.05
    for end, image in ((a, band.path[0]), (b, band.path[-1])):
        np.testing.assert_array_equal(end.positions, image.positions)
    assert {
        r["side"]
        for r in rows
        if r.get("stage") == "release" and r["settled"] and r["physical"] <= 0.01
    } == {0, 1}


@pytest.mark.parametrize(
    "gap,steps,recovery",
    [
        (0.35, 60, None),
        (0.30, 60, "refine_descent"),
        (0.35, 26, None),
        (0.35, 20, "continue_flanks"),
    ],
)
def test_peak_can_travel_further_than_one_final_interval(gap, steps, recovery):
    calc, events = CoupledBond(), []
    ends = [connection._measure(x, calc) for x in coupled_endpoints()]
    opts = connection.BandSettings(max_gap=gap, steps=steps, continuation_steps=220)
    q, v = connection._interpolation_seed(*ends, opts, calc, events.append, False)
    peak, traces = connection._launch(
        q,
        v,
        ends,
        opts,
        calc,
        events.append,
        refine=True,
        fragment=(1, 2, 3),
        same=lambda a, b: connection._norm(connection._delta(a, b)) <= opts.pose_tol,
    )
    assert connection._norm(connection._delta(q, peak)) > opts.max_gap
    link = connection._rebuild(peak, ends, traces, calc, opts, events.append)
    assert link.status == "converged" and link.fmax <= opts.fmax
    retries = [
        r["stage"] for r in events if r.get("stage") in {"refine_descent", "continue_flanks"}
    ]
    assert retries == ([recovery] if recovery else [])
    if steps == 26:
        # The full-band fit now finishes inside this original allowance.
        assert sum(r.get("stage") == "stable_fit" for r in events) == 1
    np.testing.assert_array_equal(link.path[link.peak].positions, peak.positions)
    for x, y in zip(link.path, link.path[1:]):
        assert connection._norm(connection._delta(x, y)) <= opts.max_gap


def test_deeper_minimum_interrupts_refit_before_a_new_climbing_band_is_verified():
    from dataclasses import replace

    class DeepWells(Wells):
        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            x = self.atoms.positions[1, 0]
            scale = 1.2 if x < 1 else 1.0
            self.results["energy"] *= scale
            self.results["forces"][1] *= scale
            t = x - 1
            if abs(t) < 0.5:
                self.results["energy"] -= 0.15 * (1 - 4 * t**2) ** 2
                self.results["forces"][1, 0] -= 2.4 * t * (1 - 4 * t**2)

    calc = DeepWells()
    opts = connection.BandSettings(fmax=0.01, verify_mesh=True, reuse_points=True)
    path = [connection._measure(pose(x), calc) for x in np.linspace(0, 2, 9)]
    events, saved = [], []
    result = connection._refit(
        path, 2, [3.0] * 8, calc, opts, events.append, on_valley=saved.append
    )
    assert result is None and events[-1]["stage"] == "refit_valley"
    [parent] = saved
    assert parent.status == "split"
    [child] = connection.run_anchored_neb(
        parent.path,
        calc,
        replace(opts, start_climbing=True),
        initial_springs=parent.springs,
        record=events.append,
    )
    assert [e["bracket"] for e in events if "bracket" in e] == [[0, 4]]
    assert child.status == "converged" and child.climb and child.fmax <= opts.fmax
    assert child.path[-1].positions[1, 0] == pytest.approx(1)
    assert child.energies[child.peak] == pytest.approx(1.2, abs=1e-4)
    assert path[-1].positions[1, 0] == 2


def test_dense_refit_converges_without_moving_the_coupled_bond_peak():
    from dataclasses import replace

    calc, rows = CoupledBond(), []
    a, b = [connection._measure(x, calc) for x in coupled_endpoints()]
    opts = connection.BandSettings(max_gap=0.35, steps=56, continuation_steps=220)
    q, v = connection._interpolation_seed(a, b, opts, calc, rows.append, False)
    peak, traces = connection._launch(
        q,
        v,
        (a, b),
        opts,
        calc,
        rows.append,
        refine=True,
        fragment=(1, 2, 3),
        same=lambda x, y: connection._norm(connection._delta(x, y)) <= opts.pose_tol,
    )
    # Keep the fine grid and tight force target. The Anderson fit may reach
    # tolerance in one pass or need a restart depending on numerical rounding.
    mesh = replace(opts, max_gap=0.15, spring=6.0, fmax=0.025)
    result = connection._rebuild(peak, (a, b), traces, calc, mesh, rows.append)
    assert result.status == "converged" and result.fmax <= mesh.fmax
    np.testing.assert_array_equal(result.path[result.peak].positions, peak.positions)
    for x, y in zip(result.path, result.path[1:]):
        assert connection._norm(connection._delta(x, y)) <= mesh.max_gap


def test_refit_keeps_improving_past_24_steps_on_the_same_mesh(monkeypatch):
    from ogkmc.sites.stability import anchored

    # On a straight band the only flank force is the spring imbalance.
    # Projected descent reduces it by a factor of 1 - 2*k/alpha per step.
    # This exercises the restart budget independently of Anderson mixing.
    monkeypatch.setattr(anchored, "_optimizer", anchored._ProjectedDescent)
    calc, rows = Wells(), []
    path = [connection._measure(pose(x), calc) for x in (0, 0.15, 0.5, 0.85, 1)]
    mesh = connection.BandSettings(max_gap=0.4, steps=32, spring=0.3, fmax=0.006)
    result = connection._refit(path, 2, [mesh.spring] * 4, calc, mesh, rows.append)
    [start] = [i for i, r in enumerate(rows) if r.get("stage") == "continue_flanks"]
    continuation = [r for r in rows[start + 1 :] if r.get("phase") == "climb"]
    assert continuation[0]["fmax"] == pytest.approx(rows[start]["fmax"])
    assert continuation[24]["fmax"] > mesh.fmax
    assert 24 < continuation[-1]["step"] <= mesh.steps
    assert result.status == "converged" and result.fmax <= mesh.fmax
    assert result.peak == 2 and result.springs == [mesh.spring] * 4
    np.testing.assert_array_equal(result.path[result.peak].positions, path[2].positions)


@pytest.mark.parametrize("budget,veto", [(2, False), (1, False), (2, True)])
def test_one_finer_band_on_numerical_failure_only(monkeypatch, budget, veto):
    original = connection._launch
    a, b = coupled_endpoints()
    rows = []

    def launch(q, v, anchors, settings, *args, **kwargs):
        for x, supplied in zip(anchors, (a, b)):
            np.testing.assert_array_equal(x.positions, supplied.positions)
        if settings.images == 3 and not veto:
            return None
        return original(q, v, anchors, settings, *args, **kwargs)

    monkeypatch.setattr(connection, "_launch", launch)
    result = connect_minima(
        a,
        b,
        CoupledBond(),
        adsorbate_indices=(1, 2, 3),
        record=rows.append,
        max_links=budget,
        peak_first=True,
        validate=lambda band: not veto,
    )
    counts = [r["images"] for r in rows if r.get("stage") == "search"]
    if budget == 1 or veto:
        assert counts == [3] and result.status == "incomplete"
        assert result.maximum_eV is None
        if veto:
            assert any(r.get("stage") == "geometry_veto" for r in rows)
        return
    assert counts == [3, 5]
    assert result.status == "direct" and result.maximum_eV == pytest.approx(1.0, abs=1e-3)
    assert [r["pair"] for r in rows if r.get("stage") == "verified"] == [2]


def test_fallback_uses_discovered_bracket_and_keeps_original_gaps(monkeypatch):
    # The real band discovers two valleys. Force the peak correction to
    # give up and observe which two minima are passed to the fallback.
    attempts = []
    starts = []

    def no_peak(q, v, anchors, *args, **kwargs):
        attempts.append(tuple(round(x.positions[1, 0]) for x in anchors))

    def no_seed(a, b, *args):
        starts.append((round(a.positions[1, 0]), round(b.positions[1, 0])))

    monkeypatch.setattr(connection, "_launch", no_peak)
    monkeypatch.setattr(connection, "_interpolation_seed", no_seed)
    result = connect_minima(pose(0), pose(3), Wells())
    assert attempts == [(1, 2)]
    assert starts == [(1, 2), (1, 2)]
    assert result.status == "incomplete" and result.maximum_eV is None
    [(a, b)] = result.gaps
    assert (a.positions[1, 0], b.positions[1, 0]) == (0, 3)


@pytest.mark.parametrize("width,accepted", [(0.8, True), (1.0, False)])
def test_shallow_release_or_restart_from_original_kick(width, accepted):
    class SoftWells(Wells):
        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            x, y, z = self.atoms.positions[1]
            self.results["energy"] = 0.02 * np.sin(np.pi * x / width) ** 2 + y**2 + z**2
            self.results["forces"][1, 0] = -0.02 * np.pi * np.sin(2 * np.pi * x / width) / width

    rows, traces = [], []
    result = connect_minima(
        pose(0),
        pose(width),
        SoftWells(),
        diffusion=True,
        adsorbate_indices=[1],
        record=rows.append,
        save_release=lambda name, side, trace: traces.append(trace),
    )
    assert result.status == "direct"
    assert result.maximum_eV == pytest.approx(0.02)
    trials = [r for r in rows if r.get("stage") == "nearby"]
    releases = [r for r in rows if r.get("stage") == "release"]
    assert len(trials) == len(releases) == len(traces) == 2
    kick = next(r["amplitude"] for r in rows if r.get("stage") == "kick")
    for i, (trial, release, path) in enumerate(zip(trials, releases, traces)):
        assert trial["accepted"] is accepted
        assert (trial["steps"] == release["steps"]) is accepted
        assert release["physical"] < 0.01
        assert path[0].positions[1, 0] == pytest.approx(width / 2 + (2 * i - 1) * kick)
        assert path[-1].positions[1, 0] == pytest.approx(i * width, abs=0.02)
        assert np.all(np.diff([a.get_potential_energy() for a in path]) < 0)


def test_direct_and_reversed_reuse_need_fresh_forces():
    rows, releases = [], []
    a, b = pose(0), pose(1)
    seeds = [pose(x) for x in np.linspace(1, 0, 5)]
    for x in seeds:
        x.calc = SinglePointCalculator(x, energy=-100, forces=np.ones((2, 3)))
    solved = connect_minima(
        a,
        b,
        Wells(),
        seeds=[seeds],
        record=rows.append,
        save_release=lambda name, i, trace: releases.append((name, i, trace)),
    )
    assert isinstance(solved, Connection)
    assert solved.status == "direct" and not solved.gaps
    assert solved.maximum_eV == pytest.approx(1.0)
    assert [r["method"] for r in rows if r.get("stage") == "attempt"] == ["reused"]
    assert len(releases) == 2
    for name, i, trace in releases:
        assert name == "1_reused"
        assert np.all(np.diff([a.get_potential_energy() for a in trace]) < 0)
        assert trace[-1].positions[1, 0] == pytest.approx(i, abs=0.01)
        assert np.max(np.linalg.norm(trace[-1].get_forces(), axis=1)) < 0.01
    assert a.calc is b.calc is None
    assert seeds[2].get_potential_energy() == -100


def test_ordered_chain_requires_both_missing_intervals():
    rows = []
    result = connect_minima(pose(0), pose(3), Wells(), record=rows.append)
    assert result.status == "via_minima"
    assert result.maximum_eV == pytest.approx(1.0)
    assert len(result.segments) == 3
    assert not result.gaps
    assert sum(1 for r in rows if r.get("stage") == "search") == 3
    for i, segment in enumerate(result.segments):
        assert segment.status == "converged"
        assert segment.fmax <= 0.05
        assert segment.path[0].positions[1, 0] == pytest.approx(i, abs=0.01)
        assert segment.path[-1].positions[1, 0] == pytest.approx(i + 1, abs=0.01)
        if i:
            np.testing.assert_array_equal(
                segment.path[0].positions, result.segments[i - 1].path[-1].positions
            )


def test_hydrogen_transfer_can_anchor_a_chain_between_other_molecular_graphs():
    from ogkmc.sites.stability.adsorption import _bond_set

    # Analytic three-well path. H1 binds O2 in the middle well and O4 in
    # the final well. Neither input contains the intermediate water molecule.
    class TransferWells(Wells):
        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results["forces"] = np.pad(self.results["forces"], ((0, 3), (0, 0)))

    def endpoint(x):
        image = pose(x)
        image += Atoms("OHO", positions=[[1, 1.25, 0], [1, 2.25, 0], [2, -1.25, 0]])
        return image

    ids = {1, 2, 3, 4}

    def bonds(image):
        return {edge for edge in _bond_set(image, nl_mult=0.9) if edge <= ids}

    a, b = endpoint(0), endpoint(2)
    result = connect_minima(
        a,
        b,
        TransferWells(),
        adsorbate_indices=sorted(ids),
        interpolation="linear",
        same_basin=lambda x, y: bonds(x) == bonds(y),
    )
    assert result.status == "via_minima" and not result.gaps
    left, right = result.segments
    assert bonds(a) == {frozenset((2, 3))}
    assert bonds(b) == bonds(a) | {frozenset((1, 4))}
    assert bonds(left.path[-1]) == bonds(a) | {frozenset((1, 2))}
    np.testing.assert_array_equal(left.path[-1].positions, right.path[0].positions)
    assert all(link.climb and link.fmax <= 0.05 for link in result.segments)


@pytest.mark.parametrize(
    "budget, defer, hint", [(2, False, False), (4, False, False), (4, True, False), (4, True, True)]
)
def test_failed_refit_can_reuse_settled_minima_but_must_reverify_each_link(
    monkeypatch, budget, defer, hint
):
    class TransferWells(Wells):
        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            displacement = self.atoms.positions[2] - [1, 1.05, 0]
            self.results["energy"] += 2 * displacement @ displacement
            self.results["forces"] = np.vstack([self.results["forces"], -4 * displacement])

    def endpoint(x):
        return pose(x) + Atoms("O", positions=[[1, 1.05, 0]])

    rebuild = connection._rebuild
    interrupted = []

    def break_first_fit(q, anchors, *args, on_valley=None):
        if not interrupted:
            interrupted.append(anchors)
            # An unverified image from the failed fit must never be an endpoint.
            on_valley(object())
            return None
        return rebuild(q, anchors, *args, on_valley=on_valley)

    monkeypatch.setattr(connection, "_rebuild", break_first_fit)
    events, saved = [], []
    result = connect_minima(
        endpoint(0),
        endpoint(3),
        TransferWells(),
        adsorbate_indices=[1, 2],
        interpolation="linear",
        peak_first=True,
        max_links=budget,
        defer_site_moves=defer,
        bond_hint=(lambda *_: (1, 2, False)) if hint else None,
        record=events.append,
        save_link=lambda i, band: saved.append((i, band)),
    )
    assert [e["pair"] for e in events if e.get("stage") == "rebracket_releases"] == [1]
    deferred = defer and not hint
    assert sum(e.get("stage") == "defer_site_move" for e in events) == int(deferred)
    assert [i for i, _ in saved] == list(range(2, budget + 1 - int(deferred)))
    central = saved[0][1]
    for anchor, image in zip(interrupted[0], [central.path[0], central.path[-1]]):
        np.testing.assert_array_equal(anchor.positions, image.positions)
    assert all(link.climb and link.fmax <= 0.05 for link in result.segments)
    if budget == 2:
        assert result.status == "incomplete" and result.maximum_eV is None
        assert len(result.gaps) == 2
    elif deferred:
        assert result.status == "incomplete" and result.maximum_eV is None
        [(x, y)] = result.gaps
        np.testing.assert_array_equal(x.positions, central.path[-1].positions)
        np.testing.assert_array_equal(y.positions, endpoint(3).positions)
        assert result.segments == [saved[1][1], central]
    else:
        assert result.status == "via_minima" and not result.gaps
        assert result.segments == [saved[1][1], central, saved[2][1]]
        for left, right in zip(result.segments, result.segments[1:]):
            np.testing.assert_array_equal(left.path[-1].positions, right.path[0].positions)


def test_deferred_search_requires_mobile_reacting_atoms_and_never_skips_original():
    a, b = coupled_endpoints()
    for settings in [dict(adsorbate_indices=[1]), dict(adsorbate_indices=[1, 2], diffusion=True)]:
        with pytest.raises(ValueError, match="defer_site_moves"):
            connect_minima(a, b, CoupledBond(), defer_site_moves=True, **settings)
    events = []
    connect_minima(
        a,
        b,
        CoupledBond(),
        defer_site_moves=True,
        adsorbate_indices=[2, 3],
        record=events.append,
        max_links=1,
    )
    assert events[0]["stage"] == "search" and events[0]["changed_bond"] is None


def test_gap_returning_to_parent_in_reverse_tries_next_method(monkeypatch):
    original = connection._launch
    saved, rows, first = [], [], []

    def launch(*args, **kwargs):
        if not first:
            first.append(original(*args, **kwargs))
            return first[0]
        if len(first) == 1:
            # Replay only the descents discovered by this very search.
            peak, traces = first[0]
            first.append(None)
            return peak, traces[::-1]
        return original(*args, **kwargs)

    monkeypatch.setattr(connection, "_launch", launch)
    result = connect_minima(
        pose(0),
        pose(3),
        Wells(),
        max_links=3,
        record=rows.append,
        save_link=lambda i, band: saved.append(i),
    )
    assert [r["pair"] for r in rows if r.get("stage") == "repeated_link"] == [2]
    assert saved == [1, 2, 3]
    assert result.status == "via_minima" and not result.gaps
    for i, band in enumerate(result.segments):
        assert band.path[0].positions[1, 0] == pytest.approx(i, abs=0.01)
        assert band.path[-1].positions[1, 0] == pytest.approx(i + 1, abs=0.01)


def test_budget_keeps_partial_links_without_a_barrier():
    saved = []
    result = connect_minima(
        pose(0),
        pose(3),
        Wells(),
        max_links=1,
        save_link=lambda pair, link: saved.append((pair, link)),
    )
    assert saved == [(1, result.segments[0])]
    assert result.status == "incomplete"
    assert result.maximum_eV is None
    assert len(result.segments) == 1 and len(result.gaps) == 2
    assert result.gaps[0][0].positions[1, 0] == 0.0
    assert result.gaps[-1][1].positions[1, 0] == 3.0


@pytest.mark.parametrize(
    "kwargs",
    [{"validate": lambda s: False}, {"same_basin": lambda a, b: False}, {"release_steps": 1}],
)
def test_no_rate_when_geometry_identity_or_descent_fails(kwargs):
    result = connect_minima(pose(0), pose(1), Wells(), **kwargs)
    assert result.status == "incomplete"
    assert result.maximum_eV is None
    assert not result.segments and len(result.gaps) == 1


def test_step_limit_can_trigger_independent_saddle_search(monkeypatch):
    original = connection.run_anchored_neb

    def stalled(*args, **kwargs):
        [leaf] = original(*args, **kwargs)
        leaf.status = "step_limit"
        leaf.climb = False
        return [leaf]

    monkeypatch.setattr(connection, "run_anchored_neb", stalled)
    rows = []
    result = connect_minima(pose(0), pose(1), Wells(), record=rows.append)
    assert result.status == "direct"
    assert [r["method"] for r in rows if r.get("stage") == "attempt"] == ["plane"]
    assert any("probe_energies" in row and row["label"] == "R" for row in rows)
    assert result.maximum_eV == pytest.approx(1.0)


def test_stationary_peak_restarts_only_the_flanks(monkeypatch):
    original = connection.run_anchored_neb

    def stalled(*args, **kwargs):
        [leaf] = original(*args, **kwargs)
        leaf.status = "step_limit"
        perturbed = pose(0.25, 0.055)
        leaf.path[1] = connection._measure(perturbed, args[1])
        return [leaf]

    monkeypatch.setattr(connection, "run_anchored_neb", stalled)
    rows = []
    result = connect_minima(pose(0), pose(1), Wells(), record=rows.append)
    assert result.status == "direct"
    assert any(r.get("stage") == "restart_flanks" for r in rows)
    assert result.segments[0].label == "R"
    assert result.segments[0].fmax <= 0.05


@pytest.mark.parametrize(("second", "probe"), [(-1.6, True), (-0.03, False)])
def test_curvature_checks_extra_strong_directions_only(second, probe):
    class Saddle(Wells):
        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            y = self.atoms.positions[1, 1]
            self.results["forces"][1, 1] = -second * y
            self.results["energy"] += (second / 2 - 1) * y**2

    calc = Saddle()
    q = connection._measure(pose(0.5), calc)
    rows = []
    verdict = connection._multiple_downhill(
        q, connection._delta(pose(0), pose(1)), calc, rows.append
    )
    assert verdict is probe
    assert ("measured" in rows[-1]) is probe


@pytest.mark.parametrize(("second", "probe"), [(-0.56, True), (-0.45, False)])
def test_one_sided_estimate_can_miss_strong_second_direction(second, probe):
    class AsymmetricSaddle(Wells):
        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            y = self.atoms.positions[1, 1]
            # The cubic term biases a forward difference by +0.12 at 0.012 Å.
            self.results["forces"][1, 1] = -second * y - 10 * y**2
            self.results["energy"] += (second / 2 - 1) * y**2 + 10 * y**3 / 3

    calc = AsymmetricSaddle()
    q = connection._measure(pose(0.5), calc)
    rows, ridges = [], []
    verdict = connection._multiple_downhill(
        q, connection._delta(pose(0), pose(1)), calc, rows.append, on_ridge=ridges.append
    )
    assert rows[-1]["estimated"][1] == pytest.approx(second + 0.12)
    assert rows[-1]["measured"][1] == pytest.approx(second)
    assert verdict is probe and bool(ridges) is probe


def test_small_transverse_ripple_does_not_veto_converged_barrier():
    class Ripple(Wells):
        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            x, y, z = self.atoms.positions[1]
            # Negative second curvature at the peak, but the extra motion
            # can lower the energy by at most 4 meV.
            rise = 0.04 - 0.004 * np.sin(20 * y) ** 2
            shape = np.sin(np.pi * x) ** 2
            self.results["energy"] = rise * shape + y**2 + z**2
            self.results["forces"][1] = [
                -np.pi * rise * np.sin(2 * np.pi * x),
                -2 * y + 0.08 * shape * np.sin(40 * y),
                -2 * z,
            ]

    rows = []
    result = connect_minima(pose(0), pose(1), Ripple(), record=rows.append)
    assert any(row.get("multiple") for row in rows)
    assert any(row.get("reason") == "no_resolved_drop" for row in rows)
    assert result.status == "direct" and result.maximum_eV == pytest.approx(0.04)
    [band] = result.segments
    assert band.climb and band.fmax <= 0.05
    assert connection._norm(band.path[band.peak].get_forces()) <= 0.05
    releases = [row for row in rows if row.get("stage") == "release"]
    assert {row["side"] for row in releases} == {0, 1}
    assert all(row["settled"] and row["physical"] <= 0.01 for row in releases)


def test_changed_bond_uses_minimum_image_and_reverses():
    a = Atoms("OO", positions=[[0, 0, 0], [6.7, 0, 0]], cell=[8, 8, 8], pbc=True)
    b = a.copy()
    b.positions[1, 0] = 4.5
    assert connection._changed_bond(a, b, [0, 1]) == (0, 1, False)
    assert connection._changed_bond(b, a, [0, 1]) == (0, 1, True)
    assert connection._changed_bond(a, b, [0]) is None


def test_endpoint_guards():
    assert connect_minima(pose(0), pose(8), Wells()).status == "indistinguishable"
    b = pose(1)
    b.positions[0, 1] = 1.0
    with pytest.raises(ValueError, match="Incompatible"):
        connect_minima(pose(0), b, Wells())
    with pytest.raises(ValueError, match="Endpoint force"):
        connect_minima(pose(0), pose(1, 0.3), Wells())
    with pytest.raises(ValueError, match="mobile"):
        connect_minima(pose(0), pose(1), Wells(), adsorbate_indices=[0])
    with pytest.raises(ValueError, match="max_links"):
        connect_minima(pose(0), pose(1), Wells(), max_links=0)


@pytest.mark.parametrize("stalled", [False, True])
def test_two_simultaneous_hops_split_into_separate_events(stalled, monkeypatch):
    class TwoHops(Wells):
        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            y = self.atoms.positions[1, 1]
            self.results["energy"] += np.sin(np.pi * y) ** 2 - y**2
            self.results["forces"][1, 1] = -np.pi * np.sin(2 * np.pi * y)

    if stalled:
        original = connection.run_anchored_neb

        def stall_first(*args, **kwargs):
            monkeypatch.setattr(connection, "run_anchored_neb", original)
            [leaf] = original(*args, **kwargs)
            leaf.status, leaf.climb = "step_limit", False
            return [leaf]

        monkeypatch.setattr(connection, "run_anchored_neb", stall_first)
    log = []
    result = connect_minima(pose(0), pose(1, 1), TwoHops(), record=log.append)
    if stalled:
        assert next(r["method"] for r in log if r.get("stage") == "attempt") == "plane"
    assert result.status == "via_minima"
    assert len(result.segments) == 2
    assert any(r.get("multiple") for r in log)
    assert any(r.get("stage") == "detour" and r["accepted"] for r in log)
    middle = result.segments[0].path[-1].positions[1, :2]
    np.testing.assert_allclose(sorted(middle), [0.0, 1.0], atol=0.01)
    assert result.maximum_eV == pytest.approx(1.0, abs=0.001)


@pytest.mark.parametrize("reverse", [False, True])
def test_downhill_requires_sampled_descent_and_records_direction(reverse):
    pair = [pose(0.5), pose(1.0)]
    if reverse:
        pair.reverse()
    result = connect_minima(*pair, Wells(), diffusion=True, adsorbate_indices=[1])
    assert result.status == "downhill" and not result.segments and not result.gaps
    assert result.downhill.from_index == int(reverse)
    assert result.maximum_eV == pytest.approx(float(reverse))
    path = result.downhill.path
    assert np.all(np.diff([x.get_potential_energy() for x in path]) < 0)
    assert (
        max(connection._norm(connection._delta(x, y)) for x, y in zip(path, path[1:])) <= 0.030001
    )
    assert path[-1].positions[1, 0] == pytest.approx(1.0, abs=0.001)


@pytest.mark.parametrize("reverse", [False, True])
def test_downhill_to_nearer_well_keeps_the_remaining_barrier(reverse):
    pair = [pose(0.5), pose(2.0)]
    if reverse:
        pair.reverse()
    result = connect_minima(*pair, Wells(), diffusion=True, adsorbate_indices=[1])
    assert result.status == "via_minima"
    assert len(result.segments) == 1 and result.downhill is not None
    assert result.local_barriers_eV[0] == pytest.approx((1.0, 1.0), abs=0.0001)
    band = result.segments[0]
    assert band.energies[band.peak] - band.energies[0] == pytest.approx(1.0, abs=0.0001)
    assert result.downhill.path[-1].positions[1, 0] == pytest.approx(1.0, abs=0.01)
    assert result.maximum_eV == pytest.approx(float(reverse), abs=0.0001)


def test_no_downhill_shortcut_for_two_stable_wells_or_vetoed_site():
    with pytest.raises(ValueError, match="requires mobile"):
        connect_minima(pose(0), pose(1), Wells(), diffusion=True)
    direct = connect_minima(pose(0), pose(1), Wells(), diffusion=True, adsorbate_indices=[1])
    assert direct.status == "direct" and direct.downhill is None
    assert direct.maximum_eV == pytest.approx(1.0)
    different = connect_minima(
        pose(0.5),
        pose(1),
        Wells(),
        diffusion=True,
        adsorbate_indices=[1],
        same_basin=lambda a, b: False,
    )
    assert different.downhill is None and different.maximum_eV is None


def test_reversed_mode_sign_does_not_lose_known_pair(monkeypatch):
    tangent = connection._tangent
    monkeypatch.setattr(connection, "_tangent", lambda s: -tangent(s))
    rows = []
    result = connect_minima(pose(0), pose(1), Wells(), record=rows.append)
    assert result.status == "direct"
    assert any(r.get("stage") == "reverse_releases" for r in rows)
    assert result.maximum_eV == pytest.approx(1.0)


def test_peak_first_still_needs_a_mesh():
    rows = []
    result = connect_minima(pose(0), pose(1), Wells(), record=rows.append, peak_first=True)
    assert result.status == "direct"
    assert result.segments[0].label == "R"
    assert [r["method"] for r in rows if r.get("stage") == "attempt"] == ["plane"]
    assert any("probe_energies" in r for r in rows)
    assert result.maximum_eV == pytest.approx(1.0)
