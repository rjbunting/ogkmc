"""Regression tests for explicit minima and per-image calculation reuse."""

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms

from ogkmc.sites.stability.anchored import BandSettings, run_anchored_neb
from ogkmc.sites.stability.neb import make_neb_band


class Wells(Calculator):
    """One minimum at each integral X, barrier 1 eV, y and z harmonic."""

    implemented_properties = ["energy", "forces"]

    def __init__(self):
        super().__init__()
        self.calls = 0

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.calls += 1
        x, y, z = self.atoms.positions[1]
        self.results = dict(
            energy=np.sin(np.pi * x) ** 2 + y**2 + z**2,
            forces=np.array([[3.0, 0.0, 0.0], [-np.pi * np.sin(2 * np.pi * x), -2 * y, -2 * z]]),
        )


def pose(x, y=0.0):
    return Atoms(
        "PdH",
        positions=[[0, 0, -2], [x, y, 0]],
        cell=[8, 8, 15],
        pbc=(True, True, False),
        constraint=FixAtoms(indices=[0]),
    )


def test_both_minima_fixed_before_coarsening():
    images = [pose(x) for x in np.linspace(0, 3, 13)]
    images[4].positions[1, 1] = 0.1
    log, saved = [], []
    results = run_anchored_neb(
        images, Wells(), BandSettings(scope="all", fmax=0.001), record=log.append, save=saved.append
    )
    assert saved[0].status == "split"
    assert [r["valley"] for r in log if r.get("accepted")] == [4, 8]
    assert len(results) == 3
    for index, leaf in enumerate(results):
        assert leaf.status == "converged" and leaf.climb
        assert leaf.energies[leaf.peak] == pytest.approx(1.0, abs=1e-5)
        assert leaf.path[0].positions[1, 0] == pytest.approx(index)
        assert leaf.path[-1].positions[1, 0] == pytest.approx(index + 1)
        for frame in leaf.path:
            np.testing.assert_array_equal(frame.positions[0], [0, 0, -2])
            np.testing.assert_allclose(frame.get_forces()[0], 0)
    for l, r in zip(results, results[1:]):
        np.testing.assert_array_equal(l.path[-1].positions, r.path[0].positions)
    assert images[4].positions[1, 1] == 0.1
    assert all(i.calc is None for i in images)


@pytest.mark.parametrize("optimizer", ["anderson", "lbfgs", "fire", "sd", "spectral"])
def test_ci_solves_off_saddle_start(optimizer):
    settings = BandSettings(
        optimizer=optimizer, alpha=15, maxstep=0.14, switch_force=0.5, fmax=0.02, steps=100
    )
    frames = [pose(0), pose(0.24, 0.05), pose(0.48, 0.1), pose(0.75, 0.01), pose(1)]
    [segment] = run_anchored_neb(frames, Wells(), settings)
    assert segment.status == "converged"
    assert segment.fmax <= settings.fmax
    np.testing.assert_allclose(segment.path[segment.peak].positions[1], [0.5, 0, 0], atol=0.012)


def test_stalled_climb_retains_best_evaluated_band_without_certifying_it():
    # The large descent step makes the middle image oscillate across the summit.
    path = [pose(x) for x in (0, 0.25, 0.47, 0.75, 1)]
    rows = []
    config = BandSettings(
        start_climbing=True,
        optimizer="sd",
        alpha=2,
        maxstep=0.16,
        steps=30,
        handoff_on_stall=True,
        stagnation_steps=3,
    )
    [band] = run_anchored_neb(path, Wells(), config, record=rows.append)
    assert band.status == "stalled" and band.climb
    assert rows[-1]["step"] < config.steps
    assert config.fmax < band.fmax < rows[-1]["fmax"]
    assert band.fmax == min(r["fmax"] for r in rows)
    assert band.peak == 2
    assert band.path[2].positions[1, 0] == pytest.approx(0.47)
    assert band.energies[2] == pytest.approx(np.sin(np.pi * 0.47) ** 2)


@pytest.mark.parametrize("method", ["sd", "spectral"])
def test_projected_descent_reuses_forces_and_respects_mask_and_step_cap(method):
    from ogkmc.sites.stability.anchored import _ProjectedDescent

    class Band:
        climb = True
        imax = 1
        positions = np.zeros((2, 3))

        def get_positions(self):
            return self.positions.copy()

        def set_positions(self, x):
            self.positions = x

    band = Band()
    opt = _ProjectedDescent(band, BandSettings(optimizer=method, alpha=10, maxstep=0.1))
    f = np.array([[[3.0, 4, 0]], [[500.0, 0, 0]]])
    opt.step(f, np.array([True, False]))
    np.testing.assert_allclose(band.positions, [[0.06, 0.08, 0], [0, 0, 0]])
    assert f[1, 0, 0] == 500.0
    f[1, 0, 0] = 0.2
    opt.step(f, np.array([False, True]))
    assert band.positions[1, 0] == pytest.approx(0.02)
    f[1, 0, 0] = 0.1
    opt.step(f, np.array([False, True]))
    expected = 0.04 if method == "spectral" else 0.03
    assert band.positions[1, 0] == pytest.approx(expected)
    band.imax = 2
    f[1, 0, 0] = 0.09
    opt.step(f, np.array([False, True]))
    assert band.positions[1, 0] == pytest.approx(expected + 0.009)


def test_valley_discovered_after_band_moves():
    # A transverse bump conceals the valley until the band relaxes.
    frames = [pose(x) for x in np.linspace(0, 2, 9)]
    frames[4].positions[1, 1] = 1.08
    for i in (3, 5):
        frames[i].positions[1, 1] = 0.77
    log = []
    segments = run_anchored_neb(
        frames,
        Wells(),
        BandSettings(scope="all", optimizer="fire", interval=1, max_gap=1.3, steps=120),
        record=log.append,
    )
    assert len(segments) == 2
    assert next(i for i, r in enumerate(log) if r.get("accepted")) > 1
    assert segments[0].path[-1].positions[1, 0] == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize("limits", [{"max_splits": 0}, {"max_checks": 0}, {"pose_tol": 1.1}])
def test_unresolved_profile_is_not_an_elementary_barrier(limits):
    [segment] = run_anchored_neb(
        [pose(x) for x in np.linspace(0, 2, 9)], Wells(), BandSettings(**limits)
    )
    assert segment.status == "unresolved_valley"


def test_periodic_crossing_and_frozen_layout():
    left, right = pose(7), pose(0)
    [seg] = run_anchored_neb([left, right], Wells(), BandSettings(interpolation="linear"))
    assert seg.status == "converged"
    assert seg.path[2].positions[1, 0] == pytest.approx(7.5)
    right.positions[0, 0] = 0.5
    with pytest.raises(ValueError, match="fixed atoms"):
        run_anchored_neb([left, right], Wells())


def test_nonstationary_endpoints_and_geometry_gap_fail_closed():
    with pytest.raises(ValueError, match="Endpoint force"):
        run_anchored_neb([pose(0, 0.3), pose(1)], Wells())
    [seg] = run_anchored_neb([pose(0), pose(1)], Wells(), BandSettings(max_gap=0.2))
    assert seg.status == "excessive_gap"


def test_serial_calculator_only_evaluates_changed_images():
    calc = Wells()
    neb, images = make_neb_band(
        pose(0),
        pose(1),
        n_images=3,
        interpolation="linear",
        spring_k=2,
        climb=False,
        calculator=calc,
        frozen_indices=[0],
        cache_images=True,
    )
    neb.get_forces()
    assert calc.calls == 5
    neb.get_forces()
    neb.climb = True
    neb.get_forces()
    assert calc.calls == 5
    images[1].positions[-1, 1] = 0.1
    neb.get_forces()
    assert calc.calls == 6
    assert images[1].get_forces()[1, 1] == pytest.approx(-0.2)


def test_retry_densifies_stretched_input_only_once():
    saved, log = [], []
    initial = [pose(0), pose(0.5), pose(1)]
    [result] = run_anchored_neb(
        initial,
        Wells(),
        BandSettings(retry=True, max_gap=0.3),
        save=saved.append,
        record=log.append,
    )
    assert [r.status for r in saved] == ["excessive_gap", "converged"]
    assert [r["images"] for r in log if "retry" in r] == [3]
    assert len(result.path) == 5
    [failed] = run_anchored_neb(initial, Wells(), BandSettings(retry=True, max_gap=0.15))
    assert failed.status == "excessive_gap"
    assert len(failed.path) == 5


def test_restart_is_explicit_and_limited_to_seed():
    with pytest.raises(ValueError, match="seed band"):
        run_anchored_neb([pose(0), pose(1)], Wells(), BandSettings(start_climbing=True))
    log = []
    segments = run_anchored_neb(
        [pose(x) for x in np.linspace(0, 2, 9)],
        Wells(),
        BandSettings(scope="all", start_climbing=True),
        record=log.append,
    )
    assert log[0]["climb"]
    assert [r["label"] for r in log if r.get("climb") is False] == ["AL", "AR"]
    assert all(s.status == "converged" for s in segments)


def test_failed_sibling_does_not_erase_success():
    # One well, followed by a two-well segment whose new split is disallowed.
    images = [pose(x) for x in np.linspace(0, 3, 13)]
    results = run_anchored_neb(images, Wells(), BandSettings(scope="all", max_splits=1, images=7))
    assert [r.status for r in results] == ["converged", "unresolved_valley"]
    assert results[1].path[-1].positions[1, 0] == 3.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"interval": 0},
        {"scope": "last"},
        {"climb_hold": 0},
        {"climb_hold": True},
        {"refine_peak": 1},
        {"keep_stationary_peak": 1},
        {"reuse_points": 1},
        {"fit_active": 1},
        {"fit_active": True, "dynamic": False},
        {"fit_active": True, "optimizer": "fire"},
        {"bond_precon": 1},
        {"active_fraction": 1},
        {"active_fraction": True},
        {"active_fraction": -0.3},
        {"active_fraction": float("nan")},
        {"active_fraction": 0.2, "dynamic": False},
        {"bond_precon": True, "optimizer": "fire"},
        {"alpha": np.nan},
        {"max_gap": False},
        {"images": True},
        {"optimizer": "unknown"},
        {"downhill_optimizer": "unknown"},
        {"retry": 1},
    ],
)
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        BandSettings(**kwargs)


def test_climbing_plateau_rechecks_finer_mesh():
    log = []
    # Exhaust the first CI stage with an off-axis trial saddle.
    frames = [pose(0), pose(0.25), pose(0.5, 0.3), pose(0.75), pose(1)]
    [seg] = run_anchored_neb(
        frames,
        Wells(),
        BandSettings(start_climbing=True, retry=True, steps=1, fmax=0.001),
        record=log.append,
    )
    assert [r["images"] for r in log if "retry" in r] == [7]
    assert len(seg.path) == 9
    assert seg.status == "step_limit"
    assert seg.path[-1].positions[1, 0] == 1


def test_probe_detects_well_between_two_coarse_peaks():
    frames = [pose(0), pose(0.5), pose(1.5), pose(2)]
    log = []
    settings = BandSettings(scope="all", verify_mesh=True, spring=0.01, start_climbing=True)
    segments = run_anchored_neb(frames, Wells(), settings, record=log.append)
    assert [row["valleys"] for row in log if "probe_energies" in row] == [[3], [], []]
    assert len(segments) == 2 and all(s.status == "converged" for s in segments)
    assert segments[0].path[-1].positions[1, 0] == pytest.approx(1.0)


def test_midpoint_checks_reuse_all_coarse_frames():
    calc = Wells()
    [segment] = run_anchored_neb(
        [pose(0), pose(1)], calc, BandSettings(verify_mesh=True, interpolation="linear")
    )
    assert segment.status == "converged"
    assert calc.calls == 9


def test_tightening_rejects_a_duplicate_on_a_soft_mode():
    class Soft(Wells):
        def calculate(self, *args, **kwargs):
            super().calculate(*args, **kwargs)
            y = self.atoms.positions[1, 1]
            self.results["energy"] -= 0.95 * y * y
            self.results["forces"][1, 1] = -0.1 * y

    # Backtracking near the start looks like a new basin at a loose cutoff.
    path = [pose(0), pose(0.5), pose(0, 0.32), pose(0.5), pose(1)]
    log = []
    [leaf] = run_anchored_neb(
        path,
        Soft(),
        BandSettings(start_climbing=True, tighten_nearby=True, steps=2),
        record=log.append,
    )
    assert any(row.get("close_check") == "relaxed" and row["after"] < 0.25 for row in log)
    assert not any(row.get("accepted") for row in log)
    assert leaf.status != "converged"
    np.testing.assert_array_equal(leaf.path[0].positions, path[0].positions)


def test_minimum_callback_cannot_modify_a_shared_endpoint():
    def capture(name, index, atoms):
        assert name == "A" and index == 4
        assert atoms.get_potential_energy() == pytest.approx(0.0)
        atoms.positions[1, 0] += 2.0

    segments = run_anchored_neb(
        [pose(x) for x in np.linspace(0, 2, 9)],
        Wells(),
        BandSettings(scope="all", tighten_nearby=True, pose_tol=0.6),
        save_minimum=capture,
    )
    assert len(segments) == 2
    assert segments[0].path[-1].positions[1, 0] == pytest.approx(1.0)


def test_reuse_peak_preserves_endpoints_and_rejects_wrong_branch():
    from ogkmc.sites.stability import seed_neb_peak

    base = [pose(0), pose(0.2), pose(0.49, 0.12), pose(0.75), pose(1)]
    seed = seed_neb_peak(base, pose(8.5))
    np.testing.assert_allclose(seed[2].positions[1], [0.5, 0, 0], atol=1.0e-12)
    assert base[2].positions[1, 1] == 0.12
    for j in (0, 1, 3, 4):
        np.testing.assert_array_equal(seed[j].positions, base[j].positions)
    assert all(frame.calc is None for frame in seed)
    with pytest.raises(ValueError, match="interior pose"):
        seed_neb_peak(base, pose(0))
    with pytest.raises(ValueError, match="interior pose"):
        seed_neb_peak(base, pose(0.5, 2))


@pytest.mark.parametrize("peak,left,right", [(2, 0, 4), (6, 4, 8), (10, 8, 12)])
def test_nearest_minima_bracket_only_the_highest_image(peak, left, right):
    path = [pose(x) for x in np.linspace(0, 3, 13)]
    path[peak].positions[1, 1] = 0.2
    saved, log = [], []
    [leaf] = run_anchored_neb(path, Wells(), record=log.append, save=saved.append)
    assert [seg.label for seg in saved] == ["A", "AP"]
    assert [row["bracket"] for row in log if "bracket" in row] == [[left, right]]
    assert [row["valley"] for row in log if "valley" in row] == [
        i for i in (left, right) if i in (4, 8)
    ]
    assert leaf.status == "converged"
    assert leaf.path[0].positions[1, 0] == pytest.approx(left / 4)
    assert leaf.path[-1].positions[1, 0] == pytest.approx(right / 4)


def test_initial_interpolation_can_lose_its_highest_peak_before_selection():
    class UnequalWells(Wells):
        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            if 1 < self.atoms.positions[1, 0] < 2:
                self.results["energy"] *= 1.04
                self.results["forces"] *= 1.04

    path = [pose(x) for x in np.linspace(0, 3, 13)]
    path[2].positions[1, 1] = 0.4  # Initially higher only because of transverse strain.
    log = []
    [leaf] = run_anchored_neb(
        path,
        UnequalWells(),
        BandSettings(relax_before_split=True, climb_hold=2, interval=5),
        record=log.append,
    )
    assert log[0]["peak"] == 2
    [selection] = [row for row in log if "bracket" in row]
    assert selection["peak"] == 6
    assert selection["bracket"] == [4, 8]
    assert leaf.status == "converged" and leaf.climb
    assert leaf.energies[leaf.peak] == pytest.approx(1.04)


def test_local_refinement_reuses_points_and_requires_fresh_hold():
    calc, log = Wells(), []
    settings = BandSettings(interpolation="linear", refine_peak=True, climb_hold=2)
    [leaf] = run_anchored_neb([pose(0), pose(1)], calc, settings, record=log.append)
    assert calc.calls == 7
    assert [row["phase"] for row in log if "phase" in row] == [
        "ordinary",
        "ordinary",
        "focus",
        "focus",
        "climb",
    ]
    assert [row["streak"] for row in log if "phase" in row] == [1, 2, 1, 2, 1]
    assert leaf.springs == [3, 6, 6, 6, 6, 3]
    assert leaf.status == "converged" and leaf.peak == 3
    np.testing.assert_allclose(
        [im.positions[1, 0] for im in leaf.path], [0, 0.25, 0.375, 0.5, 0.625, 0.75, 1]
    )


def test_switch_window_resets_on_peak_change(monkeypatch):
    from ogkmc.sites.stability import anchored

    class MovePeak:
        def __init__(self, neb, settings):
            self.neb = neb

        def step(self):
            a = self.neb.images
            for i, x in enumerate([0.16, 0.33, 0.51], 1):
                a[i].positions[1, 0] = x

    monkeypatch.setattr(anchored, "_optimizer", MovePeak)
    log = []
    run_anchored_neb(
        [pose(x) for x in [0, 0.25, 0.48, 0.74, 1]],
        Wells(),
        BandSettings(steps=3, climb_hold=2, switch_force=1.2, dynamic=False),
        record=log.append,
    )
    assert [(row["peak"], row["streak"]) for row in log if row.get("phase") == "ordinary"] == [
        (2, 1),
        (3, 1),
        (3, 2),
    ]
    assert log[3]["phase"] == "climb"


def test_midpoint_split_selects_new_peak_and_one_leaf():
    frames = [pose(0), pose(0.5), pose(1.5), pose(2)]
    log = []
    [leaf] = run_anchored_neb(
        frames,
        Wells(),
        BandSettings(verify_mesh=True, spring=0.01, start_climbing=True),
        record=log.append,
    )
    assert leaf.status == "converged" and leaf.label == "AP"
    assert [r["bracket"] for r in log if "bracket" in r] == [[0, 3]]
    assert leaf.path[-1].positions[1, 0] == pytest.approx(1.0)


def test_stationary_parent_seed_kept_with_fresh_force_check():
    # Corrections from the relaxed minimum shift the uniform arc-length grid.
    frames = [pose(x) for x in np.linspace(0, 2, 9)]
    frames[3].positions[1, 1] = 0.13
    frames[6].positions[1, 0] = 1.45
    log = []
    [leaf] = run_anchored_neb(
        frames,
        Wells(),
        BandSettings(keep_stationary_peak=True, start_climbing=True, climb_hold=2),
        record=log.append,
    )
    assert [row["retained"] for row in log if "retained" in row] == [2]
    before = [row for row in log if row.get("phase") == "ordinary"]
    assert len(before) >= 2 and all(row["stationary"] == 2 for row in before)
    assert leaf.status == "converged" and leaf.fmax <= 0.05
    assert leaf.path[leaf.peak].positions[1, 0] == pytest.approx(0.5)


def test_delayed_ci_does_not_bypass_ordinary_step_limit():
    log = []
    [leaf] = run_anchored_neb(
        [pose(0), pose(1)], Wells(), BandSettings(climb_hold=3, steps=1), record=log.append
    )
    assert leaf.status == "step_limit" and not leaf.climb
    assert not any(row.get("climb") for row in log)


@pytest.mark.parametrize("limits", [{"max_checks": 1}, {"max_splits": 1}])
def test_partial_bracket_cannot_be_coarsened(limits):
    path = [pose(x) for x in np.linspace(0, 3, 13)]
    path[6].positions[1, 1] = 0.2
    [leaf] = run_anchored_neb(path, Wells(), BandSettings(**limits))
    assert leaf.status == "incomplete_bracket" and leaf.label == "A"


def test_delayed_retry_rechecks_doubled_mesh_before_climbing():
    log = []
    frames = [pose(0), pose(0.25), pose(0.5, 0.3), pose(0.75), pose(1)]
    run_anchored_neb(
        frames,
        Wells(),
        BandSettings(start_climbing=True, retry=True, climb_hold=2, steps=1, fmax=0.001),
        record=log.append,
    )
    i = next(i for i, row in enumerate(log) if "retry" in row)
    assert log[i]["images"] == 7
    assert not log[i + 1]["climb"]
    assert log[i + 1]["streak"] <= 1


def test_held_spring_does_not_reduce_the_mobile_step():
    from ogkmc.sites.stability.anchored import _Anderson

    class ModelBand:
        climb = False
        images = [None] * 5

        def __init__(self):
            self.positions = np.zeros((3, 3))

        def get_forces(self):
            return np.array([[0.25, 0, 0], [100.0, 0, 0], [-0.25, 0, 0]])

        def get_positions(self):
            return self.positions

        def set_positions(self, positions):
            self.positions = positions

    band = ModelBand()
    opt = _Anderson(band, BandSettings(alpha=10, maxstep=0.1))
    opt.step(held=2)
    np.testing.assert_allclose(band.positions[:, 0], [0.025, 0, -0.025])
    opt.step()
    assert len(opt.history) == 1
    assert band.positions[1, 0] == pytest.approx(0.1)


def test_focus_exposes_a_hidden_valley_before_first_climb():
    # Two nearly equal peaks appear as one broad maximum on the input band.
    frames = [pose(0), pose(0.5), pose(1.49), pose(2)]
    log = []
    [leaf] = run_anchored_neb(
        frames, Wells(), BandSettings(spring=0.01, refine_peak=True), record=log.append
    )
    assert leaf.label == "AP" and leaf.status == "converged"
    assert [r["bracket"] for r in log if "bracket" in r] == [[0, 3]]
    assert not any(r.get("climb") and r["label"] == "A" for r in log)
    assert [r["label"] for r in log if "insert_around" in r] == ["A", "AP"]


def test_nearly_degenerate_pins_rechecked_on_very_soft_mode():
    class Rotation(Wells):
        def calculate(self, *args, **kwargs):
            super().calculate(*args, **kwargs)
            y = self.atoms.positions[1, 1]
            self.results["energy"] -= 0.991 * y * y
            self.results["forces"][1, 1] = -0.018 * y

    path = [pose(0), pose(0.5), pose(0, 0.32), pose(0.5), pose(1)]
    log = []
    [leaf] = run_anchored_neb(
        path,
        Rotation(),
        BandSettings(start_climbing=True, tighten_nearby=True, steps=2),
        record=log.append,
    )
    check = next(r for r in log if r.get("close_check") == "strict")
    assert check["before"] > 0.25 and check["after"] < 0.25
    assert not any(r.get("accepted") for r in log)
    np.testing.assert_array_equal(leaf.path[0].positions, path[0].positions)


def test_bond_damping_uses_mic_and_preserves_transverse_steps():
    from ogkmc.sites.stability.anchored import _bond_step

    atoms = Atoms("OH", positions=[[0, 0, 0], [7, 0, 0]], cell=[8, 8, 8], pbc=True)
    step = np.array([[1.0, 1.0, 0.0], [-1.0, 2.0, 0.0]])
    _bond_step(atoms, step, 0.1)
    assert 0 < step[0, 0] < 0.3
    assert step[0, 0] == pytest.approx(-step[1, 0])
    np.testing.assert_array_equal(step[:, 1], [1.0, 2.0])
    translation = np.ones_like(step)
    _bond_step(atoms, translation, 0.1)
    np.testing.assert_array_equal(translation, 1.0)
    atoms.set_constraint(FixAtoms(indices=[0]))
    step = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 0.0]])
    _bond_step(atoms, step, 0.1)
    np.testing.assert_array_equal(step[0], 0.0)
    assert 0 < step[1, 0] < 1 and step[1, 1] == 2.0


@pytest.mark.parametrize("method", ["sd", "spectral"])
def test_projected_descent_can_damp_short_bonds(method):
    from ase.mep import NEB
    from ogkmc.sites.stability.anchored import _ProjectedDescent

    oh = Atoms("OH", positions=[[0, 0, 0], [1, 0, 0]])
    band = NEB([oh.copy() for _ in range(3)], method="improvedtangent")
    settings = BandSettings(optimizer=method, alpha=10, maxstep=0.2, bond_precon=True)
    opt = _ProjectedDescent(band, settings)
    opt.step(np.array([[[1.0, 0.5, 0], [-1.0, 0.5, 0]]]), np.array([True]))
    delta = band.images[1].positions - oh.positions
    assert 0 < delta[0, 0] < 0.03
    assert delta[1, 0] == pytest.approx(-delta[0, 0])
    np.testing.assert_allclose(delta[:, 1], 0.05)


def test_paused_image_can_reactivate_when_neighbors_move():
    path = [pose(0), pose(0.25), pose(0.5, 0.1), pose(0.75), pose(1)]
    calc, log = Wells(), []
    [leaf] = run_anchored_neb(
        path, calc, BandSettings.fast(), record=lambda r: log.append(dict(r, calls=calc.calls))
    )
    steps = [r for r in log if "active" in r]
    assert leaf.status == "converged" and leaf.fmax <= 0.05
    assert steps[0]["active"] == [True, False, True]
    assert steps[1]["active"] == [True, True, True]
    assert steps[1]["calls"] - steps[0]["calls"] == 2
    assert max(steps[-1]["residuals"]) <= 0.05
    assert steps[-1]["physical"] <= 0.05


def test_in_run_reuse_drops_external_points_and_keeps_raw_forces():
    from ase.calculators.singlepoint import SinglePointCalculator

    path = [pose(x) for x in np.linspace(0, 2, 9)]
    for im in path:
        im.calc = SinglePointCalculator(im, energy=123.0, forces=np.zeros((2, 3)))
    counts = []
    for enabled in [False, True]:
        calc = Wells()
        log = []
        [leaf] = run_anchored_neb(
            path,
            calc,
            BandSettings(keep_stationary_peak=True, reuse_points=enabled),
            record=log.append,
        )
        counts.append(calc.calls)
        assert leaf.status == "converged" and leaf.energies[leaf.peak] == pytest.approx(1.0)
        assert next(r["retained"] for r in log if "retained" in r) == 2
        assert leaf.path[2].get_forces(apply_constraint=False)[0, 0] == 3.0
        np.testing.assert_array_equal(leaf.path[2].get_forces()[0], 0.0)
    assert counts[1] < counts[0] and counts[1] >= len(path)
    assert all(im.get_potential_energy() == 123.0 for im in path)


def test_palladium_recipe_from_geometry_reproduces_all_inputs():
    import json
    from pathlib import Path
    from ase.io import read
    from example.pd111_ooh_neb.guide import prepare

    root = Path(__file__).resolve().parents[1] / "example" / "pd111_ooh_neb"
    initial = json.loads((root / "peak.json").read_text())
    jobs = json.loads((root / "fast.json").read_text())
    guided = []
    for job in jobs.values():
        original = initial[job["reference"]]
        source = read(root / "inputs" / (original["input"] + ".extxyz"), ":")
        expected = read(root / "inputs" / (job["input"] + ".extxyz"), ":")
        band, settings = prepare(
            source, start_climbing=original["settings"].get("start_climbing", False)
        )
        assert settings == BandSettings(**job["settings"])
        assert len(band) == len(expected)
        for frame, saved in zip(band, expected):
            np.testing.assert_allclose(frame.positions, saved.positions, atol=2e-6, rtol=0)
        for end in [0, -1]:
            np.testing.assert_array_equal(band[end].positions, source[end].positions)
        if len(source) != len(band):
            guided.append(job["reference"])
            lengths = [m.get_distance(-3, -2, mic=True) for m in band]
            np.testing.assert_allclose(lengths[:5], np.linspace(lengths[0], lengths[-1], 5))
            backward, _ = prepare(source[::-1])
            for left, right in zip(band, reversed(backward)):
                np.testing.assert_allclose(left.positions, right.positions)
            assert prepare(band)[0] is band
    assert guided == ["ooh_other"]


def test_fit_active_skips_frozen_residual_and_resets_history():
    from ogkmc.sites.stability.anchored import _Anderson

    class Band:
        climb = False
        images = [None] * 5
        positions = np.zeros((3, 3))

        def get_positions(self):
            return self.positions

        def set_positions(self, p):
            self.positions = p

        def get_forces(self):
            return np.array([[2.0, 0, 0], [0.2, 0, 0], [0.2, 0, 0]])

    band = Band()
    opt = _Anderson(band, BandSettings(alpha=10.0, maxstep=0.04, fit_active=True))
    opt.step(active=np.array([False, True, True]))
    np.testing.assert_allclose(band.positions[:, 0], [0.0, 0.02, 0.02])
    opt.step(active=np.array([True, True, False]))
    assert len(opt.history) == 1
    np.testing.assert_allclose(band.positions[:, 0], [0.04, 0.024, 0.02])


def test_supplied_hop_uses_conservative_ci_without_moving_seed():
    from example.pd111_ooh_neb.guide import prepare

    path = [pose(0), pose(0.25, 0.2), pose(0.5, 0.2), pose(0.75, 0.1), pose(1)]
    initial, opts = prepare(path)
    assert initial is path
    assert opts == BandSettings(steps=45, retry=True, verify_mesh=True)
    assert prepare(path, start_climbing=True)[1].start_climbing
    assert prepare([path[0], path[-1]])[1] == BandSettings.fast()


def test_template_keeps_target_mapping_and_rejects_mismatched_sites():
    from pathlib import Path
    from ase.io import read
    from example.pd111_ooh_neb.template import transfer
    from example.pd111_ooh_neb.guide import approach_variant

    root = Path(__file__).resolve().parents[1] / "example" / "pd111_ooh_neb" / "inputs"

    def frames(name):
        return read(root / (name + ".extxyz"), ":")

    a, b = frames("ooh_other")
    clean = frames("bare_seed")
    band = transfer(a, b, clean)
    expected = frames("rigid_ooh_other")
    assert len(expected) == len(band)
    for x, y in zip(band, expected):
        assert np.array_equal(x.numbers, a.numbers)
        np.testing.assert_allclose(x.positions, y.positions, atol=2e-6, rtol=0)
    assert all(0.98 < m.get_distance(-1, -2, mic=True) < 1.0 for m in band[6:])
    dense = transfer(a, b, clean, entry=4)
    assert len(dense) == len(band) + 2
    for x, y in zip(dense, frames("rigid_dense_ooh_other")):
        np.testing.assert_allclose(x.positions, y.positions, atol=2e-6, rtol=0)
    for path in [band, approach_variant(frames("side_ooh_other"), precursor=3.9)]:
        for i, source in [(0, a), (-1, b)]:
            np.testing.assert_array_equal(path[i].positions, source.positions)
        for frame in path:
            fix = a.constraints[0].index
            np.testing.assert_array_equal(frame.positions[fix], a.positions[fix])
    with pytest.raises(ValueError, match="dimensions"):
        transfer(a, b, clean, landing=len(clean) - 1)
    with pytest.raises(ValueError, match="bent OOH"):
        transfer(a, b, clean, landing=0)
    b.positions[-1, 2] += 1.5
    with pytest.raises(ValueError, match="No matching translation"):
        transfer(a, b, clean)


def test_local_recovery_rechecks_the_whole_band_and_never_moves_endpoints():
    # A very short, deliberately slow climbing stage leaves transverse
    # force on one image. A local step fixes it without changing the mesh.
    path = [pose(0), pose(0.5, 0.05), pose(1)]
    calc, saved, log = Wells(), [], []
    config = BandSettings(
        alpha=1e6, steps=1, start_climbing=True, peak_recovery=True, verify_mesh=True
    )
    [leaf] = run_anchored_neb(path, calc, config, record=log.append, save=saved.append)
    seed, result = saved
    assert seed.status == "step_limit" and seed.fmax > config.fmax
    assert result is leaf and leaf.status == "converged"
    assert leaf.fmax <= config.fmax and leaf.climb
    assert [r["missed"] for r in log if "peak_restart" in r] == [False]
    assert [r["local_step"] for r in log if "local_step" in r] == [0, 1]
    assert [r["phase"] for r in log if "phase" in r][-2:] == ["ordinary", "climb"]
    assert log[-1]["valleys"] == [] and len(log[-1]["probe_energies"]) == 5
    assert calc.calls == 9  # 3 initial, 1 CI, 2 probes, 1 local, 2 final probes
    for j in (0, -1):
        np.testing.assert_array_equal(path[j].positions, leaf.path[j].positions)
    assert path[1].positions[1, 1] == 0.05
    assert seed.path[1].positions[1, 1] > leaf.path[1].positions[1, 1]
    assert leaf.path[1].get_forces(apply_constraint=False)[0, 0] == 3.0


@pytest.mark.parametrize("x, interval", [(0.25, 1), (0.75, 0)])
def test_local_recovery_refines_only_the_interval_hiding_a_peak(x, interval):
    class Shallow(Wells):
        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results["energy"] *= 0.04
            self.results["forces"] *= 0.04

    log = []
    opts = BandSettings(
        alpha=1e6,
        steps=1,
        prominence=0.01,
        start_climbing=True,
        peak_recovery=True,
        verify_mesh=True,
        reuse_points=True,
    )
    [result] = run_anchored_neb([pose(0), pose(x), pose(1)], Shallow(), opts, record=log.append)
    assert [r["missed"] for r in log if "peak_restart" in r] == [True]
    assert [r["refine_interval"] for r in log if "refine_interval" in r] == [interval]
    assert not any("local_step" in r for r in log)
    springs = [opts.spring] * 2
    springs[interval : interval + 1] = [3 * opts.spring] * 3
    assert result.springs == springs
    assert len(result.path) == 5
    assert next(r for r in log if len(r.get("residuals", [])) == 3)["phase"] == "ordinary"


def test_peak_recovery_is_bounded_and_never_passes_on_a_local_force_alone():
    from dataclasses import replace

    log = []
    config = replace(BandSettings.robust(start_climbing=True), alpha=1e6, steps=1, maxstep=1e-4)
    [leaf] = run_anchored_neb(
        [pose(0), pose(0.5, 0.05), pose(1)], Wells(), config, record=log.append
    )
    assert leaf.status == "step_limit" and leaf.fmax > config.fmax
    assert sum("retry" in r for r in log) == sum("peak_restart" in r for r in log) == 1
    assert not any("probe_energies" in r for r in log)
    with pytest.raises(ValueError, match="verify_mesh"):
        replace(config, verify_mesh=False)


def test_shared_policy_uses_no_reaction_or_case_overrides():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "example" / "pd111_ooh_neb"
    inputs = {
        **json.loads((root / "fast.json").read_text()),
        **json.loads((root / "unseen.json").read_text()),
    }
    jobs = json.loads((root / "rescue.json").read_text())
    assert len(jobs) == len(inputs) == 12
    assert {job["baseline"] for job in jobs.values()} == set(inputs)
    for job in jobs.values():
        prior = inputs[job["baseline"]]
        assert job["input"] == prior["input"]
        assert job["budget"] == prior["budget"] == 280
        restart = prior["settings"].get("start_climbing", False)
        assert BandSettings(**job["settings"]) == BandSettings.robust(start_climbing=restart)


def test_recovery_keeps_both_higher_shoulders_and_splits_the_exposed_valley():
    class LowWells(Wells):
        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results["energy"] *= 0.04
            self.results["forces"] *= 0.04

    # The apparent crest at x=1.1 masks the minimum at 1. Both probes
    # must survive until the valley has been independently relaxed.
    log, saved = [], []
    opts = BandSettings(
        alpha=1e6,
        steps=1,
        start_climbing=True,
        peak_recovery=True,
        verify_mesh=True,
        reuse_points=True,
    )
    run_anchored_neb(
        [pose(0), pose(1.1), pose(2)], LowWells(), opts, record=log.append, save=saved.append
    )
    assert [r["refine_both"] for r in log if "refine_both" in r] == [1]
    parent = next(r for r in saved if r.label == "A")
    assert parent.status == "split" and parent.springs == [6.0] * 4
    assert [r["valley"] for r in log if r.get("accepted")] == [2]
    assert [r["bracket"] for r in log if "bracket" in r] in ([[0, 2]], [[2, 4]])


class TiltedWells(Wells):
    """Move the summit off center so that the climbing image stretches a spring."""

    def __init__(self, summit=0.685):
        super().__init__()
        self.summit = summit

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x = self.atoms.positions[1, 0]
        s = self.summit
        self.results["energy"] = 40 * (x**4 / 4 - (1 + s) * x**3 / 3 + s * x**2 / 2)
        self.results["forces"][1, 0] = -40 * x * (x - 1) * (x - s)


@pytest.mark.parametrize(
    "stage,extra",
    [
        ("initial", {}),
        ("retry", dict(steps=1, retry=True, refine_on_retry=False, continuation_steps=200)),
        ("continuation", dict(steps=1, continuation_steps=200)),
        ("resume", dict(steps=1, start_climbing=True, continuation_steps=200)),
    ],
)
def test_moving_peak_stretches_only_one_interval_and_rechecks_before_climbing(stage, extra):
    resume = stage == "resume"
    ends = [pose(x) for x in np.linspace(0, 1, 5)] if resume else [pose(0), pose(1)]
    opts = dict(
        images=3,
        max_gap=0.28,
        climb_hold=2,
        interpolation="linear",
        reuse_points=True,
        verify_mesh=True,
        fmax=0.005,
        **extra,
    )
    [coarse] = run_anchored_neb(
        ends, TiltedWells(), BandSettings(**opts), resume_after_limit=resume
    )
    assert coarse.status == "excessive_gap"
    events = []
    [band] = run_anchored_neb(
        ends, TiltedWells(), BandSettings(**opts, repair_climb_gap=True), record=events.append,
        resume_after_limit=resume,
    )
    [i] = [i for i, row in enumerate(events) if row.get("stage") == "repair_climb_gap"]
    assert any("retry" in row for row in events[:i]) is (stage == "retry")
    assert any("continuation" in row for row in events[:i]) is (stage in {"continuation", "resume"})
    assert events[i]["intervals"] == [3]
    assert events[i + 1]["phase"] == "ordinary"
    assert band.springs == [3, 3, 3, 6, 6]
    assert band.climb and band.status == "converged" and band.fmax <= opts["fmax"]
    assert band.path[band.peak].positions[1, 0] == pytest.approx(0.685, abs=0.001)
    assert max(np.diff([im.positions[1, 0] for im in band.path])) <= opts["max_gap"]
    assert all(im.calc is None for im in ends)
    for j in (0, -1):
        np.testing.assert_array_equal(band.path[j].positions, ends[j].positions)


def test_gap_repair_is_spent_once_across_retry_and_fire():
    settings = BandSettings(
        steps=1, retry=True, refine_on_retry=False, continuation_steps=70,
        max_gap=0.254, climb_hold=2, interpolation="linear", fmax=0.003,
        repair_climb_gap=True, reuse_points=True, verify_mesh=True,
    )
    rows = []
    [leaf] = run_anchored_neb(
        [pose(0), pose(1)], TiltedWells(summit=0.78), settings, record=rows.append
    )
    [repair] = [i for i, row in enumerate(rows) if row.get("stage") == "repair_climb_gap"]
    retry = next(i for i, row in enumerate(rows) if "retry" in row)
    continuation = next(i for i, row in enumerate(rows) if "continuation" in row)
    assert repair < retry < continuation
    assert rows[-1]["phase"] == "climb" and rows[-1]["gap"] > settings.max_gap
    assert leaf.status == "excessive_gap"
    assert leaf.failed_gap[1] == rows[-1]["gap"]
    # The saved best band still fits the limit. The diagnostic must describe
    # the later rejected step, even after rolling back to a different band.
    assert max(np.diff([im.positions[1, 0] for im in leaf.path])) <= settings.max_gap


def test_late_gap_repair_cannot_renew_the_continuation_step_budget():
    settings = BandSettings(
        steps=1, continuation_steps=3, max_gap=0.28, climb_hold=2,
        interpolation="linear", fmax=0.005, repair_climb_gap=True,
    )
    rows = []
    [leaf] = run_anchored_neb([pose(0), pose(1)], TiltedWells(), settings, record=rows.append)
    repair = next(i for i, row in enumerate(rows) if row.get("stage") == "repair_climb_gap")
    assert rows[repair - 1]["step"] == 2
    assert max(row["step"] for row in rows[repair + 1:] if "step" in row) <= 1
    assert leaf.status == "step_limit"


def test_initial_springs_for_nonuniform_restarts():
    path = [pose(x) for x in (0, 0.25, 0.5, 0.625, 0.75, 1)]
    cfg = BandSettings.robust(start_climbing=True)
    springs = [3.0, 3.0, 6.0, 6.0, 3.0]
    [leaf] = run_anchored_neb(path, Wells(), cfg, initial_springs=springs)
    assert leaf.status == "converged" and leaf.fmax < 1e-8
    assert leaf.springs == springs
    for bad in ([], [3] * 6, [0] * 5, [np.nan] * 5, [True] * 5):
        with pytest.raises(ValueError, match="positive spring"):
            run_anchored_neb(path, Wells(), cfg, initial_springs=bad)


def stretched_wells(**overrides):
    # The coarse path looks monotone either side of the peak at x=1.5.
    # Releasing its two neighbors reveals minima at 1 and 2.
    from dataclasses import replace

    config = replace(
        BandSettings.adaptive(start_climbing=True),
        alpha=1e5,
        max_gap=0.88,
        interval=1,
        interpolation="linear",
    )
    path = [pose(x) for x in (0, 0.75, 1.493, 2.25, 3)]
    log = []
    [leaf] = run_anchored_neb(path, Wells(), replace(config, **overrides), record=log.append)
    assert all(i.calc is None for i in path)
    assert [i.positions[1, 0] for i in path] == [0, 0.75, 1.493, 2.25, 3]
    return leaf, log


@pytest.mark.parametrize(
    "i, left, k, right, expected, springs",
    [
        (3, 2.8, 6, 6, [2.8, 3, 4, 5, 6], [3, 4, 5, 6]),
        (0, 0, 3, 3.2, [0, 1, 2, 3, 3.2], [1, 2, 3, 4]),
        (2, 1.7, 4, 4.2, [1.7, 2, 3, 4, 4.2], [2, 3, 4, 5]),
        (2, 2, 4, 4, [2, 3, 4], [3, 4]),
    ],
)
def test_confirmed_band_trims_outside_images_and_preserves_flank_samples(
    i, left, k, right, expected, springs
):
    from ogkmc.sites.stability.anchored import Segment, _confirmed_band

    path = [pose(x) for x in range(7)]
    parent = Segment("A", "split", path, 0.04, (i + k) // 2, True, [1, 2, 3, 4, 5, 6])
    retained, stiffness = _confirmed_band(parent, (i, pose(left)), (k, pose(right)))
    assert [im.positions[1, 0] for im in retained] == expected
    assert stiffness == springs and len(stiffness) == len(retained) - 1
    assert any(im is path[parent.peak] for im in retained[1:-1])
    assert len(parent.path) == 7


def test_early_flanks_resolve_hidden_minima_and_recheck_the_new_band():
    leaf, log = stretched_wells()
    assert leaf.status == "converged" and leaf.climb
    assert [r["bracket"] for r in log if "bracket" in r] == [[1, 3]]
    assert not any("valley" in r for r in log)
    assert [(r["phase_check"], r["accepted"], r["matched"]) for r in log if "flank" in r] == [
        ("early", True, False),
        ("early", True, False),
        ("confirm", False, True),
        ("confirm", False, True),
    ]
    assert [r["phase"] for r in log if r["label"] == "AP" and "step" in r] == ["ordinary", "climb"]
    assert sum("probe_energies" in r for r in log) == 1
    np.testing.assert_allclose([leaf.path[i].positions[1, 0] for i in (0, -1)], [1, 2], atol=0.002)


def test_early_flanks_require_both_releases_for_confirmation():
    leaf, log = stretched_wells(max_checks=3)
    assert leaf.status == "unresolved_flanks" and leaf.fmax <= 0.05
    assert sum("flank" in r for r in log) == 2
    assert sum(r.get("accepted", False) for r in log) == 2


def test_no_partial_early_split_or_extra_checks_for_narrow_band():
    for controls in (dict(max_splits=1), dict(max_checks=1), dict(max_gap=1.3)):
        _, log = stretched_wells(**controls)
        # The mandatory midpoint screen may still reveal ordinary valleys.
        assert not any(r.get("accepted") for r in log if "flank" in r)
        assert not any("anchor_source" in r for r in log)
        if "max_splits" not in controls:
            assert not any("flank" in r for r in log)


def test_adaptive_controls_require_highest_segment_and_mesh_check():
    with pytest.raises(ValueError, match="early_minima"):
        BandSettings(early_minima=True)
    with pytest.raises(ValueError, match="early_minima"):
        BandSettings(early_minima=True, verify_mesh=True, scope="all")
    with pytest.raises(ValueError, match="boolean"):
        BandSettings(early_minima=1, verify_mesh=True)


def test_opposing_slopes_at_ci_entry_trigger_even_on_stationary_band():
    from dataclasses import replace

    # The coarse CI force vanishes exactly. Both neighbors nonetheless
    # point downhill toward the crest and hide two intermediate minima.
    path = [pose(x) for x in np.linspace(0, 3, 5)]
    settings = replace(BandSettings.adaptive(), max_gap=0.88, interpolation="linear")
    log = []
    [leaf] = run_anchored_neb(path, Wells(), settings, record=log.append)
    assert leaf.status == "converged" and leaf.label == "AP"
    assert [r["bracket"] for r in log if "bracket" in r] == [[1, 3]]
    first = next(i for i, r in enumerate(log) if "flank" in r)
    assert log[first - 1]["phase"] == "climb" and log[first - 1]["step"] == 0
    assert log[first - 1]["fmax"] < 1e-10
    assert not any("probe_energies" in r and r["label"] == "A" for r in log)


def test_wide_but_monotone_interval_skips_independent_relaxations():
    from dataclasses import replace

    path = [pose(x) for x in np.linspace(0, 1, 5)]
    settings = replace(BandSettings.adaptive(), max_gap=0.4)
    calc = Wells()
    log = []
    [leaf] = run_anchored_neb(path, calc, settings, record=log.append)
    assert leaf.status == "converged" and leaf.label == "A"
    assert not any("flank" in r for r in log)
    assert calc.calls == 9  # five initial points plus four mesh midpoints


def test_uphill_stationary_release_restarts_from_the_same_flank(monkeypatch):
    from ogkmc.sites.stability import anchored

    original = anchored.LBFGS.run
    seeds = []

    def uphill_once(self, *args, **kwargs):
        if not seeds:
            seeds.append(self.atoms.positions.copy())
            # A saddle is also stationary, but it lies above the seed.
            self.atoms.positions[1, 0] = 0.5
            self.nsteps = 7
            return True
        return original(self, *args, **kwargs)

    fire = anchored.FIRE.run

    def limited_retry(self, *args, **kwargs):
        np.testing.assert_array_equal(self.atoms.positions, seeds[0])
        assert kwargs["steps"] == 53
        return fire(self, *args, **kwargs)

    monkeypatch.setattr(anchored.LBFGS, "run", uphill_once)
    monkeypatch.setattr(anchored.FIRE, "run", limited_retry)
    leaf, log = stretched_wells()
    [retry] = [r for r in log if "uphill_steps" in r]
    assert retry["uphill_steps"] == 7 and retry["relax_steps"] <= 60
    assert retry["accepted"] and retry["energy"] < 0.001
    assert leaf.status == "converged"


def test_efficient_preset_charges_only_moved_flank_poses():
    from dataclasses import replace

    class LoggedWells(Wells):
        implemented_properties = ["energy", "forces", "free_energy"]

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results["free_energy"] = self.results["energy"]

    cfg = replace(BandSettings.efficient(), max_gap=0.88, interpolation="linear")
    assert BandSettings.efficient() == replace(BandSettings.adaptive(), efficient_minima=True)
    calc = LoggedWells()
    log = []
    frames = [pose(x) for x in np.linspace(0, 3, 5)]
    [leaf] = run_anchored_neb(
        frames, calc, cfg, record=lambda e: log.append(dict(e, calls=calc.calls))
    )
    assert leaf.status == "converged"
    assert all(a.calc is None for a in frames)
    assert [e["phase_check"] for e in log if "flank" in e] == [
        "early",
        "early",
        "confirm",
        "confirm",
    ]
    for i, e in enumerate(log):
        if e.get("side") == -1:
            assert log[i + 1]["side"] == 1
            assert (
                log[i + 1]["calls"] - log[i - 1]["calls"]
                == e["relax_steps"] + log[i + 1]["relax_steps"]
            )
            assert e["fmax"] <= 0.04 and log[i + 1]["fmax"] <= 0.04
    assert all(e["matched"] for e in log if e.get("phase_check") == "confirm")
    assert np.max(np.abs([a.get_forces()[0] for a in leaf.path])) == 0


def test_preconditioned_release_respects_step_budget_and_force_threshold():
    from ogkmc.sites.stability.anchored import _relax_flank

    a = pose(0.2, 0.2)
    a.calc = Wells()
    origin = a.positions.copy()
    assert _relax_flank(a, 0.04, 0) == (False, 0)
    assert _relax_flank(a, 0.04, 1) == (False, 1)
    np.testing.assert_array_equal(origin[0], a.positions[0])
    assert np.linalg.norm(a.positions[1] - origin[1]) <= 0.180000001
    done, steps = _relax_flank(a, 0.04, 59)
    assert done and steps <= 59
    assert np.linalg.norm(a.get_forces()[1]) <= 0.04
    assert _relax_flank(a, 0.04, 0) == (True, 0)
    with pytest.raises(ValueError, match="boolean"):
        BandSettings(efficient_minima=1)


def test_efficient_does_not_skip_endpoint_confirmation():
    leaf, log = stretched_wells(efficient_minima=True, max_checks=3)
    assert leaf.status == "unresolved_flanks"
    assert sum("flank" in event for event in log) == 2


def test_efficient_rejects_nonfinite_flank_force():
    from ogkmc.sites.stability.anchored import _relax_flank

    class Invalid(Wells):
        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results["forces"][1, 0] = np.nan

    a = pose(0.1)
    a.calc = Invalid()
    with pytest.raises(ValueError, match="Nonfinite flank force"):
        _relax_flank(a, 0.04, 2)


def test_curvature_is_private_to_one_side_and_one_search(monkeypatch):
    from ogkmc.sites.stability import anchored

    received = []
    original = anchored._relax_flank

    def trace(image, target, limit, **kwargs):
        pairs = kwargs["history"]
        received.append((pairs, len(pairs), image.positions[1, 0]))
        return original(image, target, limit, **kwargs)

    monkeypatch.setattr(anchored, "_relax_flank", trace)
    for _ in range(2):
        leaf, log = stretched_wells(efficient_minima=True, reuse_curvature=True)
        assert leaf.status == "converged"
        assert all(r["matched"] for r in log if r.get("phase_check") == "confirm")
        left, right, left_check, right_check = received[-4:]
        assert left[1] == right[1] == 0
        assert left[0] is not right[0]
        assert left[0] is left_check[0] and right[0] is right_check[0]
        assert 0 < min(left_check[1], right_check[1]) <= 16
        assert left_check[2] == pytest.approx(leaf.path[leaf.peak - 1].positions[1, 0])
        assert right_check[2] == pytest.approx(leaf.path[leaf.peak + 1].positions[1, 0])
    assert len(received) == 8
    assert all(a[0] is not b[0] for a in received[:4] for b in received[4:])


def test_curvature_transfer_requires_both_release_checks():
    with pytest.raises(ValueError, match="reuse_curvature"):
        BandSettings(reuse_curvature=True)
    with pytest.raises(ValueError, match="boolean"):
        BandSettings.efficient(reuse_curvature=1)
    leaf, log = stretched_wells(efficient_minima=True, reuse_curvature=True, max_checks=3)
    assert leaf.status == "unresolved_flanks" and len([r for r in log if "flank" in r]) == 2


def _channel(end=1.0, **overrides):
    from ogkmc.sites.stability.neb import run_neb

    opts = dict(
        calculator=Wells(),
        purpose="bond NEB",
        n_images=3,
        interpolation="linear",
        spring_k=3.0,
        climb=True,
        frozen_indices=[0],
        fmax=0.05,
        max_steps=45,
        verbose=False,
        not_converged_error=RuntimeError,
        band_eval="images",
        capture_path=True,
        image_spacing=0.44,
        geometry_guard_multiplier=2.0,
        intermediate_check_interval=5,
        intermediate_minimum_prominence=0.025,
    )
    return run_neb(pose(0), pose(end), **dict(opts, **overrides))


def test_channel_reports_gap_repair_and_unresolved_interval(capsys):
    result = _channel(calculator=TiltedWells(), image_spacing=0.14, verbose=True)
    assert result.n_interior == 4
    log = capsys.readouterr().out
    assert "bisecting intervals [3]" in log and "limit=0.28 Å" in log
    with pytest.raises(RuntimeError, match="excessive_gap") as failed:
        _channel(image_spacing=0.05)
    assert "segment=A, images=0-1, gap=0.125 Å, limit=0.1 Å" in str(failed.value)


def test_anchored_channel_returns_verified_direct_barrier_without_a_live_calculator():
    from ase.calculators.singlepoint import SinglePointCalculator

    initial = []
    result = _channel(initial_path_callback=initial.append)
    assert result.climb_performed and result.transition_index == 2
    assert result.energy_ts == pytest.approx(1)
    assert len(initial[0]) == len(result.path_images) == 5
    assert all(a.calc is None for a in initial[0])
    assert all(isinstance(a.calc, SinglePointCalculator) for a in result.path_images)
    assert result.atoms_ts.get_potential_energy() == pytest.approx(result.energy_ts)


@pytest.mark.parametrize("diffusion", [True, False])
def test_logging_a_shortened_segment_without_a_classifier_withholds_parent_rate(diffusion):
    classified, minimum, failed = [], [], []
    with pytest.raises(RuntimeError, match="different pair"):
        _channel(
            3.0,
            purpose="diffusion NEB" if diffusion else "bond NEB",
            diffusion=diffusion,
            intermediate_refinement_callback=lambda *a: classified.append(a),
            intermediate_minimum_callback=lambda *a: minimum.append(a),
            failure_path_callback=failed.append,
        )
    [(left, right, meta)] = classified
    assert meta["policy"] == "anchored"
    assert meta["other_segments_refined"] is False
    assert meta["peak_image_index"] == 2
    assert [left.positions[1, 0], right.positions[1, 0]] == pytest.approx([1.0, 2.0], abs=0.003)
    assert len(minimum) == 2
    assert len(failed) == 1 and failed[0][2].get_potential_energy() == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("diffusion", [True, False])
@pytest.mark.parametrize("capture_path", [True, False])
def test_unrepresented_minima_keep_the_classified_peak(diffusion, capture_path):
    from types import SimpleNamespace

    from ogkmc.sites.stability.intermediate_pruning import retain_refinement_and_maybe_suppress

    lateral = SimpleNamespace()

    def classify(left, right, metadata):
        retain_refinement_and_maybe_suppress(lateral, left, right, metadata, None)
        return True

    result = _channel(
        3.0,
        purpose="diffusion NEB" if diffusion else "bond NEB",
        diffusion=diffusion,
        intermediate_refinement_callback=classify,
        capture_path=capture_path,
    )
    assert result.energy_ts == pytest.approx(1.0, abs=1e-5)
    assert result.intermediate_refinement_performed
    assert result.intermediate_refinement_count == 1
    assert result.intermediate_peak_index == 2
    assert (result.intermediate_left_index, result.intermediate_right_index) == (1, 3)
    assert result.intermediate_profile_energies == lateral.neb_intermediate_refinement[
        "stalled_profile_energies_ev"
    ]
    assert result.refinement_initial_energy == pytest.approx(0.0, abs=1e-4)
    assert result.refinement_final_energy == pytest.approx(0.0, abs=1e-4)
    assert result.refinement_initial_atoms.positions[1, 0] == pytest.approx(1.0, abs=0.003)
    assert result.refinement_final_atoms.positions[1, 0] == pytest.approx(2.0, abs=0.003)
    assert (result.path_images is not None) == capture_path
    assert (result.path_energies is not None) == capture_path


def test_classifier_cannot_authorize_an_unrelated_pair(monkeypatch):
    from ogkmc.sites.stability import anchored_channel

    original = anchored_channel.run_anchored_neb

    def different_pair(*args, **kwargs):
        [local] = original(*args, **kwargs)
        local.path[0] = pose(0.25)
        return [local]

    monkeypatch.setattr(anchored_channel, "run_anchored_neb", different_pair)
    with pytest.raises(RuntimeError, match="different pair"):
        _channel(3.0, intermediate_refinement_callback=lambda *args: True)


def test_anchored_channel_honors_composite_veto():
    from ogkmc.sites.stability.intermediate_pruning import CompositeDirectEventDetected

    def classify(left, right, meta):
        raise CompositeDirectEventDetected("registered intermediate", meta)

    with pytest.raises(CompositeDirectEventDetected, match="registered intermediate"):
        _channel(3.0, intermediate_refinement_callback=classify)


def test_channel_routes_band_and_downhill_options_separately(monkeypatch):
    from ogkmc.sites.stability import anchored_channel

    run = anchored_channel.run_anchored_neb
    seen = []

    def observe(path, calculator, settings, **kwargs):
        assert settings.verify_mesh
        assert settings.scope == "highest"
        assert settings.repair_climb_gap and settings.relax_before_split
        assert settings.climb_hold == 2
        seen.append((settings.optimizer, settings.downhill_optimizer, settings.bond_precon))
        return run(path, calculator, settings, **kwargs)

    monkeypatch.setattr(anchored_channel, "run_anchored_neb", observe)
    _channel()
    _channel(
        optimizer_kwargs={
            "band_optimizer": "sd",
            "downhill_optimizer": "spectral",
            "bond_precon": True,
        }
    )
    assert seen == [("anderson", "fire", False), ("sd", "spectral", True)]


def test_channel_preserves_fast_attempt_and_allocates_remaining_steps(monkeypatch):
    from ogkmc.sites.stability import anchored_channel

    run = anchored_channel.run_anchored_neb
    limits = []

    def trace(path, calculator, settings, **kwargs):
        limits.append((settings.steps, settings.continuation_steps, settings.stagnation_steps))
        return run(path, calculator, settings, **kwargs)

    monkeypatch.setattr(anchored_channel, "run_anchored_neb", trace)
    _channel(max_steps=1000, intermediate_stagnation_steps=60)
    _channel(max_steps=20)
    assert limits == [(45, 955, 60), (20, 0, 100)]


@pytest.mark.parametrize("climbing", [True, False])
def test_continuation_recovers_the_evaluated_mesh_with_force_and_peak_checks(climbing):
    images = [pose(0), pose(0.27, 0.1), pose(0.48, 0.12), pose(0.80, -0.15), pose(1)]
    springs = [3.0, 4.0, 4.0, 3.0]
    settings = BandSettings(
        steps=1,
        start_climbing=climbing,
        switch_force=0.10,
        fmax=0.03,
        continuation_steps=200,
        verify_mesh=True,
        reuse_points=True,
    )
    saved, rows = [], []
    [leaf] = run_anchored_neb(
        images, Wells(), settings, initial_springs=springs, save=saved.append, record=rows.append
    )
    first, final = saved
    assert first.status == "step_limit" and first.climb == climbing
    assert first.label == "A_before_continuation"
    start = next(i for i, r in enumerate(rows) if "continuation" in r)
    assert rows[start + 1]["fmax"] == pytest.approx(first.fmax)
    assert rows[start + 1]["climb"] == climbing
    assert final is leaf and leaf.status == "converged" and leaf.climb
    assert leaf.fmax <= settings.fmax and leaf.springs == springs
    assert np.linalg.norm(leaf.path[leaf.peak].get_forces(), axis=1).max() <= settings.fmax
    assert "probe_energies" in rows[-1]
    for idx in (0, -1):
        np.testing.assert_array_equal(leaf.path[idx].positions, images[idx].positions)


def test_continuation_stops_on_force_stagnation_and_refuses_unconverged_peak(monkeypatch):
    from ogkmc.sites.stability import anchored

    class NoMovement:
        def step(self):
            pass

    monkeypatch.setattr(anchored, "_optimizer", lambda *args: NoMovement())
    rows = []
    [leaf] = run_anchored_neb(
        [pose(0), pose(0.49, 0.08), pose(1)],
        Wells(),
        BandSettings(steps=1, start_climbing=True, continuation_steps=100, stagnation_steps=4),
        record=rows.append,
    )
    assert leaf.status == "stalled" and leaf.fmax > 0.05
    assert rows[-1]["step"] == 4


@pytest.mark.parametrize("bad", [{"continuation_steps": -1}, {"stagnation_steps": 0}])
def test_continuation_rejects_invalid_settings(bad):
    with pytest.raises(ValueError):
        BandSettings(**bad)


def test_saved_limit_restart_reevaluates_images_without_repeating_fast_attempts():
    from dataclasses import replace
    from ase.calculators.singlepoint import SinglePointCalculator

    path = [pose(0), pose(0.25), pose(0.49, 0.10), pose(0.75), pose(1)]
    settings = replace(
        BandSettings.efficient(start_climbing=True), continuation_steps=200, fmax=0.02
    )
    for image in path:
        image.calc = SinglePointCalculator(image, energy=-77.0, forces=np.zeros((2, 3)))
    rows = []
    [leaf] = run_anchored_neb(
        path,
        Wells(),
        settings,
        resume_after_limit=True,
        record=rows.append,
        initial_springs=[3.0] * 4,
    )
    assert rows[0]["step"] == 0 and rows[0]["fmax"] > settings.fmax
    assert rows[0]["energies"][2] > 1.0
    assert any("continuation" in row for row in rows)
    assert not any("retry" in row for row in rows)
    checks = [r for r in rows if "downhill_endpoint" in r]
    assert [r["downhill_endpoint"] for r in checks] == [0, 4]
    assert all(r["matched"] and r["fmax"] <= 0.004 for r in checks)
    assert leaf.status == "converged" and leaf.fmax <= settings.fmax
    assert all(image.get_potential_energy() == -77 for image in path)
    with pytest.raises(ValueError, match="continuation_steps"):
        run_anchored_neb(path, Wells(), BandSettings(), resume_after_limit=True)


@pytest.mark.parametrize("method", ["fire", "spectral"])
def test_downhill_veto_for_stationary_peak_connected_to_a_different_well(method):
    from ogkmc.sites.stability.anchored import Segment, _verify_downhill_pair

    # x=0.5 is an exact saddle between 0 and 1. The supplied end at 2
    # also has zero force, but is beyond an intervening well.
    path = [pose(x) for x in (0, 0.5, 2)]
    for frame in path:
        frame.calc = Wells()
    seg = Segment("A", "converged", path, 0.0, 1, True)
    snapshots, rows = [], []
    ok = _verify_downhill_pair(
        seg,
        Wells(),
        BandSettings(continuation_steps=100, downhill_optimizer=method),
        rows.append,
        lambda label, index, atoms: snapshots.append(atoms),
    )
    assert not ok and [r["matched"] for r in rows] == [True, False]
    assert all(r["downhill_optimizer"] == method for r in rows)
    assert snapshots[1].positions[1, 0] == pytest.approx(1, abs=0.001)
    assert path[-1].positions[1, 0] == 2


def test_spectral_release_rejects_uphill_start_and_limits_force_evaluations():
    from ogkmc.sites.stability.anchored import _spectral_release

    a = pose(0.4)
    a.calc = calc = Wells()
    kwargs = dict(anchor=pose(0), pose_tol=0.25, prominence=0.025)
    assert _spectral_release(a, summit=0.0, target=0.01, limit=5, **kwargs) == (False, 0)
    assert calc.calls == 1
    assert _spectral_release(a, summit=1.0, target=0.01, limit=1, **kwargs) == (False, 1)
    assert calc.calls == 2
    assert a.positions[1, 0] == pytest.approx(0.325)
    np.testing.assert_array_equal(a.positions[0], [0, 0, -2])


@pytest.mark.parametrize("limit,expected", [(80, False), (110, True)])
def test_downhill_optimizer_uses_remaining_release_budget(limit, expected):
    from ogkmc.sites.stability.anchored import _spectral_release

    class LongDescent(Wells):
        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            z = self.atoms.positions[1, 2]
            self.results["energy"] = 0.01 * z**2
            self.results["forces"][1] = [0, 0, -0.02 * z]

    a = pose(0)
    a.positions[1, 2] = 6.0
    a.calc = LongDescent()
    done, steps = _spectral_release(
        a, 0.5, 0.01, limit, anchor=pose(0), pose_tol=0.25, prominence=0.025
    )
    assert done == expected
    assert (80 < steps <= limit) if expected else steps == limit
    assert a.calc.calls == steps + 1
    assert (np.linalg.norm(a.get_forces()[1]) < 0.01) == expected


def test_shallow_release_refines_small_residual_without_pulling_toward_anchor():
    from ogkmc.sites.stability.anchored import _spectral_release

    class FlatWell(Wells):
        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            x = self.atoms.positions[1, 0]
            self.results["energy"] = 0.01 * x**2
            self.results["forces"][1] = [-0.02 * x, 0, 0]

    positions = []
    for anchor in (pose(0), pose(1)):
        a = pose(0.38)
        a.calc = FlatWell()
        done, steps = _spectral_release(
            a, 0.002, 0.01, 30, anchor=anchor, pose_tol=0.25, prominence=0.025
        )
        assert done and 1 < steps < 30 and a.calc.calls == steps + 1
        assert abs(a.positions[1, 0]) < 0.125
        positions.append(a.positions.copy())
    np.testing.assert_array_equal(*positions)


def test_failed_downhill_check_blocks_a_rescued_direct_peak(monkeypatch):
    from dataclasses import replace
    from ogkmc.sites.stability import anchored

    monkeypatch.setattr(anchored, "_verify_downhill_pair", lambda *args: False)
    settings = replace(BandSettings.efficient(start_climbing=True), continuation_steps=200)
    [leaf] = run_anchored_neb(
        [pose(0), pose(0.25), pose(0.49, 0.1), pose(0.75), pose(1)],
        Wells(),
        settings,
        resume_after_limit=True,
    )
    assert leaf.fmax <= settings.fmax and leaf.status == "unresolved_downhill"


def test_spacing_retry_preserves_peak_and_short_side_across_periodic_boundary():
    from ogkmc.sites.stability.anchored import _space_flanks

    path = [pose(x) for x in (7.2, 0.2, 1.2, 1.6, 2)]
    result = _space_flanks(path, 2, 1.15)
    assert len(result) == 6
    assert result[0] is path[0]
    assert all(a is b for a, b in zip(result[-3:], path[-3:]))
    offsets = [(a.positions[1, 0] - 7.2) % 8 for a in result[:4]]
    np.testing.assert_allclose(offsets, np.linspace(0, 2, 4))
    assert len(path) == 5


@pytest.mark.parametrize("success", [True, False])
def test_original_pair_rebuilt_before_acceptance(monkeypatch, success):
    from ogkmc.sites.stability import anchored

    # The parent of this recovery had a wrong left anchor. Re-evaluate
    # both ends of the new path, then require a separate downhill test.
    src = anchored.Segment(
        "AP", "unresolved_flanks", [pose(x) for x in (-1, 0.25, 0.5, 0.75, 1)], 0, 2, True
    )
    rows = []
    if not success:
        monkeypatch.setattr(anchored, "_verify_downhill_pair", lambda *args: False)
    result = anchored._refit_original_pair(
        src,
        pose(0),
        pose(1),
        Wells(),
        BandSettings(continuation_steps=200),
        rows.append,
        lambda *_: None,
    )
    assert result.original_pair_rechecked is success
    assert result.status == ("converged" if success else "unresolved_downhill")
    assert result.path[0].positions[1, 0] == 0
    assert src.path[0].positions[1, 0] == -1
    assert result.climb and result.fmax <= 0.05
    assert any("probe_energies" in row for row in rows)
    if success:
        assert [r["matched"] for r in rows if "downhill_endpoint" in r] == [True, True]


def test_refitting_original_endpoints_can_repair_a_late_gap():
    from ogkmc.sites.stability import anchored

    src = anchored.Segment(
        "AP", "unresolved_flanks", [pose(x) for x in (-1, 0.25, 0.5, 0.75, 1)], 0, 2, True
    )
    rows = []
    result = anchored._refit_original_pair(
        src, pose(0), pose(1), TiltedWells(summit=0.65),
        BandSettings(
            max_gap=0.32, climb_hold=2, steps=200, interpolation="linear",
            repair_climb_gap=True, continuation_steps=200, fmax=0.005,
        ),
        rows.append, lambda *_: None,
    )
    assert [r["label"] for r in rows if r.get("stage") == "repair_climb_gap"] == ["APR"]
    assert result.original_pair_rechecked and result.status == "converged"
    assert [r["matched"] for r in rows if "downhill_endpoint" in r] == [True, True]


@pytest.mark.parametrize("max_checks, retry", [(5, False), (6, True)])
def test_retracted_exploratory_split_still_cannot_skip_an_intermediate(
    monkeypatch, max_checks, retry
):
    from ogkmc.sites.stability import anchored

    # Simulate a confirmation that returns to the two original basins.
    # The real potential still has wells at 1 and 2, so a direct retry
    # must fail even with convincing flank matches.
    original = anchored._relax_flank
    count = 0

    def confirm_at_original(candidate, *args, **kwargs):
        nonlocal count
        count += 1
        if count <= 2:
            return original(candidate, *args, **kwargs)
        candidate.positions[1, 0] = 0 if count == 3 else 3
        return True, 1

    monkeypatch.setattr(anchored, "_relax_flank", confirm_at_original)
    leaf, rows = stretched_wells(
        efficient_minima=True,
        max_checks=max_checks,
        continuation_steps=150,
    )
    assert any("retry_original" in row for row in rows) is retry
    assert not leaf.original_pair_rechecked and leaf.status != "converged"


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("strength, escaped", [(1.0, True), (0.02, False)])
def test_small_negative_curvature_alone_never_excludes_an_endpoint(strength, escaped, resume):
    from dataclasses import replace
    from ogkmc.sites.stability import anchored

    class Tilt(Wells):
        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            y = self.atoms.positions[1, 1]
            self.results["energy"] += y**4 - (1 + strength) * y**2
            self.results["forces"][1, 1] = 2 * strength * y - 4 * y**3

    path = [pose(0), pose(0.25), pose(0.49 if resume else 0.5), pose(0.75), pose(1)]
    rows, snapshots = [], []
    settings = replace(BandSettings.efficient(start_climbing=True), continuation_steps=100)
    [result] = run_anchored_neb(
        path,
        Tilt(),
        settings,
        resume_after_limit=resume,
        record=rows.append,
        save_minimum=lambda label, i, a: snapshots.append((label, i, a)),
    )
    probe = next(r for r in rows if "endpoint_probe" in r)
    assert probe["curvature"] < 0 and probe["atoms"] == [1]
    assert probe["escaped"] is escaped and not probe["accepted"]
    assert (result.status == "endpoint_escape") is escaped
    assert any("continuation" in r for r in rows) is (resume and not escaped)
    assert result.path[0].positions[1, 1] == 0
    assert all(im.calc is None for im in path)
    if escaped:
        [(label, index, minimum)] = snapshots
        assert label == "A_escape" and index == probe["endpoint_probe"] and index in (0, 4)
        assert anchored._norm(minimum.get_forces()) < 0.0025
        assert minimum.get_potential_energy() == pytest.approx(-0.25, abs=1e-5)
        assert abs(minimum.positions[1, 1]) > settings.pose_tol


@pytest.mark.parametrize("side", ["left", "right"])
def test_seed_from_descent_only_resamples_the_released_side(side):
    from ogkmc.sites.stability import seed_neb_from_descent

    path = [pose(x) for x in (0, 0.25, 0.5, 0.75, 1)]
    sign = -1 if side == "left" else 1
    trajectory = [pose(0.5 + sign * x) for x in (0.1, 0.6, 1.3, 1.9)]
    for im in path + trajectory:
        im.calc = Wells()
    result = seed_neb_from_descent(path, 2, trajectory, side=side)
    assert len(result) == 6
    if side == "right":
        result.reverse()
    x = [a.positions[1, 0] for a in result]
    np.testing.assert_allclose(x[:4], np.linspace(0.5 + sign * 1.9, 0.5, 4))
    assert x[4:] == [0.5 - sign * 0.25, 0.5 - sign * 0.5]
    assert all(a.calc is None for a in result)
    result[3].positions[1, 0] = 10
    assert path[2].positions[1, 0] == 0.5
    with pytest.raises(ValueError, match="Discontinuous"):
        seed_neb_from_descent(path, 2, trajectory[-1:], side=side)
    trajectory[1].positions[0, 1] += 0.02
    with pytest.raises(ValueError, match="Incompatible"):
        seed_neb_from_descent(path, 2, trajectory, side=side)


def test_channel_never_accepts_a_rechecked_peak_with_a_shifted_endpoint(monkeypatch):
    from ogkmc.sites.stability import anchored_channel

    original = anchored_channel.run_anchored_neb

    def mislabel(*args, **kwargs):
        [local] = original(*args, **kwargs)
        local.original_pair_rechecked = True
        return [local]

    monkeypatch.setattr(anchored_channel, "run_anchored_neb", mislabel)
    with pytest.raises(RuntimeError, match="different pair"):
        _channel(3.0)
