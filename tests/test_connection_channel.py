"""End-to-end mechanical connection tests under the channel calculator lease."""

import pytest
from ase.calculators.singlepoint import SinglePointCalculator

from ogkmc.sites.stability import connection
from ogkmc.sites.stability.intermediate_pruning import CompositeDirectEventDetected
from ogkmc.sites.stability.neb import run_neb
from tests.test_anchored_neb import Wells, pose


def channel(a=0, b=1, **kwargs):
    opts = dict(
        calculator=Wells(),
        purpose="bond NEB",
        n_images=3,
        interpolation="linear",
        spring_k=2.0,
        climb=True,
        frozen_indices=[0],
        fmax=0.05,
        max_steps=1000,
        verbose=False,
        not_converged_error=RuntimeError,
        optimizer="anchored",
        optimizer_kwargs={"workflow": "connect"},
        band_eval="images",
        capture_path=True,
        image_spacing=0.575,
        geometry_guard_multiplier=2.0,
        intermediate_check_interval=5,
        intermediate_minimum_prominence=0.025,
        reacting_indices=range(1, 2),
    )
    return run_neb(pose(a), pose(b), **dict(opts, **kwargs))


def test_direct_channel_uses_fresh_results_and_configured_settings(monkeypatch):
    original = connection.connect_minima
    options = []

    def capture(*args, **kwargs):
        options.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(connection, "connect_minima", capture)
    r = channel(nl_mult=0.90)
    assert len(options) == 1
    assert options[0]["spring"] == 2.0
    assert options[0]["interpolation"] == "linear"
    assert options[0]["adsorbate_indices"] == (1,)
    assert not options[0]["diffusion"]
    assert r.energy_ts == pytest.approx(1.0)
    assert r.climb_performed and r.n_interior == 3
    assert all(isinstance(a.calc, SinglePointCalculator) for a in [*r.path_images, r.atoms_ts])
    assert channel(capture_path=False).path_images is None


def test_unknown_chain_reports_each_intermediate_and_never_publishes_parent():
    classified, found, failed = [], [], []
    with pytest.raises(RuntimeError, match="via_minima, links=3"):
        channel(
            b=3,
            intermediate_refinement_callback=lambda *a: classified.append(a),
            intermediate_minimum_callback=lambda *a: found.append(a),
            failure_path_callback=failed.append,
        )
    assert len(classified) == 3
    assert [x[1].positions[1, 0] for x in found] == pytest.approx([1, 2], abs=0.01)
    assert len(failed) == 1
    for left, right, data in classified:
        profile = data["stalled_profile_energies_ev"]
        assert (
            data["left_state_image_index"]
            < data["peak_image_index"]
            < data["right_state_image_index"]
        )
        assert profile[data["left_state_image_index"]] == left.get_potential_energy()
        assert profile[data["right_state_image_index"]] == pytest.approx(
            right.get_potential_energy()
        )
        assert data["policy"] == "connect"


def test_registered_chain_can_suppress_original_channel():
    def composite(a, b, info):
        raise CompositeDirectEventDetected("registered minimum", info)

    with pytest.raises(CompositeDirectEventDetected, match="registered minimum"):
        channel(b=3, intermediate_refinement_callback=composite)


@pytest.mark.parametrize(
    "a,b,expected", [(0.5, 1, "downhill"), (0.5, 2, "via_minima"), (0, 0, "indistinguishable")]
)
def test_no_rate_for_downhill_or_unresolved_nominal_site(a, b, expected):
    with pytest.raises(RuntimeError, match=expected):
        channel(a, b, purpose="diffusion NEB", diffusion=True)
    assert channel(diffusion=True, purpose="diffusion NEB").energy_ts == pytest.approx(1.0)


def test_no_downhill_assignment_on_exhausted_budget_or_failed_identity(monkeypatch):
    with pytest.raises(RuntimeError, match="incomplete, links=3, gaps=1"):
        channel(b=4, intermediate_max_refinements=1)
    from ogkmc.sites.stability import adsorption

    def different(a, **kw):
        return {frozenset((0, 1))} if a.positions[1, 0] in (0, 1) else set()

    monkeypatch.setattr(adsorption, "_bond_set", different)
    with pytest.raises(RuntimeError, match="incomplete"):
        channel(nl_mult=0.9)


def test_short_bond_hint_needs_a_unique_internal_edit():
    from ogkmc.sites.stability.connection_channel import _graph_change
    from ogkmc.sites.stability.connection import _changed_bond
    from ogkmc.sites.stability.adsorption import _bond_set
    from ase import Atoms

    ids = {1, 2}
    a = Atoms("PdHH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [1.94, 0.0, 2.0]])
    b = a.copy()
    b.positions[2, 0] = 0.748
    assert _changed_bond(a, b, [1, 2]) is None

    def contacts(x):
        return _bond_set(x, nl_mult=0.9, relevant_indices=ids)

    assert _graph_change(a, b, ids, contacts) == (1, 2, True)
    assert _graph_change(b, a, ids, contacts) == (1, 2, False)
    assert _graph_change(b, b, ids, contacts) is None
    assert (
        _graph_change(
            a, b, {0, 1, 2}, lambda x: set() if x is a else {frozenset([1, 2]), frozenset([0, 1])}
        )
        is None
    )


def test_only_detached_gas_can_leave_the_precursor_after_a_measured_crossing():
    import numpy as np
    from ase import Atoms
    from ogkmc.sites.stability.connection_channel import _gas_prefix
    from ogkmc.sites.stability.adsorption import _bond_set

    def pose_at(z, energy, *, bond=0.748, slab_shift=0):
        a = Atoms(
            "PdHH",
            positions=[[slab_shift, 0, 0], [0, 0, z], [bond, 0, z]],
            cell=[8, 8, 15],
            pbc=[True, True, False],
        )
        a.calc = SinglePointCalculator(a, energy=energy, forces=np.zeros((3, 3)))
        return a

    ref = pose_at(3.3, 0.0)
    near = pose_at(3.28, 0.02)
    crossing = pose_at(3.34, 0.008)
    gas = pose_at(4.2, -0.036)

    def matches(*trace, reference=ref):
        return _gas_prefix(
            reference,
            trace,
            {1, 2},
            lambda a: _bond_set(a, nl_mult=0.9, relevant_indices={1, 2}),
            (1, 2.5),
            0.025,
        )

    assert matches(near, crossing, gas) == [near, crossing]
    assert not matches(near, gas)
    assert not matches(near, crossing, pose_at(3.7, -0.016))
    assert not matches(near, pose_at(3.34, -0.031), gas)
    assert not matches(near, crossing, pose_at(4.2, -0.036, bond=1.9))
    assert not matches(near, crossing, pose_at(4.2, -0.036, slab_shift=0.6))
    assert not matches(near, crossing, pose_at(3.2, -0.019), gas)
    assert not matches(near, crossing, gas, reference=pose_at(1.6, 0.0))


@pytest.mark.parametrize("angle", [54, 90, 180])
@pytest.mark.parametrize("linear", [True, False])
def test_rotated_gas_rebuild_preserves_bonds_without_modifying_release(angle, linear):
    import numpy as np
    from ase import Atoms
    from ogkmc.sites.stability.connection_channel import _gas_rebuild_path
    from ogkmc.sites.stability.anchored import _resample

    start = Atoms(
        "PdHH",
        positions=[[0, 0, 0], [7.5, 3, 3.5], [8.25, 3, 3.5]],
        cell=[8, 8, 15],
        pbc=[True, True, False],
    )
    if not linear:
        start += Atoms("O", positions=[[7.8, 3.8, 3.5]])
    fragment = start[1:]
    fragment.rotate(angle, "z", center="COP")
    end = start.copy()
    end.positions[1:] = fragment.positions + [1.2, 0.3, -0.05]
    start.wrap()
    end.wrap()
    before = start.positions.copy()
    original = [start]
    poses = _gas_rebuild_path(original, end, set(range(1, len(start))))
    assert len(original) == 1 and len(poses) > 2 and poses[0] is start
    np.testing.assert_array_equal(start.positions, before)
    for pose in _resample([*poses, end], 5):
        assert pose.calc is None
        np.testing.assert_allclose(pose.positions[0], start.positions[0])
        np.testing.assert_allclose(
            pose[1:].get_all_distances(mic=True),
            start[1:].get_all_distances(mic=True),
            atol=0.001,
        )
