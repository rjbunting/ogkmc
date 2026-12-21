"""Opt-in KMC adapter for complete, bidirectionally checked CI connections."""

import numpy as np

from ogkmc.io.atoms import copy_atoms_with_results
from ogkmc.sites.stability.anchored import BandSettings, _delta, _norm
from ogkmc.sites.stability.neb import NEBRunResult


def _classify_chain(links, refinement_callback, minimum_callback, max_refinements):
    """Give the classifier real interior indices on a continuous ordered chain."""
    path = [links[0].path[0]]
    bounds = [0]
    peaks = []
    for link in links:
        if _norm(_delta(path[-1], link.path[0])) > 1e-7:
            return
        peaks.append(len(path) - 1 + link.peak)
        path.extend(link.path[1:])
        bounds.append(len(path) - 1)
    energies = [float(a.get_potential_energy()) for a in path]
    for i in bounds[1:-1]:
        if minimum_callback is not None:
            minimum_callback(
                path[i],
                path[i],
                path,
                dict(trigger="connection", valley=i, accepted=True, energy=energies[i]),
            )
    if refinement_callback is None:
        return
    for j, peak in enumerate(peaks):
        left, right = bounds[j : j + 2]
        refinement_callback(
            copy_atoms_with_results(path[left]),
            copy_atoms_with_results(path[right]),
            dict(
                performed=True,
                policy="connect",
                refinement_index=j + 1,
                max_refinements=max_refinements,
                trigger="connection",
                source_stage="climb",
                peak_image_index=peak,
                left_state_image_index=left,
                right_state_image_index=right,
                stalled_profile_energies_ev=energies,
                refinement_initial_energy_ev=energies[left],
                refinement_final_energy_ev=energies[right],
                other_segments_refined=True,
            ),
        )


def _graph_change(a, b, ids, contacts):
    """A unique internal bond edit can inform the optimizer for short bonds."""
    left, right = [{edge for edge in contacts(x) if len(edge) == 2 and edge <= ids} for x in (a, b)]
    edits = left ^ right
    if len(edits) != 1:
        return None
    edge = next(iter(edits))
    i, j = sorted(edge)
    return i, j, edge in right


def _gas_prefix(reference, trace, ids, contacts, precursor, prominence):
    """Return samples through the first crossing after verifying the full exit.

    Translation and rotation in vacuum are not new adsorption sites. Require
    a sampled crossing with consistent energy and intact contacts, followed
    by continued desorption through the precursor's own distance limit.
    """
    from ogkmc.sites.stability.bond import _minimum_gas_surface_distance

    n_slab, separation = precursor
    start = len(reference) - len(ids)
    if not ids or ids != set(range(start, len(reference))) or not 0 < n_slab <= start:
        return None

    def distance(a):
        return _minimum_gas_surface_distance(
            a, n_slab=n_slab, n_lat=start - n_slab, n_react=len(ids)
        )

    expected = contacts(reference)
    if any(not edge <= ids for edge in expected):
        return None
    limit = max(separation + 1.0, 1.5 * separation)
    target = distance(reference)
    if not trace or not distance(trace[-1]) > limit >= target or distance(trace[0]) >= target:
        return None
    i = next(i for i, x in enumerate(trace) if distance(x) >= target)
    a = trace[i]
    if (
        distance(a) - target > 0.075001
        or abs(a.get_potential_energy() - reference.get_potential_energy()) > prominence
    ):
        return None
    matrix = reference[start:].get_all_distances(mic=True)
    for x in trace[i:]:
        if (
            contacts(x) != expected
            or distance(x) < target
            or _norm(_delta(reference, x)[:start]) > 0.25
        ):
            return None
        if np.max(np.abs(matrix - x[start:].get_all_distances(mic=True))) > 0.25:
            return None
    return list(trace[: i + 1])


def _gas_rebuild_path(prefix, reference, ids):
    """Rotate the detached molecule on the last leg of the interpolation.

    A Cartesian chord between different orientations can compress a short
    bond enough to move the climbing image away from the measured saddle.
    These extra poses set the interpolation only. They are never used as
    release evidence or as model evaluations.
    """
    if len(ids) < 2:
        return prefix
    from scipy.spatial.transform import Rotation

    indices = sorted(ids)
    start = prefix[-1]
    displacement = _delta(start, reference)
    a = start.get_distances(indices[0], indices, vector=True, mic=True)
    b = a + displacement[indices]
    a -= a.mean(axis=0)
    b -= b.mean(axis=0)
    if min(np.linalg.norm(a), np.linalg.norm(b)) < 1e-8:
        return prefix
    # A linear molecule needs only the shortest rotation of its axis.
    if min(np.linalg.matrix_rank(a), np.linalg.matrix_rank(b)) == 1:
        i = np.linalg.norm(a, axis=1).argmax()
        if np.linalg.norm(b[i]) < 1e-8:
            return prefix
        rotation, _ = Rotation.align_vectors(b[[i]], a[[i]])
    else:
        rotation, _ = Rotation.align_vectors(b, a)
    # Interpolate small internal distortions in the co-rotating frame.
    axis = rotation.as_rotvec()
    intervals = max(1, int(np.ceil(np.linalg.norm(axis) / np.deg2rad(5))))
    result = list(prefix)
    for t in np.arange(1, intervals) / intervals:
        body = (1 - t) * a + t * rotation.inv().apply(b)
        pose = start.copy()
        positions = start.positions + t * displacement
        positions[indices] += Rotation.from_rotvec(t * axis).apply(body) - ((1 - t) * a + t * b)
        pose.set_positions(positions)
        result.append(pose)
    return result


def solve_connection(
    images,
    calculator,
    *,
    purpose,
    fmax,
    steps,
    spring,
    interpolation,
    seeded,
    spacing_limit,
    max_refinements,
    max_checks,
    interval,
    prominence,
    retain_path,
    verbose,
    refinement_callback,
    minimum_callback,
    error,
    reacting_indices,
    diffusion,
    nl_mult,
    gas_precursor=None,
):
    """Run inside the existing lease. Only a direct CI band can enter TS validation."""
    from ogkmc.sites.stability.adsorption import _bond_set
    from ogkmc.sites.stability.connection import connect_minima

    start, end = images[0], images[-1]
    ids = set(reacting_indices)
    splits = min(BandSettings.max_splits, max_refinements)
    nsteps = 0

    def contacts(a):
        return _bond_set(a, nl_mult=nl_mult, relevant_indices=ids)

    def same_basin(a, b):
        if not ids or nl_mult is None:
            return True
        return contacts(a) == contacts(b)

    def hint(a, b):
        if ids and nl_mult is not None:
            return _graph_change(a, b, ids, contacts)
        return None

    def gas_release(reference, trace):
        if gas_precursor is None or nl_mult is None:
            return None
        prefix = _gas_prefix(reference, trace, ids, contacts, gas_precursor, prominence)
        return _gas_rebuild_path(prefix, reference, ids) if prefix else None

    def record(row):
        nonlocal nsteps
        if row.get("step", 0) or row.get("local_step", 0) or row.get("iteration", 0):
            nsteps += 1
        if verbose and row.get("stage") in ("search", "verified", "detour", "attempt"):
            print(f"  [connect] {purpose} {row}", flush=True)

    result = connect_minima(
        start,
        end,
        calculator,
        adsorbate_indices=tuple(reacting_indices),
        diffusion=diffusion,
        same_basin=same_basin,
        bond_hint=hint,
        gas_release=gas_release,
        record=record,
        seeds=[images] if seeded else (),
        fmax=fmax,
        prominence=prominence,
        spring=spring,
        interpolation=interpolation,
        max_gap=min(1.15, spacing_limit) if spacing_limit else 1.15,
        images=max(3, len(images) - 2),
        steps=min(56, steps),
        release_steps=min(220, steps),
        interval=interval or BandSettings.interval,
        max_checks=min(max_checks, BandSettings.max_checks),
        max_splits=splits,
        max_links=1 + 2 * splits,
    )
    links = result.segments
    if verbose:
        print(
            f"  [connect] {purpose} {result.status} links={len(links)} gaps={len(result.gaps)}",
            flush=True,
        )
    if result.status != "direct" or len(links) != 1 or result.downhill or result.gaps:
        if (
            result.status == "via_minima"
            and not result.downhill
            and not result.gaps
            and len(links) > 1
        ):
            _classify_chain(links, refinement_callback, minimum_callback, max_refinements)
        raise error(
            f"Connection {purpose}: {result.status}, links={len(links)}, gaps={len(result.gaps)}. "
            "No direct rate assigned."
        )
    link = links[0]
    if (
        link.status != "converged"
        or not link.climb
        or not 0 < link.peak < len(link.path) - 1
        or not link.fmax <= fmax
        or not _norm(link.path[link.peak].get_forces()) <= fmax
        or not _norm(_delta(start, link.path[0])) <= 1e-7
        or not _norm(_delta(end, link.path[-1])) <= 1e-7
    ):
        raise error(f"Connection {purpose}: direct band failed endpoint or force checks")
    # The outer NEB runner detaches its original images in a finally block.
    path = [copy_atoms_with_results(a) for a in link.path]
    energies = link.energies.tolist()
    return NEBRunResult(
        atoms_ts=copy_atoms_with_results(path[link.peak]),
        energy_ts=energies[link.peak],
        transition_index=link.peak,
        n_interior=len(path) - 2,
        optimizer_steps=nsteps,
        path_images=path if retain_path else None,
        path_energies=energies if retain_path else None,
        climb_performed=True,
    )
