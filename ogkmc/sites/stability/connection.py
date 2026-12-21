"""Connection checks between two mapped, relaxed endpoints.

No site registration or rate assignment. A verified chain is an ordered list
of local CI bands. It is never returned as a direct elementary step.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Sequence

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.geometry import find_mic

from ogkmc.io.atoms import copy_atoms_with_results as _snapshot
from ogkmc.sites.stability.anchored import (
    BandSettings,
    Segment,
    _anchor_escape,
    _bond_step,
    _delta,
    _fixed,
    _intervals,
    _norm,
    _optimize,
    _probe_mesh,
    _resample,
    _relax_flank,
    _spectral_release,
    run_anchored_neb,
)
from ogkmc.sites.stability.band_eval import BandImageCalculator
from ogkmc.sites.stability.neb import make_neb_band


@dataclass
class DownhillPath:
    """A sampled, one-way relaxation with no resolved uphill step.

    The path starts at the higher input (0 or 1). delta_eV always uses
    the requested final minus initial energy, independent of direction.
    """

    from_index: int
    path: list[Atoms]
    delta_eV: float


@dataclass
class Connection:
    """Only a complete connection has a maximum relative to the requested start."""

    status: str
    segments: list[Segment]
    gaps: list[tuple[Atoms, Atoms]]
    downhill: DownhillPath | None = None

    @property
    def local_barriers_eV(self) -> list[tuple[float, float]]:
        """Forward and reverse rises for each checked saddle, in path order.

        A downhill approach to a lower basin can hide a later positive barrier
        if only the height above the original start is inspected.
        """
        barriers = []
        for link in self.segments:
            energies = link.energies
            peak = energies[link.peak]
            barriers.append((float(peak - energies[0]), float(peak - energies[-1])))
        return barriers

    @property
    def maximum_eV(self) -> float | None:
        """Highest sampled energy above the requested start, not a kinetic rate."""
        if self.status == "downhill" and self.downhill is not None:
            return max(0.0, self.downhill.delta_eV)
        if self.status not in ("direct", "via_minima"):
            return None
        origin = self.segments[0].energies[0]
        high = max(s.energies[s.peak] for s in self.segments)
        if self.downhill:
            source = self.downhill.path[0].get_potential_energy()
            high = max(source, high)
            if self.downhill.from_index == 0:
                origin = source
        return float(high - origin)


def _measure(src, calculator, displacement=None):
    trial = src.copy()
    if displacement is not None:
        trial.set_positions(src.positions + displacement)
    trial.calc = BandImageCalculator(calculator)
    if not np.isfinite(trial.get_forces()).all() or not np.isfinite(trial.get_potential_energy()):
        raise ValueError("Nonfinite connection measurement")
    return trial


def _update(hessian, step, change):
    """Bofill update. Blend symmetric rank-one and Powell symmetric Broyden.

    The weighted rank-one term is written without division by r dot s.
    """
    r = change - hessian @ step
    ss, rr, dot = step @ step, r @ r, step @ r
    if ss < 1.0e-15 or rr < 1.0e-20:
        return hessian
    w = min(1.0, dot**2 / (ss * rr))
    part = np.outer(r, step) / ss
    psb = part + part.T - dot / ss**2 * np.outer(step, step)
    return hessian + (1 - w) * psb + dot / (ss * rr) * np.outer(r, r)


def _response(image, tangent, calculator, *, fragment=()):
    """Measure the moving pair or a small reacting fragment, including slab coupling."""
    motion = np.linalg.norm(tangent, axis=1)
    motion[_fixed(image)] = 0.0
    if len(fragment):
        # Omitting one end of a stiff spectator bond can create an artificial
        # negative mode in the partially measured Hessian. Keep the active
        # block bounded even when large adsorbates are supplied.
        ids = np.array(sorted(fragment, key=lambda i: -motion[i])[:6], dtype=int)
    else:
        ids = np.argsort(-motion)[:2]
        ids = ids[motion[ids] > 1.0e-10]
    # Keep the dense solve bounded on large slabs. Outside this subspace
    # all unfrozen atoms still relax on their full physical forces.
    initial = image.get_forces()
    free = np.setdiff1d(np.arange(len(image)), _fixed(image))
    if len(free) > 64:
        score = motion + np.linalg.norm(initial, axis=1)
        score[ids] = np.inf
        free = np.sort(free[np.argsort(-score[free])[:64]])
    hessian = np.eye(3 * len(free)) * 10.0
    cols = np.array(
        [3 * int(np.searchsorted(free, i)) + j for i in ids for j in range(3)], dtype=int
    )
    for col in cols:
        dx = np.zeros_like(initial)
        dx[free[col // 3], col % 3] = 0.012
        probe = _measure(image, calculator, dx)
        hessian[:, col] = (initial - probe.get_forces())[free].ravel() / 0.012
    block = hessian[np.ix_(cols, cols)]
    hessian[np.ix_(cols, cols)] = 0.5 * (block + block.T)
    hessian[cols, :] = hessian[:, cols].T
    return free, hessian


def _multiple_downhill(image, tangent, calculator, record, *, on_ridge=None, path_tangent=None):
    """Suggest a transverse probe. A curvature estimate cannot reject a peak."""
    free, estimate = _response(image, tangent, calculator)
    w, vectors = np.linalg.eigh(estimate)
    info = dict(stage="curvature", estimated=w[:4].tolist())
    probe_threshold = -0.5
    if len(w) > 1 and w[1] < 0.5 * probe_threshold:
        basis = vectors[:, :4]
        rows = []
        for col in basis.T:
            dx = np.zeros_like(image.positions)
            dx[free] = 0.02 * col.reshape(-1, 3)
            left = _measure(image, calculator, -dx)
            right = _measure(image, calculator, dx)
            change = (left.get_forces() - right.get_forces())[free].ravel()
            rows.append(basis.T @ change / 0.04)
        m = np.asarray(rows)
        w = np.linalg.eigvalsh((m + m.T) / 2)
        info["measured"] = w.tolist()
    multiple = bool(len(w) > 1 and w[1] < probe_threshold)
    record(dict(**info, multiple=multiple))
    if multiple and on_ridge is not None:
        # The two measured unstable directions span at least one vector
        # perpendicular to the band. Bend in that direction to leave a ridge.
        _, modes = np.linalg.eigh((m + m.T) / 2)
        unstable = basis @ modes[:, :2]
        # Mode following can rotate onto just one of two simultaneous
        # hops. Preserve the incoming path for the transverse projection.
        axis = tangent if path_tangent is None else path_tangent
        x, y = unstable.T @ axis[free].ravel()
        direction = unstable @ [-y, x] if np.hypot(x, y) > 1.0e-10 else unstable[:, 0]
        transverse = np.zeros_like(tangent)
        transverse[free] = direction.reshape(-1, 3)
        on_ridge(transverse / _norm(transverse))
    return multiple


def _follow(start, tangent, calculator, settings, record, *, goal, fragment=(), radius=None):
    """Seek a stationary point with one uphill direction. Its mode is only a guess."""
    norm = np.linalg.norm(tangent)
    if norm < 1.0e-10:
        return None
    t = tangent / norm
    free, H = _response(start, t, calculator, fragment=fragment)
    if radius is None:
        radius = settings.max_gap
    q = start
    best = None
    for iteration in range(settings.steps + 1):
        f = q.get_forces()
        w, U = np.linalg.eigh(H)
        v = np.zeros_like(f)
        v[free] = U[:, 0].reshape(-1, 3)
        if np.sum(v * t) < 0:
            v = -v
        distance = _norm(_delta(start, q))
        record(
            dict(
                stage="mode",
                iteration=iteration,
                physical=_norm(f),
                energy=float(q.get_potential_energy()),
                curvature=float(w[0]),
                overlap=float((v * t).sum()),
                shift=distance,
                radius=radius,
            )
        )
        if distance > radius:
            break
        if _norm(f) <= goal and w[0] < 0:
            return q, v
        if (
            len(fragment)
            and w[0] < 0
            and _norm(f) <= settings.fmax
            and (best is None or _norm(f) < best[0])
        ):
            best = _norm(f), q, v
        if iteration == settings.steps:
            break
        inv = 1 / np.maximum(1.4, abs(w))
        inv[0] = -1 / max(0.4, abs(w[0]))
        dx = f * 0.1
        dx[free] = (U @ (inv * (U.T @ f[free].ravel()))).reshape(-1, 3)
        dx *= min(1.0, 0.115 / max(_norm(dx), 1.0e-12))
        b = _measure(q, calculator, dx)
        H = _update(H, dx[free].ravel(), (f - b.get_forces())[free].ravel())
        q = b
    # A tighter mode search may wander away from an already usable peak.
    # Only the subsequent physical releases and CI refit can verify it.
    if best is not None:
        record(dict(stage="recover_mode", physical=best[0]))
        return best[1:]
    return None


def _changed_bond(a, b, indices):
    """Pick the largest relative change with a clear bonded and unbonded end."""
    ids = np.asarray(indices, dtype=int)
    if len(ids) < 2:
        return None
    i, j = np.triu_indices(len(ids), 1)
    x, y = ids[i], ids[j]
    radii = covalent_radii[a.numbers[x]] + covalent_radii[a.numbers[y]]
    d, e = [find_mic(z.positions[x] - z.positions[y], z.cell, z.pbc)[1] for z in (a, b)]
    changed = (np.minimum(d, e) < 1.15 * radii) & (np.maximum(d, e) > 1.45 * radii)
    if not changed.any():
        return None
    k = int(np.argmax(np.where(changed, abs(d - e) / radii, -1.0)))
    return int(x[k]), int(y[k]), bool(e[k] < d[k])


def _interpolation_seed(a, b, opts, calc, record, relax):
    _, images = make_neb_band(
        a,
        b,
        n_images=opts.images,
        interpolation=opts.interpolation,
        spring_k=opts.spring,
        climb=False,
        calculator=calc,
        frozen_indices=_fixed(a),
        cache_images=True,
    )
    for i in (0, -1):
        src = a if i == 0 else b
        images[i].calc.store(
            images[i], src.get_potential_energy(), src.get_forces(apply_constraint=False)
        )
    for image in images[1:-1]:
        image.get_forces()
    energies = [float(im.get_potential_energy()) for im in images]
    i = int(np.argmax(energies[1:-1])) + 1
    q = images[i]
    t = _delta(images[i - 1], images[i + 1])
    if np.linalg.norm(t) < 1.0e-10:
        return None
    t /= np.linalg.norm(t)
    record(dict(stage="interpolation", peak=i, energies=energies, relax=relax))
    if relax:
        for _ in range(4):
            f = q.get_forces()
            f -= np.sum(f * t) * t
            if _norm(f) < 0.16:
                break
            dx = 0.07 * f
            _bond_step(q, dx, 0.07)
            dx -= np.sum(dx * t) * t
            q = _measure(q, calc, dx * min(1.0, 0.10 / max(_norm(dx), 1.0e-12)))
    return q, t


class _Descent(BandImageCalculator):
    """Keep only decreasing, accepted samples for rebuilding one branch."""

    def __init__(self, calculator):
        super().__init__(calculator)
        self.trace = []

    def store(self, atoms, energy, forces):
        super().store(atoms, energy, forces)
        if not self.trace or energy < self.trace[-1].get_potential_energy():
            # Snapshotting reads the cache, so never do this in get_forces.
            self.trace.append(_snapshot(atoms, energy=energy, forces=forces))


def _depart(q, v, calculator, record, *, first=0.09):
    """A displacement is usable only if both signs lower the energy."""
    e = q.get_potential_energy()
    for amp in dict.fromkeys((first, 0.09, 0.06, 0.12, 0.04)):
        trials = []
        for sign in (-1, 1):
            x = q.copy()
            x.set_positions(q.positions + sign * amp * v / _norm(v))
            x.calc = _Descent(calculator)
            x.get_forces()
            trials.append(x)
        drops = [float(e - x.get_potential_energy()) for x in trials]
        if not np.isfinite(drops).all():
            raise ValueError("Nonfinite displacement energy")
        record(dict(stage="kick", amplitude=amp, drops=drops))
        if min(drops) > 0:
            return trials
    return None


def _diffusion_descent(start, end, ids, calculator, opts, same, record):
    """Check a nominal site for a one-way, downhill escape to its neighbor.

    Probe only the adsorbate. On a slab, start in the periodic plane to
    avoid pushing the adsorbate down into the substrate. The subsequent
    force relaxation has no restraints or bias toward the specified end.
    """
    delta = float(end.get_potential_energy() - start.get_potential_energy())
    if abs(delta) < 1.0e-6 or _changed_bond(start, end, ids) is not None:
        return None
    source, target = (start, end) if delta < 0 else (end, start)
    direction = np.zeros_like(source.positions)
    idx = list(ids)
    direction[idx] = _delta(source, target)[idx]
    if sum(source.pbc) == 2:
        normal = np.cross(*source.cell.array[source.pbc])
        normal /= np.linalg.norm(normal)
        direction -= np.outer(direction @ normal, normal)
    distance = _norm(direction)
    if distance < opts.pose_tol:
        return None
    direction /= distance
    f0 = float(np.sum(source.get_forces() * direction))
    path = [source]
    for h in (0.01, 0.025, 0.05):
        x = _measure(source, calculator, h * direction)
        force = float(np.sum(x.get_forces() * direction))
        drop = float(path[-1].get_potential_energy() - x.get_potential_energy())
        # Reject a small decrease caused only by residual endpoint force.
        # A genuinely unstable direction accelerates away from the site.
        record(
            dict(
                stage="site_probe",
                from_index=int(delta > 0),
                offset=h,
                drop=drop,
                projected=force,
                initial_projection=f0,
            )
        )
        if drop <= 1.0e-6 or force <= max(0.0, f0) or f0 < -1.0e-4:
            return None
        path.append(_snapshot(x))
    x.calc = _Descent(calculator)
    x.calc.store(x, path[-1].get_potential_energy(), path[-1].get_forces(apply_constraint=False))
    # Bound accepted moves directly. A relaxed trial may overshoot a well
    # even if its energy was lower than the energy on the previous step.
    steps = 0
    for tolerance in (min(0.01, opts.fmax * 0.2), min(0.0005, opts.fmax * 0.01)):
        done, used = _relax_flank(
            x,
            tolerance,
            opts.continuation_steps - steps,
            alpha=8.0,
            heavy_alpha=8.0,
            maxstep=0.03,
            downhill_from=x.get_potential_energy(),
            backtrack=True,
        )
        steps += used
        if not done or _norm(_delta(source, x)) > opts.pose_tol:
            break
        # A soft, unstable site may pass a routine force tolerance almost
        # immediately. Tighten on the same coordinates before deciding.
    gap = _norm(_delta(x, target))
    mismatch = abs(float(target.get_potential_energy() - x.get_potential_energy()))
    matched = done and same(x, target) and mismatch <= opts.prominence
    record(
        dict(
            stage="site_release",
            settled=done,
            steps=steps,
            distance=gap,
            mismatch=mismatch,
            physical=_norm(x.get_forces()),
            matched=matched,
        )
    )
    if not done or _norm(_delta(x, source)) <= opts.pose_tol:
        return None
    if not matched and (gap <= opts.pose_tol or gap >= _norm(_delta(source, target))):
        return None
    path.extend(x.calc.trace[1:])
    if _norm(_delta(path[-1], x)) > 1.0e-8:
        return None
    if any(_norm(_delta(left, right)) > 0.030001 for left, right in zip(path, path[1:])):
        return None
    record(
        dict(
            stage="downhill",
            from_index=int(delta > 0),
            matched=matched,
            samples=len(path),
            delta_eV=delta,
        )
    )
    return DownhillPath(int(delta > 0), path, delta)


def _detour(q, direction, a, b, calculator, settings, record):
    """Only split for a resolved transverse descent to a distinct minimum."""
    # Use the ordinary release scale. A large transverse jump can leave
    # the neighborhood of a shallow peak and find an unrelated basin.
    trials = _depart(q, direction, calculator, record)
    if (
        trials is None
        or min(q.get_potential_energy() - x.get_potential_energy() for x in trials)
        <= settings.prominence
    ):
        record(dict(stage="detour", accepted=False, reason="no_resolved_drop"))
        return None
    for x in sorted(trials, key=lambda x: x.get_potential_energy()):
        done, steps = _spectral_release(
            x,
            q.get_potential_energy(),
            min(0.01, settings.fmax * 0.2),
            settings.continuation_steps,
            anchor=a,
            pose_tol=settings.pose_tol,
            prominence=settings.prominence,
        )
        drop = float(q.get_potential_energy() - x.get_potential_energy())
        gap = min(_norm(_delta(x, y)) for y in (a, b))
        valid = done and drop > settings.prominence and gap > settings.pose_tol
        record(
            dict(
                stage="detour",
                steps=steps,
                drop=drop,
                distance=gap,
                physical=_norm(x.get_forces()),
                accepted=valid,
            )
        )
        if valid:
            return x.calc.trace
    return None


def _nearby_release(x, anchor, summit, target, settings, calculator, same):
    """Try short L-BFGS moves on a copy for a shallow, nearby basin.

    A small gradient alone can stop a release near the saddle. Require
    a downhill step and the actual basin match, otherwise keep the
    original displacement and fall back to the physical descent.
    """
    energy = anchor.get_potential_energy()
    limit = min(32, settings.continuation_steps // 2)
    if not (
        limit >= 8
        and 0 < summit - energy <= settings.prominence
        and _norm(_delta(x, anchor)) <= min(0.5 * settings.max_gap, 2 * settings.pose_tol)
        and target < _norm(x.get_forces()) < 0.18
    ):
        return None, 0
    trial = x.copy()
    trial.calc = _Descent(calculator)
    start = x.get_potential_energy()
    trial.calc.store(trial, start, x.get_forces(apply_constraint=False))
    done, steps = _relax_flank(
        trial,
        target,
        limit,
        alpha=8.0,
        heavy_alpha=8.0,
        maxstep=0.06,
        downhill_from=start,
        backtrack=True,
    )
    if (
        done
        and trial.get_potential_energy() < start
        and abs(trial.get_potential_energy() - energy) <= settings.prominence
        and same(trial, anchor)
    ):
        return trial, steps
    return None, steps


def _release(q, trials, anchors, settings, calculator, record, same):
    """Return settled trajectories. A different minimum can start a new link."""
    traces = []
    target = min(0.01, settings.fmax * 0.2)
    for side, (x, anchor) in enumerate(zip(trials, anchors)):
        nearby, steps = _nearby_release(
            x, anchor, q.get_potential_energy(), target, settings, calculator, same
        )
        if steps:
            record(dict(stage="nearby", side=side, steps=steps, accepted=nearby is not None))
        if nearby is not None:
            x, done = nearby, True
        else:
            done, used = _spectral_release(
                x,
                q.get_potential_energy(),
                target,
                settings.continuation_steps - steps,
                anchor=anchor,
                pose_tol=settings.pose_tol,
                prominence=settings.prominence,
            )
            steps += used
        force = _norm(x.get_forces())
        dist = _norm(_delta(anchor, x))
        record(
            dict(
                stage="release",
                side=side,
                steps=steps,
                physical=force,
                settled=done,
                energy=float(x.get_potential_energy()),
                distance=dist,
            )
        )
        if not done or force > target or x.get_potential_energy() >= q.get_potential_energy():
            return None
        samples = x.calc.trace
        if _norm(_delta(samples[-1], x)) > 1.0e-8:
            samples = [*samples, _snapshot(x)]
        traces.append(samples)
    return traces


def _common_minimum(anchor, released, calculator, opts, identity):
    """Test a loose endpoint at the release tolerance, on its own forces.

    No force or displacement is inferred from the release. A downhill
    trace is evidence about basin identity only. It never replaces an
    endpoint, a release or a climbing image.
    """
    target = min(0.01, opts.fmax * 0.2)
    if (
        _norm(anchor.get_forces()) <= target
        or _norm(released.get_forces()) > target
        or not identity(anchor, released)
    ):
        return None
    trial = anchor.copy()
    trial.calc = _Descent(calculator)
    energy = anchor.get_potential_energy()
    trial.calc.store(trial, energy, anchor.get_forces(apply_constraint=False))
    done, steps = _relax_flank(
        trial,
        target,
        min(opts.steps, opts.continuation_steps),
        maxstep=min(0.06, 0.25 * opts.pose_tol),
        downhill_from=energy,
        backtrack=True,
    )
    trace = trial.calc.trace
    distance = _norm(_delta(trial, released))
    difference = abs(trial.get_potential_energy() - released.get_potential_energy())
    matched = bool(
        done
        and trial.get_potential_energy() < energy
        and _norm(_delta(trial, trace[-1])) <= 1.0e-8
        and distance <= opts.pose_tol
        and difference <= min(opts.prominence, target * opts.pose_tol)
        and identity(trial, released)
        and all(identity(x, anchor) for x in trace)
    )
    return trace, dict(
        stage="endpoint_descent",
        matched=matched,
        settled=done,
        steps=steps,
        physical=_norm(trial.get_forces()),
        distance=distance,
        energy_difference=float(difference),
    )


def _rebuild(q, anchors, traces, calculator, opts, record, *, on_valley=None):
    """Relax a climbing band through both measured descents, holding the summit
    only as long as its physical and reflected forces already pass.
    """
    branches = [[q, *trace, end] for end, trace in zip(anchors, traces)]
    counts = [max(2, _intervals(branch, opts.max_gap)) for branch in branches]
    for attempt in range(2):
        left, right = [_resample(b, n - 1) for b, n in zip(branches, counts)]
        path = [*reversed(left), *right[1:]]
        refine = set()
        band = _refit(
            path,
            counts[0],
            [opts.spring] * sum(counts),
            calculator,
            opts,
            record,
            refine=refine,
            denser=bool(attempt),
            on_valley=on_valley,
        )
        if band is not None or not refine or attempt:
            return band
        # A chord across a curved descent can rise above the actual summit.
        # Refine only the affected flank, using the measured descent again.
        for side in refine:
            counts[side] += max(1, counts[side] // 2)
        record(dict(stage="refine_descent", sides=sorted(refine), intervals=counts))


def _refit(
    path, peak, springs, calculator, opts, record, *, refine=None, denser=False, on_valley=None
):
    """Discard the mixer history and reconverge the flanks of a stationary peak."""
    q = path[peak]
    config = replace(
        opts,
        optimizer="anderson",
        # Frequent changes of the active set can repeatedly erase the
        # Anderson history on a dense mesh. Use smaller steps and fit all
        # residuals together on the single refinement attempt.
        alpha=32.0 if denser else 12.0,
        maxstep=0.075,
        active_fraction=0.0 if denser else 0.08,
        fit_active=not denser,
        bond_precon=True,
        dynamic=True,
        reuse_points=True,
        refine_peak=False,
        retry=False,
        handoff_on_stall=False,
    )

    def inspect(images, valleys, label, summit):
        # A resampled descent can relax into another basin. Only interrupt
        # for a resolved drop below that side's already relaxed endpoint.
        # The regular anchored search will independently relax the valley.
        if on_valley is None or summit != peak:
            return None
        return [
            (int(i), images[i])
            for i in valleys
            if images[i].get_potential_energy()
            < images[0 if i < peak else -1].get_potential_energy() - opts.prominence
        ] or None

    def fit(images, options):
        result, _ = _optimize(
            images,
            calculator,
            options,
            "R",
            inspect,
            record,
            springs=springs,
            stationary=peak,
            restart_ci=True,
        )
        return result

    result = fit(path, config)
    if (
        result.status == "step_limit"
        and result.peak == peak
        and result.fmax <= 3 * opts.fmax
        and _norm(_delta(q, result.path[peak])) <= 1.0e-8
    ):
        # Near tolerance neighboring images can alternately freeze and
        # reactivate. Clear the history once, then keep a fixed set of
        # variables for a bounded continuation on this exact band. Use
        # the stage allowance while improving, with a stagnation guard.
        record(dict(stage="continue_flanks", peak=peak, fmax=result.fmax))
        result = fit(
            result.path,
            replace(
                config,
                alpha=25.0,
                active_fraction=0.0,
                dynamic=False,
                fit_active=False,
                handoff_on_stall=True,
                stagnation_steps=24,
            ),
        )
    if result.status == "split" and on_valley is not None:
        record(dict(stage="refit_valley", peak=peak, images=len(result.path) - 2))
        on_valley(result)
        return None
    if (
        result.status != "converged"
        or result.peak != peak
        or _norm(_delta(q, result.path[peak])) > 1.0e-8
    ):
        record(dict(stage="refit_rejected", reason=result.status, peak=result.peak))
        if refine is not None and result.status == "excessive_gap":
            for j, (x, y) in enumerate(zip(result.path, result.path[1:])):
                if _norm(_delta(x, y)) > opts.max_gap:
                    refine.add(int(j >= peak))
        return None
    _, energies, valleys = _probe_mesh(result, calculator, config, record)
    missed = np.flatnonzero(energies > q.get_potential_energy() + opts.prominence)
    if len(valleys) or len(missed):
        record(dict(stage="refit_rejected", reason="mesh", peak=peak))
        if refine is not None:
            for j in [*valleys, *missed]:
                if j <= 2 * peak:
                    refine.add(0)
                if j >= 2 * peak:
                    refine.add(1)
        return None
    return result


def _tangent(band):
    i = band.peak
    left, q, right = band.path[i - 1 : i + 2]
    e = band.energies
    return _delta(left, q) * (e[i] - e[i + 1]) + _delta(q, right) * (e[i] - e[i - 1])


def _launch(
    q, v, anchors, opts, calc, record, *, same, refine, first=0.09, on_detour=None, fragment=()
):
    """Use a tighter correction on an ambiguous summit, never an uphill kick."""
    path_tangent = v
    goal = min(0.012, opts.fmax * 0.25)
    # The summit can travel across several intervals of the original band.
    # Bound chemical corrections by the endpoint motion. Enforce max_gap
    # separately on every interval of the final, rebuilt climbing band.
    radius = max(opts.pose_tol, _norm(_delta(*anchors))) if len(fragment) else opts.max_gap
    if refine:
        pair = _follow(q, v, calc, opts, record, goal=goal, fragment=fragment, radius=radius)
        if pair is None:
            return None
        q, v = pair
    if _norm(v) < 1.0e-10:
        return None
    trials = _depart(q, v, calc, record, first=first)
    if trials is None:
        pair = _follow(
            q, v, calc, opts, record, goal=min(0.002, goal * 0.2), fragment=fragment, radius=radius
        )
        if pair is None:
            return None
        q, v = pair
        trials = _depart(q, v, calc, record)
    if trials is None:
        return None
    if on_detour is not None:
        directions = []
        _multiple_downhill(
            q, v, calc, record, on_ridge=directions.append, path_tangent=path_tangent
        )
        if directions:
            detour = _detour(q, directions[0], *anchors, calc, opts, record)
            if detour is not None:
                on_detour(detour)
                return None
            record(dict(stage="continue_release", reason="no_transverse_minimum"))
    traces = _release(q, trials, anchors, opts, calc, record, same)
    if not traces:
        return None
    return q, traces


def _closest_band(a, b, seeds, same):
    best = None
    score = np.inf
    for path in seeds:
        if len(path) < 3 or any(
            not np.array_equal(a.numbers, x.numbers)
            or not np.array_equal(a.pbc, x.pbc)
            or not np.allclose(a.cell, x.cell, atol=1.0e-8, rtol=0)
            or _fixed(x) != _fixed(a)
            or not np.allclose(a.positions[_fixed(a)], x.positions[_fixed(a)], atol=1.0e-7, rtol=0)
            or not np.isfinite(x.positions).all()
            for x in path
        ):
            continue
        for direction in (path, path[::-1]):
            if not same(a, direction[0]) or not same(b, direction[-1]):
                continue
            distance = max(_norm(_delta(a, direction[0])), _norm(_delta(b, direction[-1])))
            if distance < score:
                best = [a, *direction[1:-1], b]
                score = distance
    return best


def connect_minima(
    initial: Atoms,
    final: Atoms,
    calculator,
    *,
    adsorbate_indices: Sequence[int] = (),
    diffusion: bool = False,
    peak_first: bool = False,
    defer_site_moves: bool = False,
    seeds: Sequence[Sequence[Atoms]] = (),
    fmax: float = 0.05,
    pose_tol: float = 0.25,
    prominence: float = 0.025,
    max_gap: float = 1.15,
    images: int = 3,
    spring: float = BandSettings.spring,
    interpolation: str = BandSettings.interpolation,
    interval: int = BandSettings.interval,
    max_checks: int = BandSettings.max_checks,
    max_splits: int = BandSettings.max_splits,
    steps: int = 56,
    release_steps: int = 220,
    max_links: int = 1 + 2 * BandSettings.max_splits,
    record: Callable[[dict], None] = lambda row: None,
    validate: Callable[[Segment], bool] = lambda link: True,
    same_basin: Callable[[Atoms, Atoms], bool] | None = None,
    bond_hint: Callable[[Atoms, Atoms], tuple[int, int, bool] | None] | None = None,
    gas_release: Callable[[Atoms, list[Atoms]], list[Atoms] | None] | None = None,
    save_release: Callable[[str, int, list[Atoms]], None] = lambda name, i, frames: None,
    save_link: Callable[[int, Segment], None] = lambda pair, link: None,
) -> Connection:
    """Find an ordered path without assigning a local peak to a remote pair.

    Pass a concrete, leased calculator and two already relaxed endpoints in
    matching atom order. Use explicit adsorbate indices to enable the optional
    bond damping and fragment curvature refinement. When geometry is inconclusive,
    bond_hint may supply a unique internal edit for a non-diffusion search.
    gas_release may return a shorter path for rebuilding the band to
    the precursor if the complete release verifies desorption, or None otherwise.
    For manual bond surveys, defer_site_moves leaves subsequent intervals
    without a detected molecular edit in gaps. The original search always
    runs. A deferred interval is unresolved even when its energies coincide.
    Only FixAtoms constraints are supported. Optional
    seeds are aligned CI bands from previous searches. Only use one when
    both ends match, replace its endpoints exactly and evaluate afresh.
    For diffusion between nominal sites, pass diffusion=True and identify
    the mobile adsorbate. Before NEB, test whether a small lateral move from
    the higher site initiates a downhill relaxation to the lower site.
    This special outcome has no saddle and is never a rate. The same_basin
    predicate applies to this test. validate applies only to CI bands.
    With peak_first=True try a perpendicular relaxation at the top of the
    interpolation before optimizing the whole band. Still require a
    converged climbing band through both physical releases.
    The default pair budget covers a binary tree with the same split
    allowance as BandSettings. The first search follows the highest segment.
    Extra negative curvature can suggest a transverse probe. Only a resolved
    drop and a relaxed, distinct minimum justify splitting the path.
    If the first chemical search finds no link, one remaining pair slot
    can fund a full band with two more interior images on the same inputs.
    If a peak belongs to different minima,
    search only the missing intervals, up to max_links total pair searches.

    Each accepted link needs a converged CI mesh, midpoint audit, two downhill
    trajectories and physical endpoint checks. Provide validate for application
    chemistry checks and same_basin for extra identity checks after the MIC
    distance test. For a converged chemical CI band on the original pair,
    an explicit same_basin also allows a tighter downhill check on copies
    of loose endpoints. Both independent relaxations must reach the same
    minimum with preserved identity. Neither callback should modify its inputs. This geometric
    search does not classify a KMC channel or prove global optimality.
    save_link receives each checked link with its search number before
    the remaining gaps are attempted. Only the returned segments are in
    reaction order.
    """
    if type(peak_first) is not bool:
        raise ValueError("peak_first must be boolean")
    if type(max_links) is not int or max_links < 1:
        raise ValueError("max_links must be positive")
    if type(release_steps) is not int or release_steps < 1:
        raise ValueError("release_steps must be positive")
    opts = BandSettings(
        images=images,
        spring=spring,
        interpolation=interpolation,
        interval=interval,
        max_checks=max_checks,
        max_splits=max_splits,
        steps=steps,
        continuation_steps=0,
        fmax=fmax,
        pose_tol=pose_tol,
        prominence=prominence,
        max_gap=max_gap,
        switch_force=max(0.50, fmax),
        active_fraction=0.18,
        verify_mesh=True,
        repair_climb_gap=not diffusion,
        keep_stationary_peak=True,
        reuse_points=True,
        downhill_optimizer="spectral",
    )
    fixed = _fixed(initial)
    if (
        not np.array_equal(initial.numbers, final.numbers)
        or fixed != _fixed(final)
        or not np.array_equal(initial.pbc, final.pbc)
        or not np.allclose(initial.cell, final.cell, atol=1.0e-8, rtol=0)
        or not np.allclose(initial.positions[fixed], final.positions[fixed], atol=1.0e-7, rtol=0)
        or not all(np.isfinite(x.positions).all() for x in (initial, final))
    ):
        raise ValueError("Incompatible endpoints")
    ids = tuple(adsorbate_indices)
    if type(diffusion) is not bool or (diffusion and not ids):
        raise ValueError("A diffusion probe requires mobile adsorbate indices")
    if type(defer_site_moves) is not bool or (defer_site_moves and (diffusion or len(ids) < 2)):
        raise ValueError("defer_site_moves requires a bond search and at least two mobile atoms")
    if len(ids) != len(set(ids)) or any(
        isinstance(i, bool)
        or not isinstance(i, (int, np.integer))
        or not 0 <= i < len(initial)
        or i in fixed
        for i in ids
    ):
        raise ValueError("Expected distinct mobile adsorbate indices")

    def same(a, b):
        return _norm(_delta(a, b)) <= pose_tol and (same_basin is None or same_basin(a, b))

    start, end = [_snapshot(_measure(a, calculator)) for a in (initial, final)]
    if max(_norm(a.get_forces()) for a in (start, end)) > fmax:
        raise ValueError("Endpoint force exceeds tolerance")
    if same(start, end):
        return Connection("indistinguishable", [], [])
    downhill = None
    if diffusion:
        downhill = _diffusion_descent(
            start,
            end,
            ids,
            calculator,
            replace(opts, continuation_steps=release_steps),
            same,
            record,
        )
        if downhill is not None:
            if downhill.from_index == 0:
                start = downhill.path[-1]
            else:
                end = downhill.path[-1]
            if same(start, end):
                return Connection("downhill", [], [], downhill)
            # A nearer hollow can lie directly on the route to another
            # site. Keep its descent and solve the remaining barrier.
    attempted = []
    verified = []
    gaps = []

    def seen(a, b, pairs):
        return any((same(a, x) and same(b, y)) or (same(a, y) and same(b, x)) for x, y in pairs)

    def search(a, b, *, finer=False, from_release=False):
        if len(attempted) >= max_links or (not finer and seen(a, b, attempted)):
            gaps.append((a, b))
            return []
        change = _changed_bond(a, b, ids)
        use_hint = change is None and not diffusion and bond_hint is not None
        if use_hint:
            change = bond_hint(a, b)
        if defer_site_moves and attempted and not finer and change is None:
            # A missing edit is a scheduling hint only. Preserve this pair
            # for a full search without spending a slot or joining the ends.
            record(dict(stage="defer_site_move", pair=None, distance=_norm(_delta(a, b))))
            gaps.append((a, b))
            return []
        attempted.append((a, b))
        pair = len(attempted)
        detours = []
        vetoed = False
        checked_refit = False
        released_pair = None

        def log(row):
            record(dict(row, pair=pair))

        def candidate(label, q, v, *, band=None):
            nonlocal vetoed, bracket, checked_refit, released_pair
            log(dict(stage="attempt", method=label))
            result = _launch(
                q,
                v,
                bracket,
                replace(config, continuation_steps=release_steps),
                calculator,
                log,
                same=same,
                refine=band is None,
                fragment=ids if not diffusion and (change is not None or pair > 1) else (),
                on_detour=detours.append,
                first=(
                    min(
                        0.12,
                        0.3 * _norm(_delta(band.path[band.peak - 1], q)),
                        0.3 * _norm(_delta(q, band.path[band.peak + 1])),
                    )
                    if band is not None
                    else 0.09
                ),
            )
            if result is None:
                return None
            peak, traces = result
            # Eigenvectors have arbitrary sign. Trust actual basin matches
            # over the sign chosen from the approximate band tangent.
            if same(traces[0][-1], b) or same(traces[1][-1], a):
                traces.reverse()
                log(dict(stage="reverse_releases", method=label))
            # Only a converged CI path on the original inputs can use
            # this comparison. Never match remote minima via transitivity.
            compare = (
                a is start
                and b is end
                and band is not None
                and peak is q
                and change is not None
                and not diffusion
                and same_basin is not None
                and not same_basin(a, b)
                and all(
                    _norm(_delta(ref, image)) <= 1.0e-8 and same_basin(trace[-1], ref)
                    for ref, image, trace in zip((a, b), (band.path[0], band.path[-1]), traces)
                )
            )
            anchors = []
            for i, (ref, other, trace) in enumerate(((a, b, traces[0]), (b, a, traces[1]))):
                save_release(f"{pair}_{label}", i, trace)
                if same(trace[-1], other):
                    return None
                if same(trace[-1], ref):
                    anchors.append(ref)
                elif (
                    ref is end
                    and not diffusion
                    and gas_release is not None
                    and (same_basin is None or same_basin(trace[-1], ref))
                    and (branch := gas_release(ref, trace))
                ):
                    log(
                        dict(
                            stage="gas_release",
                            side=i,
                            distance=_norm(_delta(trace[-1], ref)),
                            samples=len(trace),
                            rebuild_samples=len(branch),
                        )
                    )
                    # A reconstruction ending at the original precursor
                    # must not double back from a point deeper in vacuum.
                    traces[i] = branch
                    anchors.append(ref)
                elif _norm(_delta(trace[-1], ref)) <= pose_tol:
                    # A failed identity predicate may not manufacture a nearby intermediate.
                    return None
                elif (
                    band is not None
                    and not same(band.path[-i], ref)
                    and same(trace[-1], band.path[-i])
                ):
                    # A split band may already end at this independently
                    # recovered basin. Retain its actual endpoints.
                    anchors.append(band.path[-i])
                else:
                    anchors.append(trace[-1])
            if compare and any(ref is not x for ref, x in zip((a, b), anchors)):
                for i, (ref, x) in enumerate(zip((a, b), anchors)):
                    if ref is x:
                        continue
                    check = _common_minimum(
                        ref,
                        x,
                        calculator,
                        replace(config, continuation_steps=release_steps),
                        same_basin,
                    )
                    if check is None:
                        break
                    samples, info = check
                    save_release(f"{pair}_{label}_endpoint", i, samples)
                    log(dict(info, side=i, method=label))
                    if not info["matched"]:
                        break
                else:
                    anchors = [a, b]
            if same(*anchors):
                return None
            # An open interval can fall back onto its parent's saddle in
            # reverse. Rebuilding it cannot extend the chain. Let the next
            # method try the missing interval without consuming a split.
            if seen(*anchors, verified):
                log(dict(stage="repeated_link", method=label))
                return None
            height = peak.get_potential_energy() - max(x.get_potential_energy() for x in anchors)
            if not height > 0:
                log(dict(stage="unresolved_peak", method=label, margin_eV=float(height)))
                return None
            if (
                band is None
                or peak is not q
                or any(_norm(_delta(x, band.path[-i])) > 1e-8 for i, x in enumerate(anchors))
            ):
                interrupted = []
                allow_check = not checked_refit and config.max_checks and config.max_splits
                band = _rebuild(
                    peak,
                    anchors,
                    traces,
                    calculator,
                    config,
                    log,
                    on_valley=interrupted.append if allow_check else None,
                )
                if interrupted:
                    # A failed reconstruction can still supply two settled
                    # minima. A fresh band between them need not retrace
                    # the same detour through the deeper valley. Never use
                    # the unrelaxed valley image as a new endpoint.
                    if (
                        a is start
                        and b is end
                        and not diffusion
                        and not vetoed
                        and len(attempted) < max_links
                        and not seen(*anchors, attempted)
                        and any(
                            _changed_bond(a, x, ids) and _changed_bond(x, b, ids) for x in anchors
                        )
                    ):
                        released_pair = tuple(anchors)
                        log(dict(stage="rebracket_releases", method=label))
                        return None
                    # Never transfer the old releases to a newly anchored
                    # peak. At most one such recheck per pair search.
                    checked_refit = True
                    [parent] = interrupted
                    [child] = run_anchored_neb(
                        parent.path,
                        calculator,
                        replace(config, start_climbing=True),
                        initial_springs=parent.springs,
                        record=log,
                    )
                    bracket = (child.path[0], child.path[-1])
                    if child.status == "converged":
                        return candidate(
                            "valley", child.path[child.peak], _tangent(child), band=child
                        )
                    if child.climb or child.status in {"stalled", "step_limit"}:
                        return candidate("valley_local", child.path[child.peak], _tangent(child))
                    return None
                if band is None:
                    return None
                # Check the energies on the final band after changing the endpoints.
                e = band.energies
                height = e[band.peak] - max(e[0], e[-1])
                if not height > 0:
                    log(dict(stage="unresolved_peak", method=label, margin_eV=float(height)))
                    return None
            if not validate(band):
                vetoed = True
                log(dict(stage="geometry_veto", method=label))
                return None
            for i in (0, len(band.path) - 1):
                _, escapes = _anchor_escape(
                    band,
                    i,
                    calculator,
                    replace(config, continuation_steps=release_steps),
                    log,
                    lambda *_: None,
                )
                if escapes:
                    vetoed = True
                    return None
            return band

        spacing = (0.5 if from_release else 0.8) * max_gap
        count = max(images, int(np.ceil(_norm(_delta(a, b)) / spacing)) - 1)
        if finer:
            count += 2
        try_peak_first = peak_first and not finer
        config = replace(opts, images=count)
        if use_hint and change is not None:
            log(dict(stage="graph_bond", atoms=list(change[:2])))
        log(dict(stage="search", images=count, changed_bond=change))
        accepted = None
        bracket = (a, b)
        aligned = _closest_band(a, b, seeds, same)
        if aligned:
            log(dict(stage="seed", images=len(aligned) - 2))
            [trial] = run_anchored_neb(
                aligned, calculator, replace(config, start_climbing=True), record=log
            )
            if trial.status == "converged":
                accepted = candidate(
                    "reused",
                    trial.path[trial.peak],
                    _tangent(trial),
                    band=trial if trial.label == "A" else None,
                )

        def pending():
            return accepted is None and not detours and released_pair is None

        if pending() and try_peak_first:
            seed = _interpolation_seed(a, b, config, calculator, log, True)
            if seed is not None:
                accepted = candidate("plane", *seed)
        if pending():
            if change is not None:
                config = replace(
                    config,
                    bond_precon=True,
                    fit_active=True,
                    alpha=12.0,
                    maxstep=0.085,
                    active_fraction=0.12,
                    climb_hold=2,
                    handoff_on_stall=not diffusion,
                    stagnation_steps=12,
                    switch_force=max(0.30, fmax),
                )
            [leaf] = run_anchored_neb([a, b], calculator, config, record=log)
            if leaf.label != "A":
                # A split already relaxed the two anchors of the highest
                # segment. Keep that interval for subsequent corrections.
                # The original a,b still determine any missing connections.
                bracket = (leaf.path[0], leaf.path[-1])
                log(
                    dict(
                        stage="local_bracket",
                        label=leaf.label,
                        energies=[float(leaf.energies[i]) for i in (0, -1)],
                    )
                )
            if (
                leaf.status in {"step_limit", "stalled"}
                and leaf.climb
                and leaf.label == "A"
                and _norm(leaf.path[leaf.peak].get_forces()) <= fmax
            ):
                log(dict(stage="restart_flanks", peak=leaf.peak))
                restarted = _refit(leaf.path, leaf.peak, leaf.springs, calculator, config, log)
                if restarted is not None:
                    leaf = restarted
            if leaf.status == "converged":
                accepted = candidate(
                    "tangent",
                    leaf.path[leaf.peak],
                    _tangent(leaf),
                    band=leaf,
                )
            elif leaf.climb or (change is not None and leaf.status in {"stalled", "step_limit"}):
                log(
                    dict(
                        stage="handoff",
                        label=leaf.label,
                        reason=leaf.status,
                        peak=leaf.peak,
                        fmax=leaf.fmax,
                        climb=leaf.climb,
                    )
                )
                accepted = candidate("local", leaf.path[leaf.peak], _tangent(leaf))

        if pending():
            # Independent starts do not inherit any failed optimizer history.
            for label in ("plane", "interpolation"):
                if label == "plane" and try_peak_first and bracket[0] is a:
                    continue
                seed = _interpolation_seed(*bracket, config, calculator, log, label == "plane")
                if seed is None:
                    continue
                method = label if bracket[0] is a else "bracket_" + label
                accepted = candidate(method, *seed)
                if not pending():
                    break
        if released_pair is not None:
            x, y = released_pair
            # Prioritize the interval containing the original summit, but
            # return the final chain in reaction order. All searches use
            # the same global pair budget and require fresh verification.
            middle = search(x, y, from_release=True)
            left = search(a, x, from_release=True) if x is not a else []
            right = search(y, b, from_release=True) if y is not b else []
            return left + middle + right
        if detours:
            # Both adjacent barriers must still be optimized independently.
            [trace] = detours
            save_release(f"{pair}_detour", 0, trace)
            middle = trace[-1]
            return search(a, middle) + search(middle, b)
        if accepted is None:
            # A stalled original chemical interval can be under-resolved.
            # Spend at most one pair slot on a fresh discretization. Never
            # let a retry evade a geometry veto or replace either endpoint.
            if (
                pair == 1
                and max_links > 1
                and change is not None
                and not diffusion
                and not vetoed
                and len(seeds) == 0
            ):
                log(dict(stage="refine_original", images=count + 2))
                return search(a, b, finer=True)
            gaps.append((a, b))
            return []
        x, y = accepted.path[0], accepted.path[-1]
        verified.append((x, y))
        save_link(pair, accepted)
        log(dict(stage="verified", left_gap=not same(a, x), right_gap=not same(y, b)))
        left = search(a, x) if not same(a, x) else []
        right = search(y, b) if not same(y, b) else []
        return left + [accepted] + right

    pieces = search(start, end)
    if gaps:
        return Connection("incomplete", pieces, gaps, downhill)
    direct = len(pieces) == 1 and downhill is None
    return Connection("direct" if direct else "via_minima", pieces, [], downhill)
