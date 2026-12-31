"""NEB with explicit, independently relaxed intermediate endpoints.

This API returns the selected segment or all ordered segments. It never assigns a shortened path's peak
to the original pair of minima or installs an unverified rate in KMC.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.data import covalent_radii
from ase.geometry import find_mic
from ase.mep import NEB
from ase.optimize import FIRE, LBFGS, MDMin
from scipy.signal import find_peaks

from ogkmc.io.atoms import copy_atoms_with_results
from ogkmc.sites.stability.band_eval import BandImageCalculator
from ogkmc.sites.stability.neb import make_neb_band


@dataclass(frozen=True)
class BandSettings:
    """Controls for an anchored search, in eV and Å.

    A supplied path sets the initial image count. `images` sets the number
    of interior frames on fresh bands and children. `steps` is per stage
    and segment. `continuation_steps` reserves extra steps per stage
    for a final FIRE continuation after fast attempts run out of steps.
    It stops after `stagnation_steps` without a lower force residual.
    With `early_minima`, a direct peak rescued by continuation must also
    relax back to its two anchors from opposite sides of the final tangent.
    `max_checks` and `max_splits` bound the entire search.
    `climb_hold` counts consecutive ordinary evaluations with the same
    highest image and a residual at or below `switch_force`. `refine_peak`
    inserts two images and repeats that gate before climbing. A supplied
    CI restart bypasses both on the original band only. With
    `keep_stationary_peak`, a near-stationary parent peak can seed the
    selected child and stay fixed while its neighbors relax. Final force
    and spacing checks always apply. With dynamic relaxation a positive
    `active_fraction` pauses images below that fraction of the largest
    residual or below the force tolerance. Tangents and residuals are
    recomputed for every image at every step. `bond_precon` damps the
    stretch component of Anderson and descent steps for short light-atom bonds.
    `reuse_points` transfers exact single points within this run when
    restarting a segment, keeping a peak or relaxing a valley. The
    experimental `fit_active` option fits only the active equations
    and clears the Anderson history whenever that set changes. During
    climbing, frequent resets without progress switch the fit to the
    whole band. Converged neighbors can still pause. With
    `peak_recovery`, a stalled climb near tolerance gets one local
    restart. The complete band must still pass all force and mesh checks.
    `early_minima` tests the two neighbors of a stretched climbing
    image for distinct basins. A changed bracket is rebuilt from its
    minima, then checked by independently relaxing both flanks.
    `efficient_minima` skips energy logging in the independent relaxations
    and preconditions the downhill flank steps. The stopping force and
    the rules for accepting a new endpoint stay unchanged. With
    `handoff_on_stall`, return the best evaluated band in the current phase
    for an independent correction after `stagnation_steps` without progress. With early
    minima and a continuation allowance, screen the anchors of a stalled
    climb before a long continuation and screen fast direct candidates
    before accepting them. With
    `reuse_curvature`, each side retains its own recent L-BFGS pairs for
    confirmation, with a common background stiffness and a shorter step cap.
    With `optimizer="sd"`, move along the projected NEB force by
    `1 / alpha`, capped at `maxstep` per atom. `"spectral"` adapts
    that scale using the latest positive secant curvature. Both use
    the same physical force and mesh checks as the other optimizers.
    With `relax_before_split`, inspect a fresh ordinary band at the first
    interval or the climb handoff, whichever comes first. Evaluated CI
    restarts still check for valleys immediately.
    With `repair_climb_gap`, bisect stretched intervals once per segment
    during a climb, then repeat ordinary relaxation before climbing again.
    The first attempt, retries and FIRE continuation share that allowance.
    `downhill_optimizer` independently selects the final two releases
    for rescued direct paths. Its experimental `"spectral"` setting
    uses energy backtracking before a limited-memory basin relaxation.
    """

    images: int = 3
    spring: float = 3.0
    optimizer: str = "anderson"
    alpha: float = 20.0
    maxstep: float = 0.10
    interpolation: str = "idpp"
    switch_force: float = 0.35
    fmax: float = 0.05
    steps: int = 60
    dynamic: bool = True
    start_climbing: bool = False
    retry: bool = False
    refine_on_retry: bool = True
    verify_mesh: bool = False
    tighten_nearby: bool = False
    max_gap: float = 1.15
    prominence: float = 0.025
    interval: int = 5
    max_splits: int = 6
    max_checks: int = 16
    pose_tol: float = 0.25
    scope: str = "highest"
    climb_hold: int = 1
    refine_peak: bool = False
    keep_stationary_peak: bool = False
    active_fraction: float = 0.0
    bond_precon: bool = False
    reuse_points: bool = False
    fit_active: bool = False
    peak_recovery: bool = False
    early_minima: bool = False
    efficient_minima: bool = False
    reuse_curvature: bool = False
    continuation_steps: int = 0
    stagnation_steps: int = 100
    handoff_on_stall: bool = False
    relax_before_split: bool = False
    repair_climb_gap: bool = False
    downhill_optimizer: str = "fire"

    @classmethod
    def efficient(
        cls, *, start_climbing: bool = False, reuse_curvature: bool = False
    ) -> BandSettings:
        """Use cheaper downhill checks, optionally transferring same-side curvature."""
        return replace(
            cls.adaptive(start_climbing=start_climbing),
            efficient_minima=True,
            reuse_curvature=reuse_curvature,
        )

    @classmethod
    def adaptive(cls, *, start_climbing: bool = False) -> BandSettings:
        """Probe a widening climb before spending the full CI step budget."""
        return replace(cls.robust(start_climbing=start_climbing), early_minima=True)

    @classmethod
    def robust(cls, *, start_climbing: bool = False) -> BandSettings:
        """One shared surface policy. Reserve start_climbing for CI restarts."""
        return cls(
            steps=45,
            retry=True,
            verify_mesh=True,
            keep_stationary_peak=True,
            reuse_points=True,
            start_climbing=start_climbing,
            switch_force=0.50,
            active_fraction=0.18,
            refine_on_retry=False,
            peak_recovery=True,
        )

    @classmethod
    def fast(cls, *, stiff_bonds: bool = False, start_climbing: bool = False) -> BandSettings:
        """Trial preset for short surface bands with a final midpoint probe.

        Use stiff_bonds for short X–H bonds such as O–H in the Pd study.
        Only use start_climbing with a previously prepared climbing band.
        """
        return cls(
            steps=45,
            retry=True,
            verify_mesh=True,
            keep_stationary_peak=True,
            reuse_points=True,
            start_climbing=start_climbing,
            alpha=9.0 if stiff_bonds else 20.0,
            maxstep=0.085 if stiff_bonds else 0.1,
            switch_force=0.35 if stiff_bonds else 0.70,
            active_fraction=0.32 if stiff_bonds else 0.18,
            bond_precon=stiff_bonds,
        )

    def __post_init__(self):
        if type(self.active_fraction) not in (int, float) or not 0 <= self.active_fraction < 1:
            raise ValueError("active_fraction must be in [0, 1)")
        if self.active_fraction and not self.dynamic:
            raise ValueError("active_fraction requires dynamic relaxation")
        if self.fit_active and (not self.dynamic or self.optimizer != "anderson"):
            raise ValueError("fit_active requires dynamic Anderson mixing")
        if self.bond_precon and self.optimizer not in {"anderson", "sd", "spectral"}:
            raise ValueError("bond_precon requires Anderson mixing or projected descent")
        if self.peak_recovery and not self.verify_mesh:
            raise ValueError("peak_recovery requires verify_mesh")
        if self.early_minima and (self.scope != "highest" or not self.verify_mesh):
            raise ValueError("early_minima requires highest scope and verify_mesh")
        if self.reuse_curvature and not (self.early_minima and self.efficient_minima):
            raise ValueError("reuse_curvature requires efficient_minima and early_minima")
        if self.scope not in {"highest", "all"}:
            raise ValueError("scope must be highest or all")
        for key in (
            "images",
            "interval",
            "steps",
            "climb_hold",
            "max_splits",
            "max_checks",
            "continuation_steps",
            "stagnation_steps",
        ):
            value = getattr(self, key)
            minimum = 0 if key in {"max_splits", "max_checks", "continuation_steps"} else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"Invalid {key}")
        for key in (
            "alpha",
            "spring",
            "maxstep",
            "switch_force",
            "fmax",
            "max_gap",
            "prominence",
            "pose_tol",
        ):
            value = getattr(self, key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"Invalid {key}")
        if self.interpolation not in {"linear", "idpp"}:
            raise ValueError("Unknown interpolation")
        if self.optimizer not in {"lbfgs", "fire", "example", "anderson", "sd", "spectral"}:
            raise ValueError("Unknown optimizer")
        if self.downhill_optimizer not in {"fire", "spectral"}:
            raise ValueError("Unknown downhill optimizer")
        if any(
            type(v) is not bool
            for v in (
                self.retry,
                self.dynamic,
                self.start_climbing,
                self.refine_on_retry,
                self.verify_mesh,
                self.tighten_nearby,
                self.refine_peak,
                self.keep_stationary_peak,
                self.bond_precon,
                self.reuse_points,
                self.fit_active,
                self.handoff_on_stall,
                self.relax_before_split,
                self.repair_climb_gap,
                self.peak_recovery,
                self.early_minima,
                self.efficient_minima,
                self.reuse_curvature,
            )
        ):
            raise ValueError("Band flags must be boolean")


@dataclass
class Segment:
    """One saved band. Only a converged leaf supplies a candidate barrier."""

    label: str
    status: str
    path: list[Atoms]
    fmax: float
    peak: int
    climb: bool
    springs: list[float] | None = None
    original_pair_rechecked: bool = False
    # A rollback can save a different geometry from the one that tripped
    # the guard. Retain that interval's left image and actual displacement.
    failed_gap: tuple[int, float] | None = None

    @property
    def energies(self):
        return np.array([im.get_potential_energy() for im in self.path])


def _delta(a, b):
    d = b.positions - a.positions
    return find_mic(d, a.cell, a.pbc)[0] if a.pbc.any() else d


def _norm(vectors):
    return float(np.linalg.norm(vectors, axis=-1).max())


def _fixed(im):
    if any(not isinstance(c, FixAtoms) for c in im.constraints):
        raise ValueError("Only FixAtoms constraints are supported")
    return sorted({int(i) for c in im.constraints for i in c.index})


def _bond_step(image, step, beta):
    """Damp stiff stretches while preserving translation and transverse motion.

    Use a diagonal background plus rank-one springs on short light-atom
    bonds. Solve only the small contact system via the Woodbury identity.
    This changes the search direction, never the residual used to stop.
    """
    ids = np.flatnonzero(image.numbers <= 18)
    if len(ids) < 2:
        return
    i, j = np.triu_indices(len(ids), k=1)
    d = image.positions[ids[i]] - image.positions[ids[j]]
    if image.pbc.any():
        d = find_mic(d, image.cell, image.pbc)[0]
    length = np.linalg.norm(d, axis=1)
    radii = covalent_radii[image.numbers[ids]]
    ratio = length / (radii[i] + radii[j])
    keep = (length > 1e-7) & (ratio < 1.42)
    if not keep.any():
        return
    k = 40.0 * np.exp(np.clip(-7.0 * (ratio[keep] - 1.0), -4.0, 1.0))
    direction = d[keep] / length[keep, None]
    gradients = np.zeros((len(k), len(ids), 3))
    rows = np.arange(len(k))
    gradients[rows, i[keep]] = direction
    gradients[rows, j[keep]] = -direction
    gradients[:, np.isin(ids, _fixed(image))] = 0
    D = gradients.reshape(len(k), -1)
    A = D @ D.T + np.diag(1.0 / (beta * k))
    change = D.T @ np.linalg.solve(A, D @ step[ids].ravel())
    step[ids] -= change.reshape(-1, 3)


class _ForceOnlyLBFGS(LBFGS):
    """Avoid ASE's force-consistent energy query even with a null logfile."""

    def log(self, *args, **kwargs):
        pass


def _relax_flank(
    candidate,
    target,
    limit,
    *,
    alpha=6.0,
    heavy_alpha=15.0,
    maxstep=0.18,
    history=None,
    downhill_from=None,
    backtrack=False,
):
    """L-BFGS on physical forces with a bond-aware initial inverse Hessian.

    Start each release from the actual neighboring image. History defaults
    to empty and can be supplied separately for curvature-transfer trials.
    Retain only positive curvature pairs. Cap the largest atomic displacement
    and apply the original constraints on every step.
    """
    if history is None:
        history = []
    previous = None
    halvings = 0
    for step in range(limit + 1):
        force = candidate.get_forces()
        if not np.isfinite(force).all():
            raise ValueError("Nonfinite flank force")
        if downhill_from is not None:
            energy = float(candidate.get_potential_energy())
            if not np.isfinite(energy):
                raise ValueError("Nonfinite downhill energy")
            if energy > downhill_from:
                if backtrack and previous is not None and step < limit and halvings < 8:
                    # Retry the same direction from the last accepted point.
                    # The rejected trial consumes a step but supplies no secant.
                    candidate.set_positions(0.5 * (previous[0] + candidate.positions))
                    halvings += 1
                    continue
                return False, step
            halvings = 0
            downhill_from = energy
        if _norm(force) < target:
            return True, step
        if step == limit:
            return False, step
        positions = candidate.get_positions()
        if previous is not None:
            displacement = positions - previous[0]
            change = previous[1] - force
            curvature = float((displacement * change).sum())
            if curvature > 1e-6 * np.linalg.norm(displacement) * np.linalg.norm(change):
                history.append((displacement, change, curvature))
                del history[:-16]
        direction = force.copy()
        weights = []
        for s, y, sy in reversed(history):
            weight = (s * direction).sum() / sy
            direction -= weight * y
            weights.append(weight)
        # Softer background for light atoms, stiffer for the metal, plus
        # springs along short covalent bonds. Units of curvature are eV/Å².
        direction /= alpha
        if heavy_alpha != alpha:
            direction[candidate.numbers > 18] *= alpha / heavy_alpha
        _bond_step(candidate, direction, 1.0 / alpha)
        for (s, y, sy), weight in zip(history, reversed(weights)):
            direction += s * (weight - (y * direction).sum() / sy)
        if not np.isfinite(direction).all():
            raise ValueError("Nonfinite downhill step")
        direction *= min(1.0, maxstep / max(_norm(direction), 1e-12))
        previous = positions, force
        candidate.set_positions(positions + direction)


class _Anderson:
    """Regularized Anderson mixing on the NEB force residual.

    The climbing force field is not conservative. Fit its local response
    without the positive-curvature assumption of minimization algorithms.
    """

    def __init__(self, neb, settings):
        self.neb = neb
        self.beta = 1.0 / settings.alpha
        self.limit = settings.maxstep
        self.precondition = settings.bond_precon
        self.history = []
        self.peak = None
        self.held = None
        self.moving = None

    def step(self, held=None, active=None):
        f = self.neb.get_forces().ravel()
        x = self.neb.get_positions().ravel()
        if held != self.held:
            self.history.clear()
            self.held = held
        if held is not None:
            # The fixed peak cannot respond to its spring force. Including
            # that residual in the secant fit can destabilize both neighbors.
            f.reshape(len(self.neb.images) - 2, -1)[held - 1] = 0
        if active is not None:
            # A paused neighbor can have a nonzero spring residual even
            # when the moving images are at a root. Fit only the equations
            # we can change, restarting on a change of free variables.
            if tuple(active) != self.moving:
                self.history.clear()
                self.moving = tuple(active)
            f.reshape(len(active), -1)[~active] = 0
        if self.neb.climb and self.neb.imax != self.peak:
            self.history.clear()
            self.peak = self.neb.imax
        self.history.append((x, f))
        self.history = self.history[-13:]
        dx = self.beta * f
        secant = None
        if len(self.history) > 1:
            s, y = np.diff(np.stack(self.history), axis=0).transpose(1, 2, 0)
            # Penalize large coefficients, even if the most recent secant
            # has negligible length or two steps are collinear.
            scale = np.maximum(np.linalg.norm(y, axis=0), 0.1 * np.linalg.norm(f))
            coeff = np.linalg.lstsq(
                np.vstack((y, 0.025 * np.diag(scale))),
                np.r_[f, np.zeros(len(scale))],
                rcond=1.0e-9,
            )[0]
            if self.precondition:
                dx -= self.beta * (y @ coeff)
                secant = s @ coeff
            else:
                dx -= (s + self.beta * y) @ coeff
        if self.precondition:
            for im, part in zip(self.neb.images[1:-1], dx.reshape(len(self.neb.images) - 2, -1, 3)):
                _bond_step(im, part, self.beta)
            if secant is not None:
                dx -= secant
        dx *= min(1.0, self.limit / max(1.0e-12, _norm(dx.reshape(-1, 3))))
        self.neb.set_positions((x + dx).reshape(-1, 3))


class _ProjectedDescent:
    """Capped force steps, optionally with a safeguarded Barzilai–Borwein scale."""

    def __init__(self, neb, settings):
        self.neb = neb
        self.beta = 1.0 / settings.alpha
        self.limit = settings.maxstep
        self.spectral = settings.optimizer == "spectral"
        self.precondition = settings.bond_precon
        self.previous = None

    def step(self, forces, active):
        x = self.neb.get_positions()
        f = forces.copy()
        f[~active] = 0
        f = f.reshape(x.shape)
        scale = self.beta
        if self.spectral:
            # A new peak or moving set changes the equations. Never mix
            # secants across them, or across the ordinary-to-CI switch.
            key = (self.neb.imax if self.neb.climb else None, tuple(active))
            if self.previous is not None and self.previous[0] == key:
                _, old_x, old_f = self.previous
                s = x - old_x
                y = old_f - f
                curvature = float(np.sum(s * y))
                if curvature > 0:
                    scale = np.clip(np.sum(s * s) / curvature, self.beta / 4, self.beta * 4)
            self.previous = key, x, f
        if not self.precondition:
            scale = min(scale, self.limit / max(1.0e-12, _norm(f)))
            self.neb.set_positions(x + scale * f)
            return
        dx = scale * f
        for image, part in zip(self.neb.images[1:-1], dx.reshape(forces.shape)):
            _bond_step(image, part, scale)
        dx *= min(1.0, self.limit / max(1.0e-12, _norm(dx)))
        self.neb.set_positions(x + dx)


def _optimizer(neb, settings):
    if settings.optimizer in {"sd", "spectral"}:
        return _ProjectedDescent(neb, settings)
    if settings.optimizer == "anderson":
        return _Anderson(neb, settings)
    if settings.optimizer == "lbfgs":
        return LBFGS(neb, alpha=settings.alpha, maxstep=settings.maxstep, logfile=os.devnull)
    if settings.optimizer == "fire":
        return FIRE(neb, dt=0.10, dtmax=0.30, maxstep=settings.maxstep, logfile=os.devnull)
    if settings.optimizer == "example":
        if neb.climb:
            return MDMin(neb, dt=0.05, maxstep=0.01, logfile=os.devnull)
        return FIRE(
            neb, dt=0.025, dtmax=0.25, maxstep=0.05, downhill_check=True, logfile=os.devnull
        )
    raise ValueError("Unknown optimizer")


def _bisect_intervals(neb, intervals):
    """Bisect selected intervals while preserving the previous spring tension."""
    images = [neb.images[0]]
    springs = []
    for i, k in enumerate(neb.k):
        left, right = neb.images[i : i + 2]
        if i in intervals:
            mid = left.copy()
            mid.set_positions(left.positions + 0.5 * _delta(left, right))
            images.append(mid)
            springs.extend([2 * k, 2 * k])
        else:
            springs.append(k)
        images.append(right)
    return images, springs


def _focus(neb, calculator):
    """Halve only the intervals bracketing the peak."""
    images, springs = _bisect_intervals(neb, (neb.imax - 1, neb.imax))
    # Existing images retain their per-image calculators and single points.
    for im in images[1:-1]:
        if im.calc is None:
            im.calc = BandImageCalculator(calculator)
    return NEB(images, k=springs, method="improvedtangent", climb=False)


def _optimize(
    path,
    calculator,
    settings,
    label,
    inspect,
    record,
    *,
    restart_ci=False,
    springs=None,
    stationary=None,
    check_flanks=None,
    continuing=False,
    assess_only=False,
    repaired_segments: set[str] | None = None,
):
    """Return the last evaluated band and an optional accepted split."""
    if repaired_segments is None:
        # A standalone re-fit on the original endpoints has its own label.
        repaired_segments = set()
    neb, images = make_neb_band(
        path[0],
        path[-1],
        n_images=len(path) - 2 if len(path) > 2 else settings.images,
        interpolation=settings.interpolation,
        spring_k=settings.spring,
        climb=False,
        calculator=calculator,
        frozen_indices=_fixed(path[0]),
        initial_path=path if len(path) > 2 else None,
        cache_images=True,
    )
    if springs is not None:
        neb.k = springs
    # Sharing a single ASE calculator directly causes repeated evaluations
    # of unchanged poses during force, energy and convergence queries.
    # External results were stripped at entry. Only a snapshot made by
    # this search can supply an unchanged interior point here.
    indices = range(len(path)) if settings.reuse_points and len(path) > 2 else (0, -1)
    for index in indices:
        src = path[index]
        if src.calc is None:
            continue
        images[index].calc.store(
            images[index], src.get_potential_energy(), src.get_forces(apply_constraint=False)
        )

    def result(status):
        return Segment(
            label,
            status,
            [copy_atoms_with_results(im) for im in images],
            fmax,
            int(neb.imax),
            bool(neb.climb),
            list(neb.k),
        )

    phases = ["climb"] if restart_ci else ["ordinary", "climb"]
    if settings.refine_peak and not restart_ci:
        phases.insert(1, "focus")
    for phase in phases:
        if phase == "focus":
            record(dict(label=label, insert_around=int(neb.imax), added=2))
            if stationary is not None:
                stationary += 1
            neb = _focus(neb, calculator)
            images = neb.images
        climb = phase == "climb"
        target = settings.fmax if climb else settings.switch_force
        neb.climb = climb
        opt = _optimizer(neb, settings)
        fit_active = settings.fit_active
        active_fraction = settings.active_fraction
        recent = []
        best = None
        last_peak = None
        streak = 0
        limit = 0 if assess_only else settings.steps
        for step in range(limit + 1):
            forces = neb.get_forces().reshape(len(images) - 2, -1, 3)
            energies = neb.energies.copy()
            if not np.isfinite(forces).all() or not np.isfinite(energies).all():
                raise ValueError("Nonfinite band energy or force")
            residuals = np.linalg.norm(forces, axis=-1).max(axis=1)
            # Reflection preserves the full force norm, but can change the
            # maximum *atomic* norm when the tangent spans several atoms.
            physical = _norm(images[neb.imax].get_forces())
            # A re-gridded child would otherwise drag an already stationary
            # parent peak downhill via the new springs. Hold it only while
            # it remains highest and independently passes the force check.
            if stationary != neb.imax or physical > settings.fmax:
                stationary = None
            if stationary is not None and not climb:
                residuals[stationary - 1] = physical
            if climb:
                residuals[neb.imax - 1] = max(residuals[neb.imax - 1], physical)
            fmax = float(residuals.max())
            gaps = [_norm(_delta(a, b)) for a, b in zip(images, images[1:])]
            gap = max(gaps)
            if last_peak != neb.imax or fmax > target:
                streak = 0
            if fmax <= target:
                streak += 1
            last_peak = neb.imax
            freeze_at = settings.fmax * 0.7
            if active_fraction:
                freeze_at = max(min(settings.fmax, target), active_fraction * fmax)
            held = stationary
            if held is not None and climb and residuals[held - 1] > settings.fmax:
                held = None
            active = residuals >= freeze_at if settings.dynamic else np.ones(len(residuals), bool)
            if held is not None:
                active[held - 1] = False
            if (
                climb
                and fit_active
                and isinstance(opt, _Anderson)
                and fmax > target
                and step < limit
            ):
                # Resetting the mixer every step reduces it to plain descent.
                # A fixed set of equations lets the secants accumulate even
                # when individual neighbors keep crossing the freeze threshold.
                recent.append((active.tobytes(), fmax))
                recent = recent[-9:]
                if len(recent) == 9:
                    changes = sum(x[0] != y[0] for x, y in zip(recent, recent[1:]))
                    before = min(f for _, f in recent[:5])
                    after = min(f for _, f in recent[5:])
                    if changes >= 4 and after >= 0.8 * before:
                        fit_active = False
                        active_fraction = 0.0
                        opt = _optimizer(neb, replace(settings, alpha=max(25.0, settings.alpha)))
                        record(dict(stage="stable_fit", label=label, changes=changes, fmax=fmax))
            record(
                dict(
                    label=label,
                    phase=phase,
                    stationary=stationary,
                    streak=streak,
                    step=step,
                    climb=climb,
                    fmax=fmax,
                    gap=gap,
                    energies=energies.tolist(),
                    peak=int(neb.imax),
                    physical=physical,
                    residuals=residuals.tolist(),
                    active=active.tolist(),
                )
            )
            if gap > settings.max_gap:
                # An initially resolved mesh can stretch as the summit moves.
                # Keep every sampled bend and never accept a stretched mesh.
                # A repair during continuation spends only its remaining steps
                # per stage and keeps the continuation's stagnation check.
                remaining = settings.steps - step if continuing else settings.steps
                if (
                    settings.repair_climb_gap and climb and step and remaining > 0
                    and gap <= 2 * settings.max_gap and label not in repaired_segments
                ):
                    repaired_segments.add(label)
                    intervals = [i for i, width in enumerate(gaps) if width > settings.max_gap]
                    refined, new_springs = _bisect_intervals(neb, intervals)
                    record(
                        dict(label=label, stage="repair_climb_gap", intervals=intervals, gap=gap)
                    )
                    return _optimize(
                        refined,
                        calculator,
                        replace(settings, refine_peak=False, steps=remaining),
                        label,
                        inspect,
                        record,
                        springs=new_springs,
                        check_flanks=check_flanks,
                        continuing=continuing,
                        repaired_segments=repaired_segments,
                    )
                failed = best or result("excessive_gap")
                failed.status = "excessive_gap"
                failed.failed_gap = (gaps.index(gap), gap)
                return failed, None
            ready = streak >= (1 if climb else settings.climb_hold)
            check_now = step % settings.interval == 0 and (
                step > 0 or climb or not settings.relax_before_split
            )
            if ready or step == limit or check_now:
                valleys = find_peaks(-energies, prominence=settings.prominence)[0]
                if len(valleys):
                    split = inspect(images, valleys, label, int(neb.imax))
                    if split:
                        return result("split"), split
                    if ready and climb:
                        return result("unresolved_valley"), None
                elif (
                    check_flanks is not None
                    and climb
                    and 1 < neb.imax < len(images) - 2
                    and (
                        (step == 0 and not restart_ci)
                        or (
                            step >= settings.interval
                            and settings.fmax < physical <= fmax <= 3 * settings.fmax
                        )
                    )
                    and energies[neb.imax] > max(energies[0], energies[-1]) + settings.prominence
                    and min(energies[neb.imax] - energies[j] for j in (neb.imax - 1, neb.imax + 1))
                    >= settings.prominence
                ):
                    width = max(gaps[neb.imax - 1 : neb.imax + 1])
                    split = check_flanks(images, label, int(neb.imax), width, entry=step == 0)
                    if split:
                        return result("split"), split
            if ready:
                break
            if settings.retry or continuing or settings.handoff_on_stall:
                if best is None or fmax < best.fmax:
                    best = result("step_limit")
                    best_step = step
                elif step - best_step >= (
                    settings.stagnation_steps if continuing or settings.handoff_on_stall else 12
                ) or (not continuing and settings.retry and fmax > max(1.0, 4 * best.fmax)):
                    best.status = "stalled"
                    return best, None
            if step == limit:
                return best or result("step_limit"), None
            if not active.any() and streak:
                # All positions would be frozen. Avoid an optimizer update
                # at zero displacement (undefined L-BFGS curvature).
                continue
            before = [im.positions.copy() for im in images[1:-1]]
            if isinstance(opt, _ProjectedDescent):
                opt.step(forces, active)
            elif isinstance(opt, _Anderson):
                opt.step(held, active if fit_active else None)
            else:
                opt.step()
            # Recheck all residuals next step, including the changed tangents.
            for im, old, move in zip(images[1:-1], before, active):
                if not move:
                    im.positions[:] = old
            if not all(np.isfinite(im.positions).all() for im in images):
                raise ValueError("Invalid optimizer step")
    if energies[neb.imax] <= max(energies[0], energies[-1]) + 0.001:
        return result("unresolved_peak"), None
    return result("converged"), None


def _midpoint(a, b, calculator):
    frame = a.copy()
    frame.set_positions(a.positions + 0.5 * _delta(a, b))
    frame.calc = calculator
    raw = frame.get_forces(apply_constraint=False)
    energy = frame.get_potential_energy()
    if not np.isfinite(energy) or not np.isfinite(raw).all():
        raise ValueError("Nonfinite midpoint energy or force")
    return copy_atoms_with_results(frame, energy=energy, forces=raw)


def _anchor_escape(segment, index, calculator, settings, record, save_minimum):
    """Look for a downhill escape from one force-converged anchor.

    A six-coordinate force difference only selects a trial direction.
    Withhold the path only after a small downhill displacement continues
    monotonically to a distinct, lower, force-converged pose. A null result
    says nothing about stability outside the tested direction.
    """
    anchor = segment.path[index]
    motion = np.linalg.norm(_delta(anchor, segment.path[segment.peak]), axis=1)
    motion[_fixed(anchor)] = 0.0
    ids = np.argsort(motion)[-2:]
    ids = ids[motion[ids] > 1e-8]
    if not len(ids):
        return False, False

    def displaced(step):
        trial = anchor.copy()
        trial.positions[ids] += step
        trial.calc = BandImageCalculator(calculator)
        return trial

    force = anchor.get_forces()[ids]
    h = 0.005
    columns = []
    for axis in np.eye(3 * len(ids)):
        probe = displaced(h * axis.reshape(-1, 3))
        columns.append((force - probe.get_forces()[ids]).ravel() / h)
    response = np.asarray(columns)
    if not np.isfinite(response).all():
        raise ValueError("Nonfinite endpoint response")
    values, modes = np.linalg.eigh((response + response.T) / 2)
    row = dict(
        label=segment.label,
        endpoint_probe=index,
        atoms=ids.tolist(),
        curvature=float(values[0]),
        accepted=False,
    )
    if values[0] >= 0:
        record(row)
        return False, False

    mode = modes[:, 0].reshape(-1, 3)
    offset = min(0.12, 0.5 * settings.pose_tol) * mode / _norm(mode)
    pair = [displaced(-offset), displaced(offset)]
    energy = anchor.get_potential_energy()
    shifts = [float(trial.get_potential_energy() - energy) for trial in pair]
    if not np.isfinite(shifts).all():
        raise ValueError("Nonfinite endpoint displacement energy")
    row["energy_changes"] = shifts
    if min(shifts) >= 0:
        record(row)
        return False, False

    candidate = pair[int(np.argmin(shifts))]
    done, steps = _relax_flank(
        candidate,
        min(0.0025, settings.fmax * 0.05),
        min(85, settings.continuation_steps),
        alpha=8.0,
        heavy_alpha=8.0,
        maxstep=0.075,
        downhill_from=energy,
    )
    distance = _norm(_delta(anchor, candidate))
    drop = float(energy - candidate.get_potential_energy())
    escaped = bool(done and distance > settings.pose_tol and drop > settings.prominence)
    record(
        dict(
            **row,
            relax_steps=steps,
            anchor_distance=distance,
            drop=drop,
            fmax=_norm(candidate.get_forces()),
            escaped=escaped,
        )
    )
    if escaped:
        save_minimum(segment.label + "_escape", index, copy_atoms_with_results(candidate))
    return True, escaped


def _spectral_release(trial, summit, target, limit, *, anchor, pose_tol, prominence):
    """Follow physical forces from a displaced summit, without spring forces.

    Only use the latest displacement to scale the force. Keep a short
    displacement cap while descending, then start a fresh L-BFGS history
    once close to a basin. Count rejected trials against the step budget.
    """
    previous = None
    step = 0
    while True:
        f = trial.get_forces()
        energy = float(trial.get_potential_energy())
        if not np.isfinite(f).all() or not np.isfinite(energy):
            raise ValueError("Nonfinite downhill check")
        if energy >= summit:
            return False, step
        force = _norm(f)
        # A tiny gradient close to a flat summit is inconclusive. Refine
        # the same point without a new kick or any force toward the anchor.
        shallow = (
            force <= 2 * target
            and summit - energy < prominence
            and _norm(_delta(anchor, trial)) > pose_tol
        )
        if force < target and not shallow:
            return True, step
        if step == limit:
            return False, step
        if shallow or (force < 0.18 and summit - energy > 0.010):
            # This is the final optimizer on this descent. A second,
            # shorter cutoff here can discard a steadily falling path
            # despite substantial remaining release budget.
            done, steps = _relax_flank(
                trial,
                target / 4 if shallow else target,
                limit - step,
                alpha=8.0,
                heavy_alpha=8.0,
                maxstep=0.06,
                downhill_from=energy,
                backtrack=True,
            )
            return done, step + steps
        beta = 0.075
        x = trial.get_positions()
        if previous is not None:
            s = x - previous[0]
            y = previous[1] - f
            sy = float(np.sum(s * y))
            beta = np.clip(np.sum(s * s) / sy, 0.012, 0.24) if sy > 0 else 0.12
        dx = f * beta
        _bond_step(trial, dx, beta)
        dx *= min(1.0, 0.075 / max(_norm(dx), 1e-12))
        previous = x, f
        for _ in range(min(9, limit - step)):
            trial.set_positions(x + dx)
            step += 1
            force = trial.get_forces()
            value = float(trial.get_potential_energy())
            if not np.isfinite(force).all() or not np.isfinite(value):
                raise ValueError("Nonfinite downhill check")
            if value < energy:
                break
            dx *= 0.5
        else:
            return False, step


def _verify_downhill_pair(segment, calculator, settings, record, save_minimum):
    """Test a rescued direct peak on copies, with springs and climbing off.

    A long climb can leave the basins sampled by the initial flank tests.
    A mismatch vetoes the direct rate. It does not invalidate either site.
    """
    i = segment.peak
    left, peak, right = segment.path[i - 1 : i + 2]
    e = segment.energies
    incoming, outgoing = _delta(left, peak), _delta(peak, right)
    # Improved tangent at a maximum. Favor the higher adjacent image.
    tangent = incoming * (e[i] - e[i + 1]) + outgoing * (e[i] - e[i - 1])
    length = _norm(tangent)
    offset = min(0.12, 0.3 * _norm(incoming), 0.3 * _norm(outgoing))
    if min(length, offset) < 1e-10:
        return False
    limit = settings.steps + settings.continuation_steps
    target = min(0.01, 0.2 * settings.fmax)
    for sign, index in ((-1, 0), (1, len(segment.path) - 1)):
        anchor = segment.path[index]
        trial = peak.copy()
        trial.set_positions(peak.positions + sign * offset * tangent / length)
        trial.calc = BandImageCalculator(calculator)
        if settings.downhill_optimizer == "spectral":
            done, step = _spectral_release(
                trial,
                e[i],
                target,
                limit,
                anchor=anchor,
                pose_tol=settings.pose_tol,
                prominence=settings.prominence,
            )
            force = _norm(trial.get_forces())
            energy = float(trial.get_potential_energy())
            distance = _norm(_delta(anchor, trial))
        else:
            opt = FIRE(trial, dt=0.1, dtmax=0.35, maxstep=0.07, logfile=None)
            for step in range(limit + 1):
                force = _norm(trial.get_forces())
                energy = float(trial.get_potential_energy())
                distance = _norm(_delta(anchor, trial))
                if not np.isfinite([force, energy, distance]).all():
                    raise ValueError("Nonfinite downhill check")
                # A trajectory well below its anchor can veto this pair early.
                departed = distance > settings.pose_tol and energy < e[index] - settings.prominence
                if force <= target or departed or step == limit:
                    break
                opt.step()
            done = force <= target
        matched = done and force <= target and distance <= settings.pose_tol and energy < e[i]
        record(
            dict(
                label=segment.label,
                downhill_endpoint=index,
                downhill_optimizer=settings.downhill_optimizer,
                relax_steps=step,
                anchor_distance=distance,
                energy=energy,
                fmax=force,
                matched=bool(matched),
                accepted=False,  # This is a verification, never a new anchor.
            )
        )
        save_minimum(segment.label + "_downhill", index, copy_atoms_with_results(trial))
        if not matched:
            return False
    return True


def _local_restart(segment, calculator, settings, inspect, record, *, repaired_segments=None):
    """Probe both sides before spending more steps on a stalled climb."""
    path = list(segment.path)
    i = segment.peak
    label = segment.label
    probes = [_midpoint(path[j], path[j + 1], calculator) for j in (i - 1, i)]
    energies = [im.get_potential_energy() for im in probes]
    missed = max(energies) > segment.energies[i] + settings.prominence
    record(dict(label=label, peak_restart=i, adjacent=energies, missed=bool(missed)))
    config = replace(
        settings,
        optimizer="anderson",
        alpha=15.0,
        switch_force=max(0.18, settings.fmax),
        retry=True,
        refine_peak=False,
        reuse_points=True,
        maxstep=min(0.10, settings.maxstep),
    )
    springs = list(segment.springs or [settings.spring] * (len(path) - 1))
    if missed:
        # Two higher shoulders turn the old summit into a possible valley.
        # Keep both probes for inspection. Otherwise bracket the missed
        # maximum with two images in its interval. Preserve the effective
        # stiffness of each subdivided spring.
        if min(energies) > segment.energies[i]:
            path[i : i + 1] = [probes[0], path[i], probes[1]]
            springs[i - 1 : i + 1] = [2 * k for k in springs[i - 1 : i + 1] for _ in range(2)]
            record(dict(label=label, refine_both=i, added=2))
        else:
            j = i - 1 + int(np.argmax(energies))
            path[j : j + 2] = _resample(path[j : j + 2], 2)
            springs[j : j + 1] = [3 * springs[j]] * 3
            record(dict(label=label, refine_interval=j, added=2))
        return _optimize(
            path,
            calculator,
            replace(config, bond_precon=True),
            label,
            inspect,
            record,
            springs=springs,
            repaired_segments=repaired_segments,
        )

    # Freeze all other images. First step directly along reflected forces
    # to leave a plateau, then build a fresh secant history at the peak.
    seed = path[i]
    peak = seed.copy()
    peak.calc = BandImageCalculator(calculator)
    peak.calc.store(peak, seed.get_potential_energy(), seed.get_forces(apply_constraint=False))
    path[i] = peak
    neb = NEB(path, method="improvedtangent", k=springs, climb=True)
    opt = _Anderson(neb, replace(config, maxstep=min(0.085, config.maxstep)))
    moving = np.arange(len(path) - 2) == i - 1
    for step in range(settings.steps + 1):
        forces = neb.get_forces().reshape(len(path) - 2, -1, 3)
        if not np.isfinite(forces).all() or not np.isfinite(np.asarray(neb.energies)).all():
            raise ValueError("Nonfinite local energy or force")
        reflected = forces[i - 1]
        residual = _norm(reflected)
        physical = _norm(peak.get_forces())
        distance = _norm(_delta(seed, peak))
        record(
            dict(
                label=label,
                local_step=step,
                peak=int(neb.imax),
                physical=physical,
                reflected=residual,
                displacement=distance,
                energy=peak.get_potential_energy(),
            )
        )
        if distance > settings.max_gap:
            break
        if neb.imax != i or max(physical, residual) <= settings.fmax:
            # A competing peak invalidates the fixed-image tangent. Hand
            # it back to ordinary NEB without pinning the displaced image.
            path[i] = copy_atoms_with_results(peak)
            return _optimize(
                path,
                calculator,
                config,
                label,
                inspect,
                record,
                springs=springs,
                stationary=i if neb.imax == i else None,
                repaired_segments=repaired_segments,
            )
        if step == settings.steps:
            break
        if step < 15:
            scale = min(0.3, min(0.08, settings.maxstep) / max(residual, 1e-12))
            peak.set_positions(peak.positions + scale * reflected)
        else:
            opt.step(active=moving)
    return segment, None


def _confirmed_band(segment, left, right):
    """Keep the confirmed interval and its original flank samples only.

    A downhill relaxation can displace the new anchor substantially from
    its seed. Keep that seed between the anchor and the peak to resolve
    the approach. Exclude exact duplicates and all images beyond it.
    """
    i, a = left
    k, b = right
    first = i if i > 0 and _norm(_delta(a, segment.path[i])) > 1e-7 else i + 1
    stop = k
    if k < len(segment.path) - 1 and _norm(_delta(b, segment.path[k])) > 1e-7:
        stop += 1
    path = [a, *segment.path[first:stop], b]
    return path, segment.springs[first - 1 : stop]


def _resample(path, count):
    """Keep the optimized bends, interpolating uniformly in MIC arc length."""
    steps = np.array([_delta(a, b) for a, b in zip(path, path[1:])])
    s = np.r_[0.0, np.cumsum(np.linalg.norm(steps.reshape(len(steps), -1), axis=1))]
    if s[-1] <= 1e-8:
        raise ValueError("Collapsed path")
    result = [path[0]]
    for distance in np.linspace(0, s[-1], count + 2)[1:-1]:
        i = int(np.searchsorted(s, distance, side="right") - 1)
        image = path[i].copy()
        image.set_positions(image.positions + steps[i] * ((distance - s[i]) / (s[i + 1] - s[i])))
        result.append(image)
    result.append(path[-1])
    return result


def _intervals(images, max_gap):
    length = sum(np.linalg.norm(_delta(a, b)) for a, b in zip(images, images[1:]))
    return int(np.ceil(length / (0.8 * max_gap)))


def seed_neb_from_descent(
    path: Sequence[Atoms], peak: int, descent: Sequence[Atoms], *, side: str, max_gap: float = 1.15
) -> list[Atoms]:
    """Replace one side of a CI seed with a sampled downhill trajectory.

    Supply a release in order from the displaced peak to its independently
    relaxed minimum. Keep the other side and the exact summit. This only
    prepares geometry for a new local search. It neither establishes
    connectivity nor assigns a rate to the original endpoints.
    """
    if not 0 < peak < len(path) - 1 or not len(descent) or side not in {"left", "right"}:
        raise ValueError("An interior peak, descent frames and a left or right side are required")
    if not np.isfinite(max_gap) or max_gap <= 0:
        raise ValueError("max_gap must be finite and positive")
    top = path[peak]
    fixed = _fixed(top)
    for image in [*path, *descent]:
        if (
            not np.array_equal(image.numbers, top.numbers)
            or not np.array_equal(image.pbc, top.pbc)
            or not np.allclose(image.cell, top.cell, rtol=0, atol=1e-8)
            or not np.isfinite(image.positions).all()
            or _fixed(image) != fixed
            or not np.allclose(image.positions[fixed], top.positions[fixed], rtol=0, atol=1e-7)
        ):
            raise ValueError("Incompatible descent geometry")
    branch = [top, *descent]
    if any(_norm(_delta(a, b)) > max_gap for a, b in zip(branch, branch[1:])):
        raise ValueError("Discontinuous descent trajectory")
    previous = peak if side == "left" else len(path) - 1 - peak
    count = max(previous, _intervals(branch, max_gap))
    sampled = _resample(branch, count - 1)
    if side == "left":
        result = [*reversed(sampled), *path[peak + 1 :]]
    else:
        result = [*path[:peak], *sampled]
    return [image.copy() for image in result]


def _space_flanks(path, peak, max_gap):
    """Keep the summit and any well-spaced side intact on a CI restart."""

    def side(images):
        intervals = _intervals(images, max_gap)
        if intervals <= len(images) - 1:
            return images
        return _resample(images, intervals - 1)

    return side(path[: peak + 1])[:-1] + side(path[peak:])


def _probe_mesh(segment, calculator, settings, record):
    """Check missing midpoints against the highest sampled energy."""
    probe = [segment.path[0]]
    for left, right in zip(segment.path, segment.path[1:]):
        probe.extend((_midpoint(left, right, calculator), right))
    energies = np.array([im.get_potential_energy() for im in probe])
    valleys = find_peaks(-energies, prominence=settings.prominence)[0]
    record(dict(label=segment.label, probe_energies=energies.tolist(), valleys=valleys.tolist()))
    return probe, energies, valleys


def _refit_original_pair(segment, start, end, calculator, settings, record, save_minimum):
    """Retry a contradicted exploratory split once, on the exact input pair.

    The old peak is only a seed. A newly exposed valley invalidates this
    direct retry. Never grant a direct barrier on the basis of a flank match.
    """
    path = _space_flanks([start, *segment.path[1:-1], end], segment.peak, settings.max_gap)
    label = segment.label + "R"
    record(dict(label=label, retry_original=segment.label, images=len(path) - 2))
    opts = replace(
        settings,
        optimizer="anderson",
        alpha=12.0,
        maxstep=min(0.075, settings.maxstep),
        active_fraction=0.08,
        dynamic=True,
        bond_precon=True,
        fit_active=True,
        retry=False,
        refine_peak=False,
    )
    result, _ = _optimize(path, calculator, opts, label, lambda *_: None, record, restart_ci=True)
    if result.status != "converged":
        return result
    _, energies, valleys = _probe_mesh(result, calculator, settings, record)
    if len(valleys):
        result.status = "unresolved_mesh_valley"
    elif max(energies) > max(result.energies) + settings.prominence:
        result.status = "unresolved_mesh_peak"
    elif not _verify_downhill_pair(result, calculator, settings, record, save_minimum):
        result.status = "unresolved_downhill"
    else:
        result.original_pair_rechecked = True
    return result


def bisect_neb_path(path: list[Atoms]) -> list[Atoms]:
    """Insert MIC midpoints without moving any existing image or peak."""
    if len(path) < 2:
        raise ValueError("Two endpoints are required")
    result = [path[0].copy()]
    for a, b in zip(path, path[1:]):
        mid = a.copy()
        mid.set_positions(a.positions + 0.5 * _delta(a, b))
        result.extend((mid, b.copy()))
    return result


def seed_neb_peak(path: Sequence[Atoms], peak: Atoms, *, max_distance: float = 0.5) -> list[Atoms]:
    """Reseed one interior pose using a nearby peak with the same atom mapping.

    The caller selects a peak from the same reaction and coverage. Only
    coordinates are transferred. A fresh band must re-evaluate the peak.
    """
    if len(path) < 3 or not np.isfinite(max_distance) or max_distance <= 0:
        raise ValueError("An interior image and positive distance limit are required")
    for frame in path:
        if (
            not np.array_equal(frame.numbers, peak.numbers)
            or not np.array_equal(frame.pbc, peak.pbc)
            or not np.allclose(frame.cell, peak.cell, atol=1.0e-8, rtol=0)
            or _fixed(frame) != _fixed(peak)
        ):
            raise ValueError("Incompatible peak layout")
    displacements = [_delta(frame, peak) for frame in path]
    distances = [_norm(d) for d in displacements]
    i = int(np.argmin(distances))
    if (
        i in (0, len(path) - 1)
        or not np.isfinite(distances).all()
        or distances[i] > max_distance
        or not np.allclose(displacements[i][_fixed(peak)], 0.0, atol=1.0e-7)
    ):
        raise ValueError("Peak does not match an interior pose")
    result = [frame.copy() for frame in path]
    result[i].set_positions(result[i].positions + displacements[i])
    return result


def run_anchored_neb(
    path: Sequence[Atoms],
    calculator: Any,
    settings: BandSettings = BandSettings(),
    *,
    initial_springs: Sequence[float] | None = None,
    resume_after_limit: bool = False,
    record: Callable[[dict[str, Any]], None] = lambda row: None,
    save: Callable[[Segment], None] = lambda segment: None,
    save_minimum: Callable[[str, int, Atoms], None] = lambda label, index, atoms: None,
) -> list[Segment]:
    """Run between mapped, relaxed endpoints. Optional interior images seed the path.

    By default return only the recursively selected highest-peak segment.
    With scope="all" return every leaf in reaction order, including failures.
    A relaxed intermediate becomes a fixed endpoint of the selected band(s).
    The callbacks receive progress records, completed bands (including parent
    and failed bands), and independent snapshots of newly accepted minima.
    With early_minima, save_minimum also receives both exploratory relaxations
    under a "_flank" suffix. Only records with accepted=True change the bracket.
    The "_downhill" suffix denotes endpoint verification snapshots, including
    any rejected, still-moving release. Check the corresponding matched flag.
    The "_escape" suffix records a distinct minimum reached by displacing
    an endpoint. The input channel is withheld and the anchors stay fixed.
    A calculator must supply energy and raw forces for a single surface model.
    For a nonuniform restart, supply the saved segment's spring constants
    in path order. Only this initial mesh inherits them. All positions
    including changed anchors and the previous peak are freshly evaluated.
    Use `resume_after_limit` with an exhausted band and a positive
    continuation allowance to recheck its residuals and skip the fast
    attempts on that band only. Set `start_climbing` to its saved CI state.
    A shortened restart still belongs to its own endpoint pair.
    """
    if len(path) < 2:
        raise ValueError("Two endpoints are required")
    if settings.start_climbing and len(path) == 2:
        raise ValueError("A CI restart requires a seed band")
    if resume_after_limit and (len(path) < 3 or not settings.continuation_steps):
        raise ValueError("Resuming after a limit requires a seed band and continuation_steps")
    if initial_springs is not None:
        if (
            len(path) < 3
            or len(initial_springs) != len(path) - 1
            or any(
                isinstance(k, bool)
                or not isinstance(k, (int, float))
                or not np.isfinite(k)
                or k <= 0
                for k in initial_springs
            )
        ):
            raise ValueError("A seed band requires one positive spring per interval")
    a = path[0]
    frozen = _fixed(a)
    for im in path:
        if (
            not np.array_equal(im.numbers, a.numbers)
            or _fixed(im) != frozen
            or not np.array_equal(im.pbc, a.pbc)
            or not np.allclose(im.cell, a.cell, atol=1e-8, rtol=0)
            or not np.allclose(im.positions[frozen], a.positions[frozen], atol=1e-7, rtol=0)
            or not np.isfinite(im.positions).all()
        ):
            raise ValueError("Incompatible atom order, cell, coordinates or fixed atoms")
    path = [im.copy() for im in path]
    for im in (path[0], path[-1]):
        im.calc = calculator
        raw = im.get_forces(apply_constraint=False)
        force = _norm(im.get_forces())
        energy = im.get_potential_energy()
        if not np.isfinite(energy) or not np.isfinite(raw).all():
            raise ValueError("Nonfinite endpoint energy or force")
        if not np.isfinite(force) or force > settings.fmax:
            raise ValueError(f"Endpoint force {force} exceeds tolerance")
        im.calc = copy_atoms_with_results(im, energy=energy, forces=raw).calc

    anchors = [path[0], path[-1]]
    checked: list[Atoms] = []
    tightened: dict[int, Atoms] = {}
    incomplete_brackets: set[str] = set()

    def tighten(pose, *, strict=False):
        # A soft adsorbate can pass the force cutoff several tenths of
        # an angstrom from its final pose. Never move an existing anchor.
        trial = pose.copy()
        trial.calc = calculator
        opt = LBFGS(trial, alpha=40, maxstep=0.04, logfile=os.devnull)
        target = min(0.003 if strict else 0.01, settings.fmax * 0.2)
        if not opt.run(fmax=target, steps=70 if strict else 55):
            return None
        return copy_atoms_with_results(
            trial,
            energy=trial.get_potential_energy(),
            forces=trial.get_forces(apply_constraint=False),
        )

    # These lists belong to this search only. Never share secants across
    # the peak or transfer positions, forces or an optimizer's iteration count.
    curvature: dict[int, list] = {-1: [], 1: []}

    def relax_copy(source, *, cautious=False, limit=60, flank=0):
        """Relax a candidate without changing the band or its calculator cache."""
        candidate = source.copy()
        candidate.calc = calculator
        if settings.reuse_points:
            candidate.calc = BandImageCalculator(calculator)
            candidate.calc.store(
                candidate, source.get_potential_energy(), source.get_forces(apply_constraint=False)
            )
        if settings.efficient_minima and flank and not cautious:
            if settings.reuse_curvature:
                done, steps = _relax_flank(
                    candidate,
                    settings.fmax * 0.8,
                    limit,
                    alpha=8.0,
                    heavy_alpha=8.0,
                    maxstep=0.16,
                    history=curvature[flank],
                )
            else:
                done, steps = _relax_flank(candidate, settings.fmax * 0.8, limit)
            return candidate, done, steps
        optimizer = _ForceOnlyLBFGS if settings.efficient_minima else LBFGS
        relax = (
            FIRE(candidate, dt=0.1, dtmax=0.3, maxstep=0.06, logfile=None)
            if cautious
            else optimizer(candidate, alpha=20, maxstep=0.12, logfile=os.devnull)
        )
        done = relax.run(fmax=settings.fmax * 0.8, steps=limit)
        return candidate, done, relax.nsteps

    def inspect(images, valleys, label, peak):
        # Work outwards from the peak. A rejected duplicate on one side must
        # not prevent a more distant valid minimum from serving as its anchor.
        if settings.scope == "highest":
            valleys = [*reversed(valleys[valleys < peak]), *valleys[valleys > peak]]
        splits: list[tuple[int, Atoms]] = []
        for idx in valleys:
            if settings.scope == "highest" and any((i < peak) == (idx < peak) for i, _ in splits):
                continue
            source = images[idx]
            if len(checked) >= settings.max_checks or len(anchors) - 2 >= settings.max_splits:
                if settings.scope == "highest" and splits:
                    # Coarsening a partial bracket can silently erase the
                    # still-unexamined minimum on the other side.
                    incomplete_brackets.add(label)
                break
            if any(_norm(_delta(source, old)) < 0.1 for old in checked):
                continue
            checked.append(source.copy())
            candidate, done, steps = relax_copy(source)
            if done and settings.tighten_nearby:
                for i, anchor in enumerate(anchors):
                    distance = _norm(_delta(anchor, candidate))
                    if not settings.pose_tol < distance <= 2 * settings.pose_tol:
                        continue
                    if (
                        abs(anchor.get_potential_energy() - candidate.get_potential_energy())
                        > settings.prominence
                    ):
                        continue
                    ref = tightened.get(i)
                    if ref is None:
                        ref = tighten(anchor)
                    refined = tighten(candidate)
                    if ref is None or refined is None:
                        done = False
                        record(dict(label=label, close_check="failed", anchor=i))
                        break
                    tightened[i] = ref
                    candidate = refined
                    gap = _norm(_delta(ref, candidate))
                    # Very soft OOH rotations can still differ by nearly
                    # 0.5 Å at 0.01 eV/Å. Spend more calls only on close,
                    # nearly degenerate poses that would otherwise split.
                    if (
                        settings.pose_tol < gap <= 2 * settings.pose_tol
                        and abs(ref.get_potential_energy() - candidate.get_potential_energy())
                        <= 0.001
                        and 0.2 * settings.fmax > 0.003
                    ):
                        close_ref = tighten(ref, strict=True)
                        close_trial = tighten(candidate, strict=True)
                        if close_ref is None or close_trial is None:
                            done = False
                            record(dict(label=label, close_check="strict_failed", anchor=i))
                            break
                        tightened[i] = close_ref
                        candidate = close_trial
                        previous_gap = gap
                        gap = _norm(_delta(close_ref, candidate))
                        record(
                            dict(
                                label=label,
                                close_check="strict",
                                anchor=i,
                                before=previous_gap,
                                after=gap,
                            )
                        )
                    record(
                        dict(
                            label=label, close_check="relaxed", anchor=i, before=distance, after=gap
                        )
                    )
                    if gap <= settings.pose_tol:
                        done = False
                        break
            energy = float(candidate.get_potential_energy())
            force = _norm(candidate.get_forces())
            if (
                not np.isfinite(energy)
                or not np.isfinite(force)
                or not np.isfinite(candidate.positions).all()
            ):
                raise ValueError("Nonfinite minimum relaxation")
            distances = [_norm(_delta(m, candidate)) for m in anchors]
            accepted = (
                done
                and force <= settings.fmax
                and min(distances) > settings.pose_tol
                and energy <= source.get_potential_energy() + 0.001
            )
            record(
                dict(
                    label=label,
                    valley=int(idx),
                    relax_steps=steps,
                    energy=energy,
                    nearest=min(distances),
                    displacement=_norm(_delta(source, candidate)),
                    fmax=force,
                    accepted=bool(accepted),
                )
            )
            if accepted:
                minimum = copy_atoms_with_results(
                    candidate, energy=energy, forces=candidate.get_forces(apply_constraint=False)
                )
                anchors.append(minimum)
                splits.append((int(idx), minimum))
                save_minimum(label, int(idx), copy_atoms_with_results(minimum))
        return splits

    early_tested = False
    # Only the selected branch can be reanchored. A real energy valley
    # still takes priority over an exploratory test on a monotone flank.
    changes: dict[str, str] = {}
    retry_original: set[str] = set()

    def early_pins(images, label, peak, width, *, entry):
        """Try once without moving any images on the live band."""
        nonlocal early_tested
        # Use the original spacing scale even after a reduced-step retry.
        # The geometry of a stretched interval is independent of the optimizer.
        if early_tested or len(anchors) - 2 >= settings.max_splits:
            return None
        if entry:
            if width + settings.pose_tol < settings.max_gap:
                return None
            # Check the physical directional derivatives along the two
            # uphill chords. If both start downhill there is evidence
            # of hidden minima, even with small projected NEB residuals.
            for neighbor in (images[peak - 1], images[peak + 1]):
                work = np.sum(neighbor.get_forces() * _delta(neighbor, images[peak]))
                if work <= settings.prominence:
                    return None
        elif width + 2 * settings.maxstep < settings.max_gap:
            return None
        early_tested = True
        pins, _ = flanks(images, label, peak)
        return pins

    def flanks(images, label, peak, *, mesh=None):
        """Return the distinct pins and whether both sides reproduce their anchors."""
        if len(checked) + 2 > settings.max_checks:
            return [], False
        confirm = mesh is not None
        phase = "confirm" if confirm else "early"
        trials = []
        original_matches = []
        for direction, end in ((-1, 0), (1, len(images) - 1)):
            idx = peak + direction
            # A peak adjacent to an endpoint has no inner neighbor.
            # Probe its midpoint, reusing it if the mesh is already available.
            source = images[idx]
            if idx == end:
                source = (
                    mesh[2 * peak + direction]
                    if mesh is not None
                    else _midpoint(images[peak], images[end], calculator)
                )
            checked.append(source.copy())
            candidate, done, steps = relax_copy(source, flank=direction)
            failed_steps = 0
            if (
                done
                and steps < 60
                and candidate.get_potential_energy() > source.get_potential_energy() + 0.001
            ):
                # A small gradient can also occur uphill. Retry the same
                # seed once, spending only the unused relaxation steps.
                curvature[direction].clear()
                failed_steps = steps
                candidate, done, extra = relax_copy(source, cautious=True, limit=60 - steps)
                steps += extra
            force = _norm(candidate.get_forces())
            energy = float(candidate.get_potential_energy())
            if not np.isfinite([force, energy]).all() or not np.isfinite(candidate.positions).all():
                raise ValueError("Nonfinite flank relaxation")
            gap = _norm(_delta(images[end], candidate))
            downhill = images[peak].get_potential_energy() > source.get_potential_energy()
            settled = bool(
                done
                and force <= settings.fmax * 0.8
                and downhill
                and energy <= source.get_potential_energy() + 0.001
            )
            match = settled and gap <= settings.pose_tol
            original = path[0] if direction < 0 else path[-1]
            original_matches.append(
                settled and _norm(_delta(original, candidate)) <= settings.pose_tol
            )
            distinct = (
                settled
                and not match
                and idx != end
                and (
                    energy < images[peak].get_potential_energy() - settings.prominence
                    and all(_norm(_delta(a, candidate)) > settings.pose_tol for a in anchors)
                )
            )
            row = dict(
                label=label,
                flank=idx,
                side=direction,
                phase_check=phase,
                peak=peak,
                anchor_distance=gap,
                energy=energy,
                fmax=force,
                relax_steps=steps,
                **({"uphill_steps": failed_steps} if failed_steps else {}),
                matched=match,
                distinct=distinct,
            )
            trials.append((row, copy_atoms_with_results(candidate)))

        verified = all(r["matched"] for r, _ in trials)
        pins = [(r["flank"], im) for r, im in trials if r["distinct"]]
        # Do not replace two endpoints by the same basin. Refuse a
        # partial change if the remaining split budget covers only one.
        if (
            not all(r["matched"] or r["distinct"] for r, _ in trials)
            or len(anchors) - 2 + len(pins) > settings.max_splits
            or (len(pins) == 2 and _norm(_delta(pins[0][1], pins[1][1])) <= settings.pose_tol)
            or (confirm and "confirm" in changes.values())
        ):
            pins = []
        for r, im in trials:
            accepted = bool(r["distinct"] and pins)
            record(dict(**r, accepted=accepted))
            save_minimum(label + "_flank", r["flank"], copy_atoms_with_results(im))
        if pins:
            changes[label] = phase
            anchors.extend(im for _, im in pins)
        elif not verified:
            for pairs in curvature.values():
                pairs.clear()
            # Only a single exploratory split can be withdrawn. An actual
            # energy valley or a second split still rules out a direct retry.
            if (
                confirm
                and settings.continuation_steps
                and label == "AP"
                and changes == {"A": "early"}
                and all(original_matches)
                and len(checked) + 2 <= settings.max_checks
            ):
                retry_original.add(label)
        return pins, verified

    def check_endpoints(segment, *, reserve):
        if not (
            settings.early_minima and settings.efficient_minima and settings.continuation_steps
        ):
            return False
        # Try the higher-energy end first. Only a relaxation spends a
        # candidate slot. Curvature and the two directions are probes.
        ends = (0, len(segment.path) - 1)
        for idx in sorted(ends, key=segment.energies.__getitem__, reverse=True):
            if len(checked) + reserve >= settings.max_checks:
                break
            tested, escaped = _anchor_escape(
                segment, idx, calculator, settings, record, save_minimum
            )
            if tested:
                checked.append(segment.path[idx].copy())
            if escaped:
                return True
        return False

    # Optimizer switches preserve the segment label. A child between newly
    # selected endpoints gets its own chance to refine a stretched interval.
    repaired_segments: set[str] = set()

    def solve(band, name, stationary=None, *, resume_springs=None):
        nonlocal early_tested
        resuming = name == "A" and resume_after_limit
        segment, split = _optimize(
            band,
            calculator,
            settings,
            name,
            inspect,
            record,
            restart_ci=resume_springs is not None or (name == "A" and settings.start_climbing),
            check_flanks=early_pins if settings.early_minima else None,
            springs=list(initial_springs)
            if name == "A" and initial_springs is not None
            else resume_springs,
            stationary=stationary,
            assess_only=resuming,
            repaired_segments=repaired_segments,
        )

        def recover(current):
            if (
                settings.peak_recovery
                and current.climb
                and current.status in {"stalled", "step_limit"}
                and settings.fmax < current.fmax <= 3 * settings.fmax
                and current.energies[current.peak]
                > max(current.energies[0], current.energies[-1]) + 0.001
            ):
                save(replace(current, label=name + "_peak_attempt1"))
                return _local_restart(
                    current, calculator, settings, inspect, record,
                    repaired_segments=repaired_segments,
                )
            return None

        correction = None if resuming else recover(segment)
        if correction is not None:
            segment, split = correction
        if (
            not resuming
            and settings.retry
            and segment.status in {"excessive_gap", "step_limit", "stalled"}
        ):
            # One bounded recovery per segment. Successful siblings stay untouched.
            # Keep the best CI pose when available. Re-space a stretched band.
            segment.label = name + "_attempt1"
            save(segment)
            start = segment.path
            springs = segment.springs
            if segment.status == "excessive_gap":
                start = _resample(start, 2 * (len(start) - 2) + 1)
                springs = None
            elif segment.climb and settings.refine_on_retry:
                # A plateau can reflect a missed well between two apparently
                # relaxed images. Inspect the doubled mesh before moving it.
                start = bisect_neb_path(start)
                if settings.reuse_points:
                    start[::2] = segment.path
                else:
                    start[0], start[-1] = segment.path[0], segment.path[-1]
                if springs:
                    springs = [k for k in springs for _ in range(2)]
            fallback = replace(
                settings,
                optimizer="anderson",
                alpha=max(settings.alpha, 20.0),
                maxstep=min(settings.maxstep * 0.5, 0.075),
                retry=False,
                refine_peak=False,
            )
            # Changing the mesh invalidates an established switch window.
            # Preserve the original one-check restart policy for the
            # unguarded reference runs.
            changed_mesh = len(start) != len(segment.path)
            recheck = changed_mesh and (settings.climb_hold > 1 or settings.refine_peak)
            resume_climb = segment.climb and not recheck
            record(
                dict(
                    label=name,
                    retry=segment.status,
                    images=len(start) - 2,
                    best_force=segment.fmax,
                    climb=resume_climb,
                )
            )
            segment, split = _optimize(
                start,
                calculator,
                fallback,
                name,
                inspect,
                record,
                restart_ci=resume_climb,
                check_flanks=early_pins if settings.early_minima else None,
                springs=springs,
                repaired_segments=repaired_segments,
            )
            # A lost peak can still use the ordinary retry. Never run
            # the same local recovery twice on a segment.
            if correction is None:
                correction = recover(segment)
                if correction is not None:
                    segment, split = correction
        continued = False
        if settings.continuation_steps and segment.status in {"step_limit", "stalled"}:
            # A hard band may still bracket two different basins even when
            # no sampled image is an energy valley. Test copies once before
            # spending the longer allowance on this same pair.
            save(replace(segment, label=name + "_before_continuation"))
            # Keep two flank and two connectivity checks available.
            if segment.climb and check_endpoints(segment, reserve=4):
                segment.status = "endpoint_escape"
                save(segment)
                return [segment]
            if (
                settings.early_minima
                and not early_tested
                and segment.climb
                and segment.energies[segment.peak]
                > max(segment.energies[0], segment.energies[-1]) + settings.prominence
            ):
                early_tested = True
                split, _ = flanks(segment.path, name, segment.peak)
            if split:
                segment.status = "split"
            else:
                # Preserve the full evaluated mesh, its nonuniform springs,
                # and the CI gate. Discard the exhausted optimizer history.
                continued = True
                extra = replace(
                    settings,
                    optimizer="fire",
                    steps=settings.continuation_steps,
                    retry=False,
                    refine_peak=False,
                    bond_precon=False,
                    fit_active=False,
                    maxstep=min(settings.maxstep, 0.06),
                    active_fraction=min(settings.active_fraction, 0.08),
                )
                record(
                    dict(
                        label=name,
                        continuation=segment.status,
                        optimizer=extra.optimizer,
                        steps=extra.steps,
                        climb=segment.climb,
                        force=segment.fmax,
                    )
                )
                segment, split = _optimize(
                    segment.path,
                    calculator,
                    extra,
                    name,
                    inspect,
                    record,
                    restart_ci=segment.climb,
                    springs=segment.springs,
                    continuing=True,
                    check_flanks=early_pins if settings.early_minima else None,
                    repaired_segments=repaired_segments,
                )
        if segment.status == "converged" and settings.verify_mesh:
            # A sampled peak can hide a second well. Probe only the missing
            # midpoints, reusing every existing single point. This is a
            # resolution diagnostic, not a finer-mesh convergence claim.
            probe, e, valleys = _probe_mesh(segment, calculator, settings, record)
            if len(valleys):
                split = inspect(probe, valleys, name, int(e[1:-1].argmax()) + 1)
                if split:
                    segment = Segment(
                        name, "split", probe, segment.fmax, int(e[1:-1].argmax()) + 1, False
                    )
                else:
                    split = None
                    segment.status = "unresolved_mesh_valley"
            elif max(e) > max(segment.energies) + settings.prominence:
                segment.status = "unresolved_mesh_peak"
            elif changes:
                pins, verified = flanks(segment.path, name, segment.peak, mesh=probe)
                if pins:
                    segment.status = "split"
                    split = pins
                elif name in retry_original:
                    segment.status = "unresolved_flanks"
                    save(segment)
                    segment = _refit_original_pair(
                        segment, path[0], path[-1], calculator, settings, record, save_minimum
                    )
                elif not verified:
                    segment.status = "unresolved_flanks"
            elif continued and name == "A" and settings.early_minima:
                if len(checked) + 2 > settings.max_checks or not _verify_downhill_pair(
                    segment, calculator, settings, record, save_minimum
                ):
                    segment.status = "unresolved_downhill"
            elif name == "A" and check_endpoints(segment, reserve=0):
                segment.status = "endpoint_escape"
        if name in incomplete_brackets:
            segment.status = "incomplete_bracket"
            split = None
        save(segment)
        if split is None:
            return [segment]
        bounds = [(0, segment.path[0]), *split, (len(segment.path) - 1, segment.path[-1])]
        if settings.scope == "highest":
            (i, left), (k, right) = next(
                (a, b) for a, b in zip(bounds, bounds[1:]) if a[0] < segment.peak < b[0]
            )
            other = [
                float(e)
                for j, e in enumerate(segment.energies)
                if 0 < j < len(segment.path) - 1 and (j < i or j > k)
            ]
            child = [left, *segment.path[i + 1 : k], right]
            record(
                dict(
                    label=name,
                    bracket=[i, k],
                    **({"anchor_source": changes[name]} if name in changes else {}),
                    peak=segment.peak,
                    peak_energy=float(segment.energies[segment.peak]),
                    omitted_max=max(other, default=None),
                    child=name + "P",
                )
            )
            if name in changes:
                if changes[name] == "early":
                    # A suspect peak should not bias the new local band.
                    return solve([left, right], name + "P")
                # A confirmed change can exclude several old images.
                # Resume CI only on the selected portion of the mesh.
                retained, springs = _confirmed_band(segment, (i, left), (k, right))
                return solve(retained, name + "P", resume_springs=springs)
            child = _resample(child, settings.images)
            seed = segment.path[segment.peak]
            if settings.keep_stationary_peak and _norm(seed.get_forces()) <= settings.fmax:
                d = [_norm(_delta(a, seed)) for a in child]
                index = int(np.argmin(d))
                if 0 < index < len(child) - 1 and d[index] <= 0.5:
                    if settings.reuse_points:
                        child[index] = copy_atoms_with_results(seed)
                    else:
                        child[index].set_positions(
                            child[index].positions + _delta(child[index], seed)
                        )
                    record(dict(label=name, retained=index, displacement=d[index]))
                    return solve(child, name + "P", stationary=index)
            return solve(child, name + "P")
        leaves = []
        for j, ((i, left), (k, right)) in enumerate(zip(bounds, bounds[1:])):
            child = [left, *segment.path[i + 1 : k], right]
            suffix = "LR"[j] if len(split) == 1 else f"_{j}_"
            leaves.extend(solve(_resample(child, settings.images), name + suffix))
        return leaves

    return solve(path, "A")
