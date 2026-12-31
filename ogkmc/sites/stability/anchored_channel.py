"""Default highest-segment CI search for bond and diffusion channels."""

from dataclasses import replace
from typing import Any

from ogkmc.io.atoms import copy_atoms_with_results
from ogkmc.sites.stability.anchored import BandSettings, _delta, _norm, run_anchored_neb
from ogkmc.sites.stability.neb import NEBRunResult


def solve_channel(
    images,
    calculator,
    *,
    purpose,
    fmax,
    steps,
    spring,
    interpolation,
    start_climbing,
    spacing_limit,
    max_refinements,
    max_checks,
    interval,
    stagnation_steps,
    prominence,
    retain_path,
    verbose,
    refinement_callback,
    minimum_callback,
    error,
    band_optimizer="anderson",
    downhill_optimizer="fire",
    bond_precon=False,
):
    """Return the highest segment selected by the anchored search.

    For a shortened path, the channel must classify every new bracket against
    the network. A registered replacement raises a composite veto. Otherwise
    keep the peak on the original energy reference and report its local bounds.
    """
    preset = BandSettings.efficient(start_climbing=start_climbing, reuse_curvature=True)
    settings = replace(
        preset,
        scope="highest",
        # Allow a fresh band to settle before choosing the peak. A changed
        # mesh must also pass the ordinary gate before climbing resumes.
        relax_before_split=True,
        climb_hold=2,
        repair_climb_gap=True,
        optimizer=band_optimizer,
        downhill_optimizer=downhill_optimizer,
        bond_precon=bond_precon,
        fmax=fmax,
        steps=min(preset.steps, steps),
        continuation_steps=max(0, steps - preset.steps),
        stagnation_steps=stagnation_steps or preset.stagnation_steps,
        spring=spring,
        interpolation=interpolation,
        interval=interval or preset.interval,
        prominence=prominence,
        max_checks=min(preset.max_checks, max_checks),
        max_gap=min(preset.max_gap, spacing_limit) if spacing_limit else preset.max_gap,
    )
    start, end = images[0].copy(), images[-1].copy()
    minima = {}
    checks: list[dict[str, Any]] = []
    splits = 0
    classified = 0
    bracket = None
    nsteps = 0
    parent = None

    def save_minimum(label, index, atoms):
        minima[label, index] = atoms

    def save(segment):
        nonlocal parent
        parent = segment
        # The outer error handler retains these snapshots on a failed path.
        images[:] = [copy_atoms_with_results(a) for a in segment.path]
        if verbose:
            print(
                f"  [anchored] {purpose} {segment.label} {segment.status} "
                f"fmax={segment.fmax:.5f} steps={nsteps} peak={segment.peak}"
            )
        if minimum_callback is None:
            return
        for row in checks:
            if not row["accepted"] or row["label"] != segment.label:
                continue
            idx = row.get("valley", row.get("flank"))
            key = segment.label + ("_flank" if "flank" in row else "")
            minimum_callback(segment.path[idx], minima[key, idx], segment.path, dict(row))

    def record(row):
        nonlocal nsteps, splits, classified, bracket
        if verbose and row.get("stage") == "repair_climb_gap":
            print(
                f"  [anchored] {purpose} {row['label']} bisecting intervals "
                f"{row['intervals']} gap={row['gap']:.6g} Å limit={settings.max_gap:.6g} Å"
            )
        if verbose and "continuation" in row:
            print(
                f"  [anchored] {purpose} {row['label']} continuing with {row['optimizer']} "
                f"fmax={row['force']:.5f} allowance={row['steps']}"
            )
        if row.get("step", 0) or row.get("local_step", 0):
            nsteps += 1
        if (
            "valley" in row
            or "flank" in row
            or "downhill_endpoint" in row
            or ("endpoint_probe" in row and "relax_steps" in row)
        ):
            checks.append(dict(row))
        if "bracket" not in row:
            return
        if parent is None or parent.label != row["label"]:
            raise RuntimeError("Missing anchored parent segment")
        splits += 1
        if splits > max_refinements:
            raise error("Anchored refinement limit exceeded")
        left, right = row["bracket"]
        label = parent.label + ("_flank" if "anchor_source" in row else "")
        a = parent.path[0] if left == 0 else minima[label, left]
        b = parent.path[-1] if right == len(parent.path) - 1 else minima[label, right]
        if refinement_callback is not None:
            metadata = dict(
                performed=True,
                policy="anchored",
                refinement_index=splits,
                max_refinements=max_refinements,
                trigger=row.get("anchor_source", "valley"),
                source_stage="climb" if parent.climb else "ordinary",
                peak_image_index=row["peak"],
                left_state_image_index=left,
                right_state_image_index=right,
                stalled_profile_energies_ev=parent.energies.tolist(),
                refinement_initial_energy_ev=float(a.get_potential_energy()),
                refinement_final_energy_ev=float(b.get_potential_energy()),
                other_segments_refined=False,
            )
            keep = refinement_callback(
                copy_atoms_with_results(a), copy_atoms_with_results(b), dict(metadata)
            )
            if keep is True:
                classified += 1
                bracket = (
                    copy_atoms_with_results(a), copy_atoms_with_results(b), metadata, nsteps
                )

    [leaf] = run_anchored_neb(
        images, calculator, settings, record=record, save=save, save_minimum=save_minimum
    )
    if leaf.status != "converged" or not leaf.climb or leaf.fmax > fmax:
        detail = ""
        if leaf.status == "excessive_gap" and leaf.failed_gap is not None:
            index, distance = leaf.failed_gap
            detail = (
                f", segment={leaf.label}, images={index}-{index + 1}, "
                f"gap={distance:.6g} Å, limit={settings.max_gap:.6g} Å"
            )
        raise error(f"Anchored {purpose}: {leaf.status}, fmax={leaf.fmax:.6g}{detail}")
    if leaf.original_pair_rechecked and splits == 1:
        # A successful retry used the original endpoints, not the proposed split.
        bracket = None
    elif splits and (classified != splits or leaf.original_pair_rechecked):
        raise error("Anchored search found a different pair of minima without a network decision.")
    if bracket is not None:
        start, end, meta, at_step = bracket
    if _norm(_delta(start, leaf.path[0])) > 1e-7 or _norm(_delta(end, leaf.path[-1])) > 1e-7:
        raise error(
            "Anchored search found a different pair of minima. Local barrier withheld from the original KMC channel."
        )
    energies = leaf.energies.tolist()
    result = NEBRunResult(
        atoms_ts=copy_atoms_with_results(leaf.path[leaf.peak]),
        energy_ts=energies[leaf.peak],
        transition_index=leaf.peak,
        n_interior=len(leaf.path) - 2,
        optimizer_steps=nsteps,
        path_images=leaf.path if retain_path else None,
        path_energies=energies if retain_path else None,
        climb_performed=True,
        minimum_checks=checks,
        minimum_check_count=len(checks),
        minimum_candidate_limit_reached=len(checks) >= settings.max_checks,
    )
    if bracket is None:
        return result
    return replace(
        result,
        intermediate_refinement_performed=True,
        intermediate_refinement_count=splits,
        intermediate_max_refinements=max_refinements,
        intermediate_stagnation_steps=stagnation_steps,
        intermediate_trigger=meta["trigger"],
        intermediate_source_stage=meta["source_stage"],
        intermediate_peak_index=meta["peak_image_index"],
        intermediate_left_index=meta["left_state_image_index"],
        intermediate_right_index=meta["right_state_image_index"],
        intermediate_stalled_steps=at_step,
        intermediate_profile_energies=meta["stalled_profile_energies_ev"],
        refinement_initial_atoms=start,
        refinement_final_atoms=end,
        refinement_initial_energy=meta["refinement_initial_energy_ev"],
        refinement_final_energy=meta["refinement_final_energy_ev"],
    )
