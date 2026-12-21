"""Electronic energy ordering for reversible NEB reactions, before any rate floor."""

from __future__ import annotations

from math import isfinite

from ogkmc.core.constants import NEB_ENDPOINT_ENERGY_TOLERANCE


def check_peak_energy(
    energy: float,
    endpoints: dict[str, float],
    *,
    tolerance: float = NEB_ENDPOINT_ENERGY_TOLERANCE,
    invalid: type[Exception] = ValueError,
    unresolved: type[Exception] = ValueError,
) -> list[str]:
    """Check every possible starting state and return those within tolerance."""
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Endpoint energy tolerance must be finite and non-negative")
    if not isfinite(energy) or not all(map(isfinite, endpoints.values())):
        raise invalid(f"TS / endpoint energies are not finite (E_ts={energy}, {endpoints}).")
    highest = max(endpoints, key=endpoints.__getitem__)
    level = endpoints[highest]
    if energy < level - tolerance:
        raise unresolved(
            f"Raw NEB peak {energy:.7f} eV is {level - energy:.7f} eV below "
            f"endpoint {highest} ({level:.7f} eV, tolerance {tolerance:g} eV). "
            "No direct barrier resolved."
        )
    return [
        name for name, value in endpoints.items()
        if value - tolerance <= energy <= value + tolerance
    ]


def stored_peak_is_valid(lateral_class) -> bool:
    """Recheck electronic results saved before the endpoint guard was added."""
    peak = getattr(lateral_class, "energy_ts", None)
    if peak is None:
        return True  # No NEB result to check.
    refinement = getattr(lateral_class, "neb_intermediate_refinement", None) or {}
    path = getattr(lateral_class, "neb_path_energies", None)
    levels = (
        getattr(lateral_class, "energy_a", None),
        getattr(lateral_class, "energy_b", None),
        getattr(lateral_class, "energy_ab", None),
        getattr(lateral_class, "energy_c", None),
        getattr(lateral_class, "energy_c_precursor", None),
        refinement.get("refinement_initial_energy_ev"),
        refinement.get("refinement_final_energy_ev"),
        path[0] if path is not None and len(path) else None,
        path[-1] if path is not None and len(path) else None,
    )
    return isfinite(peak) and all(
        isfinite(value) and peak >= value - NEB_ENDPOINT_ENERGY_TOLERANCE
        for value in levels if value is not None
    )
