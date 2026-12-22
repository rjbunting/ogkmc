"""Checkpoint and result helpers shared by KMC sessions and outputs."""

from __future__ import annotations

import random
from typing import Iterable

import networkx as nx
import numpy as np

from ogkmc.core.graph_state import get_bond_registry
from ogkmc.sites.adsorbate import AdsorbateSite
from ogkmc.species.reactant import Reactant
from ogkmc.species.smiles import reactant_atom_inventory_smiles


def capture_rng_state(rng) -> dict | None:
    """Return a serialisable state payload for a supported random generator."""
    if isinstance(rng, np.random.Generator):
        return {"kind": "numpy", "state": rng.bit_generator.state}
    if isinstance(rng, random.Random):
        return {"kind": "python", "state": rng.getstate()}
    return None


def restore_rng_state(rng, payload: dict | None):
    """Restore *payload* into a compatible generator, creating one if needed."""
    if payload is None:
        return rng
    kind = payload.get("kind")
    if kind == "numpy":
        state = payload["state"]
        generator_name = state.get("bit_generator")
        generator_type = getattr(np.random, str(generator_name), None)
        if (
            not isinstance(generator_type, type)
            or not issubclass(generator_type, np.random.BitGenerator)
        ):
            raise ValueError(f"unsupported NumPy bit generator: {generator_name!r}")
        numpy_generator = (
            rng
            if isinstance(rng, np.random.Generator)
            and type(rng.bit_generator) is generator_type
            else np.random.Generator(generator_type())
        )
        numpy_generator.bit_generator.state = state
        return numpy_generator
    if kind == "python":
        python_generator = rng if isinstance(rng, random.Random) else random.Random()
        python_generator.setstate(payload["state"])
        return python_generator
    raise ValueError(f"unsupported checkpoint RNG kind: {kind!r}")


def normalise_rng(rng, rng_state: dict | None = None):
    """Normalise seeds and optional checkpoint state to a random generator."""
    if rng is None:
        rng = np.random.default_rng()
    elif isinstance(rng, int):
        rng = np.random.default_rng(rng)
    return restore_rng_state(rng, rng_state)


def extend_gas_lookups(
    graph: nx.Graph,
    sites: Iterable[AdsorbateSite],
    gas_energies: dict[str, float],
    gas_free_energies: dict[str, float],
    partial_pressures: dict[str, float],
    *,
    feed: dict[str, float] | None = None,
) -> None:
    """Include the gas data for activated species in the graph registry."""
    registry_species = get_bond_registry(graph).get("species", {})
    if not registry_species:
        return
    for site in sites:
        label = getattr(site, "reactant", None)
        # An explicit energy-only feed retains its default pressure and
        # electronic reference even if more sites appear for that species.
        if not label or (feed is not None and label in feed):
            continue
        reactant = registry_species.get(label)
        if reactant is None:
            continue
        smiles = getattr(reactant, "smiles", label)
        if smiles not in gas_energies:
            energy = getattr(reactant, "energy", float("nan"))
            if not np.isnan(energy):
                gas_energies[smiles] = float(energy)
        if smiles not in partial_pressures:
            partial_pressures[smiles] = float(
                getattr(reactant, "partial_pressure_bar", 0.0)
            )
        if smiles not in gas_free_energies:
            free_energy = getattr(reactant, "gibbs_energy", float("nan"))
            if not np.isnan(free_energy):
                gas_free_energies[smiles] = float(free_energy)


def reactants_for_checkpoint(reactants, graph: nx.Graph) -> list | dict[str, float]:
    """Return initial and dynamically discovered species for restart."""
    if isinstance(reactants, dict):
        # The input is a SMILES-to-energy map. Dynamic Reactant objects
        # stay in the checkpointed graph registry, including gas properties.
        return dict(reactants)
    elif isinstance(reactants, Iterable) and not isinstance(reactants, Reactant):
        initial = list(reactants)
    else:
        initial = [reactants]

    registry_species = get_bond_registry(graph).get("species", {}) or {}
    candidates = initial + list(registry_species.values())
    result: list = []
    seen_species: set[str] = set()
    seen_other: set[int] = set()
    for item in candidates:
        if item is None:
            continue
        if isinstance(item, Reactant):
            key = reactant_atom_inventory_smiles(item)
            if key in seen_species:
                continue
            seen_species.add(key)
        else:
            identity = id(item)
            if identity in seen_other:
                continue
            seen_other.add(identity)
        result.append(item)
    return result


def final_occupancy_by_species(
    adsorbate_sites: list[AdsorbateSite],
) -> dict[str, int]:
    """Return final occupancy keyed by species plus iso-class."""
    out: dict[str, int] = {}
    for site in adsorbate_sites:
        smiles = str(getattr(site, "reactant", "unknown") or "unknown")
        iso = int(getattr(site, "iso_class"))
        key = f"{smiles}:iso{iso}"
        out[key] = out.get(key, 0) + int(getattr(site, "_n_occupied", 0))
    return out


__all__ = [
    "capture_rng_state",
    "final_occupancy_by_species",
    "normalise_rng",
    "reactants_for_checkpoint",
    "restore_rng_state",
]
