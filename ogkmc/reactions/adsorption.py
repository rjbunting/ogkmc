"""
ogkmc.reactions.adsorption
======================
Build KMC adsorption / desorption reactions for a graph of materialised
:class:`~ogkmc.sites.adsorbate.AdsorbateSite`'s.

This module mirrors the role of :mod:`disreax_kmc.reactions` — turning the
current state of the system graph into a flat list of *applicable* reaction
entries that the KMC engine can sample from.  It is, however, adapted to the
on-the-fly stability / lateral-class workflow of :mod:`ogkmc`:

For every member of every :class:`AdsorbateSite`:

1. A cheap *clique-collision* guard discards members blocked by an occupied
   neighbour that bonds to the same surface clique
   (see :func:`is_clique_blocked`).
2. The lateral-interaction class is classified on the fly with
   :func:`ogkmc.sites.stability.adsorption.check_adsorbate_site_lateral`.
3. If that lateral class has not been ML-relaxed yet, the energies of the
   occupied / unoccupied configurations are computed with
   :func:`ogkmc.sites.stability.adsorption.check_site_stability` and cached on
   the :class:`AdsorbateSiteLateral`.
4. An :class:`AdsorptionReaction` is emitted:

   * Adsorption (member currently empty)::

         ΔE_ads = E_occ − E_unocc − E_gas
         Ea     = max(EA_MIN, ΔE_ads + EA_MIN)         # eV
         k      = ν · exp(−Ea / kT)

   * Desorption (member currently occupied)::

         ΔE_des = E_unocc + E_gas − E_occ
         Ea     = max(EA_MIN, ΔE_des + EA_MIN)         # eV
         k      = ν · exp(−Ea / kT)

   ``E_gas`` is the gas-phase reactant energy (``Reactant.energy``)
   supplied via a SMILES → energy mapping.

Public API
----------
* :class:`AdsorptionReaction`       — one applicable adsorption / desorption
  event.  ``Reaction`` is kept as an alias.
* :func:`is_clique_blocked`         — clique-collision guard.
* :func:`get_applicable_reactions`  — per-site enumeration.
* :func:`compute_all_reactions`     — full enumeration over all sites.
* :func:`gather_all_applicable_reactions` — flatten into a single list.
"""

from __future__ import annotations

from contextvars import copy_context
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import networkx as nx

from ogkmc.io.calculators import (
    CalculatorPool,
    calculator_batch_active,
    calculator_batch_context,
)
from ogkmc.core.constants import LATERAL_SHELLS_DEFAULT
from ogkmc.sites.adsorbate import AdsorbateSite, AdsorbateSiteLateral
from ogkmc.sites.stability.adsorption import (
    check_adsorbate_site_lateral,
    check_site_stability,
    SiteStabilityError,
)
from ogkmc.species.reactant import Reactant
from ogkmc.reactions._diagnostics import note_diagnostic
from ogkmc.reactions._lateral import classify_member
from ogkmc.reactions.rates import (
    DEFAULT_TRANSMISSION_COEFFICIENT,
    EA_MIN,
    _eyring_prefactor,
)
from ogkmc.utils.logging import get_logger
from ogkmc.utils.optimizers import DEFAULT_OPTIMIZER

_log = get_logger(__name__)


# ---------------------------------------------------------------------------
# AdsorptionReaction dataclass
# ---------------------------------------------------------------------------

@dataclass
class AdsorptionReaction:
    """One applicable KMC adsorption / desorption event.

    Attributes
    ----------
    kind : str
        Either ``"adsorption"`` or ``"desorption"``.
    site : AdsorbateSite
        Parent iso-class.
    member_index : int
        Index into ``site.member_node_ids``.
    lateral_class : AdsorbateSiteLateral
        Lateral environment under which the reaction's energetics were
        computed and cached.
    delta_e : float
        Reaction energy ``E_final − E_initial`` (eV), **including** the
        gas-phase reactant energy.
    barrier : float
        Activation energy ``Ea = max(EA_MIN, ΔE + EA_MIN)`` (eV).
    rate : float
        Eyring rate ``κ · (k_B T / h) · exp(−Ea / kT)`` (Hz).
    """
    kind          : str
    site          : AdsorbateSite
    member_index  : int
    lateral_class : AdsorbateSiteLateral
    delta_e       : float
    barrier       : float
    rate          : float


#: Backwards-compat alias.  Older code (and the segment-tree leaves in
#: :mod:`ogkmc.kmc.engine`) refer to ``Reaction``; new code should
#: use :class:`AdsorptionReaction`.
Reaction = AdsorptionReaction


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_gas_energy_lookup(
    reactants: Reactant | Iterable[Reactant] | dict | None,
) -> dict[str, float]:
    """Normalise *reactants* to a ``{smiles: gas_energy}`` mapping."""
    if reactants is None:
        return {}
    if isinstance(reactants, dict):
        out = {str(k): float(v) for k, v in reactants.items()}
        invalid = {key: value for key, value in out.items() if not np.isfinite(value)}
        if invalid:
            raise ValueError(f"gas-phase energies must be finite; invalid values: {invalid}")
        return out
    if isinstance(reactants, Reactant):
        reactants = [reactants]
    out: dict[str, float] = {}
    for r in reactants:
        if not isinstance(r, Reactant):
            raise TypeError(
                f"reactants must be Reactant / iterable of Reactant / "
                f"dict[smiles, energy] — got {type(r).__name__}"
            )
        energy = float(r.energy)
        if not np.isfinite(energy):
            raise ValueError(
                f"reactant {r.smiles!r} has no finite gas-phase energy; "
                "configure a working calculator"
            )
        out[r.smiles] = energy
    return out


def _build_gas_g_lookup(
    reactants: Reactant | Iterable[Reactant] | dict | None,
) -> dict[str, float]:
    """Return ``{smiles: gibbs_energy_eV}`` for every reactant with finite G.

    Reactants whose ``gibbs_energy`` is NaN (free-energy mode disabled or
    vibrations failed) are simply omitted; downstream callers fall back to
    electronic ΔE for those species.
    """
    if reactants is None or isinstance(reactants, dict):
        return {}
    if isinstance(reactants, Reactant):
        reactants = [reactants]
    out: dict[str, float] = {}
    for r in reactants:
        if not isinstance(r, Reactant):
            continue
        g = getattr(r, "gibbs_energy", float("nan"))
        try:
            value = float(g)
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            out[r.smiles] = value
    return out


def _build_partial_pressure_lookup(
    reactants: Reactant | Iterable[Reactant] | dict | None,
) -> dict[str, float]:
    """Return ``{smiles: partial_pressure_bar}`` (defaults 1.0 when unset)."""
    if reactants is None or isinstance(reactants, dict):
        return {}
    if isinstance(reactants, Reactant):
        reactants = [reactants]
    out: dict[str, float] = {}
    for r in reactants:
        if not isinstance(r, Reactant):
            continue
        pressure = float(getattr(r, "partial_pressure_bar", 1.0))
        if not np.isfinite(pressure) or pressure < 0.0:
            raise ValueError(
                f"reactant {r.smiles!r} has invalid partial pressure {pressure!r} bar"
            )
        out[r.smiles] = pressure
    return out


def _site_is_occupied(G: nx.Graph, site: AdsorbateSite, member_index: int) -> bool:
    return site._member_is_occupied(G, site.member_node_ids[member_index])


def is_clique_blocked(
    G: nx.Graph, site: AdsorbateSite, member_index: int,
) -> bool:
    """Return True if any *other* occupied adsorbate shares an exact clique.

    Two adsorbate atoms that bind to exactly the same set of surface atoms
    cannot physically co-exist.  When the current member's bonding clique is
    already claimed by an occupied neighbour, the site is blocked and neither
    adsorption (for an empty member) nor lateral-class classification of the
    member should be attempted.

    Uses the ``G.graph["occupied_by_clique"]`` reverse index built by
    :func:`~ogkmc.sites.adsorbate.find_adsorbate_sites` and maintained
    by :func:`~ogkmc.kmc.engine._set_member_occupied`.
    """
    member_cliques = getattr(site, "_member_cliques", None)
    occupied_by_clique = G.graph.get("occupied_by_clique")
    node_ids = site.member_node_ids[member_index]
    member_id_set = frozenset(node_ids)

    if member_cliques is not None and occupied_by_clique is not None:
        for clq in member_cliques[member_index]:
            occ_nodes = occupied_by_clique.get(clq)
            if occ_nodes and not occ_nodes.issubset(member_id_set):
                return True
        return False

    # If the reverse index is unavailable, scan the full graph.
    member_cliques_set: set[frozenset] = set()
    for nid in node_ids:
        if nid not in G:
            continue
        clq = G.nodes[nid].get("clique")
        if clq is not None:
            member_cliques_set.add(clq)

    if not member_cliques_set:
        return False

    for n, d in G.nodes(data=True):
        if n in member_id_set:
            continue
        if d.get("type") != "adsorbate":
            continue
        if not d.get("occupied", False):
            continue
        clq = d.get("clique")
        if clq is not None and clq in member_cliques_set:
            return True
    return False


# ---------------------------------------------------------------------------
# Reaction-energetics helpers
# ---------------------------------------------------------------------------


def _energetics_cached(
    lc: AdsorbateSiteLateral,
    e_gas: float,
    occupied: bool,
    *,
    temperature: float,
    transmission_coefficient: float = DEFAULT_TRANSMISSION_COEFFICIENT,
    g_gas: float | None = None,
    pressure_bar: float = 1.0,
) -> tuple[float, float, float]:
    """Return ``(delta_e, barrier, rate)`` with caching of *both* directions.

    When the lateral class has free-energy fields populated
    (``g_occupied`` / ``g_unoccupied``) AND a *g_gas* is provided, the
    rate is derived from ΔG instead of ΔE, with the adsorption (forward)
    direction additionally multiplied by *pressure_bar* so that the
    persisted ΔG / barriers stay at the 1 bar standard state.
    """
    if not np.isfinite(float(e_gas)):
        raise ValueError(f"gas-phase energy must be finite, got {e_gas!r}")
    if not np.isfinite(float(pressure_bar)) or float(pressure_bar) < 0.0:
        raise ValueError(f"partial pressure must be finite and >= 0, got {pressure_bar!r}")
    use_g = (
        g_gas is not None
        and getattr(lc, "g_occupied",   None) is not None
        and getattr(lc, "g_unoccupied", None) is not None
    )
    if use_g:
        e_occ_used   = float(lc.g_occupied)    # type: ignore[arg-type]
        e_unocc_used = float(lc.g_unoccupied)  # type: ignore[arg-type]
        e_gas_used   = float(g_gas)            # type: ignore[arg-type]
    else:
        e_occ_used   = float(lc.energy_occupied)    # type: ignore[arg-type]
        e_unocc_used = float(lc.energy_unoccupied)  # type: ignore[arg-type]
        e_gas_used   = float(e_gas)
    # Exact inputs keep tiny positive coefficients distinct from zero.
    # Include the selected energies so old rounded checkpoint keys cannot hit.
    key = (
        float(temperature),
        float(transmission_coefficient),
        e_occ_used, e_unocc_used, e_gas_used,
        float(pressure_bar),
        bool(occupied),
        bool(use_g),
    )
    cache: dict | None = getattr(lc, "_rate_cache", None)
    if cache is None:
        cache = {}
        lc._rate_cache = cache
    hit = cache.get(key)
    if hit is not None:
        return hit

    state_values = (e_occ_used, e_unocc_used, e_gas_used)
    if not all(np.isfinite(value) for value in state_values):
        raise ValueError(f"reaction energies must be finite, got {state_values!r}")

    if occupied:                       # desorption
        delta_e = e_unocc_used + e_gas_used - e_occ_used
    else:                              # adsorption
        delta_e = e_occ_used - (e_unocc_used + e_gas_used)

    barrier  = max(EA_MIN, delta_e + EA_MIN)
    prefactor, kT = _eyring_prefactor(temperature, transmission_coefficient)
    rate = float(prefactor * np.exp(-barrier / kT))
    # Adsorption: multiply by reactant partial pressure (bar) so the
    # persisted barrier remains at the 1 bar reference.
    if not occupied:
        rate *= max(0.0, float(pressure_bar))
    if not all(np.isfinite(value) for value in (delta_e, barrier, rate)):
        raise ValueError(
            f"adsorption energetics produced non-finite values: "
            f"delta={delta_e!r}, barrier={barrier!r}, rate={rate!r}"
        )

    out = (float(delta_e), float(barrier), rate)
    cache[key] = out

    other_key = key[:-2] + (not bool(occupied), bool(use_g))
    if other_key not in cache:
        other_occ = not bool(occupied)
        if other_occ:
            other_de = e_unocc_used + e_gas_used - e_occ_used
        else:
            other_de = e_occ_used - (e_unocc_used + e_gas_used)
        other_barrier = max(EA_MIN, other_de + EA_MIN)
        other_rate    = float(prefactor * np.exp(-other_barrier / kT))
        if not other_occ:
            other_rate *= max(0.0, float(pressure_bar))
        cache[other_key] = (
            float(other_de), float(other_barrier), other_rate,
        )

    return out


def _energetics(
    lc: AdsorbateSiteLateral,
    e_gas: float,
    occupied: bool,
    *,
    temperature: float,
    transmission_coefficient: float = DEFAULT_TRANSMISSION_COEFFICIENT,
    g_gas: float | None = None,
    pressure_bar: float = 1.0,
) -> tuple[float, float, float]:
    """Backwards-compatible wrapper around :func:`_energetics_cached`."""
    return _energetics_cached(
        lc, e_gas, occupied,
        temperature              = temperature,
        transmission_coefficient = transmission_coefficient,
        g_gas                    = g_gas,
        pressure_bar             = pressure_bar,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _replace_cached_member_reaction(
    site: AdsorbateSite,
    member_index: int,
    reaction: AdsorptionReaction | None,
) -> None:
    """Keep the compatibility per-site reaction list member-consistent."""
    reactions = [
        candidate
        for candidate in (getattr(site, "applicable_reactions", None) or [])
        if int(candidate.member_index) != int(member_index)
    ]
    if reaction is not None:
        reactions.append(reaction)
    reactions.sort(key=lambda candidate: int(candidate.member_index))
    site.applicable_reactions = reactions


def get_applicable_reaction_for_member(
    G: nx.Graph,
    site: AdsorbateSite,
    member_index: int,
    calculator,
    gas_energies: dict[str, float],
    *,
    temperature: float,
    transmission_coefficient: float = DEFAULT_TRANSMISSION_COEFFICIENT,
    frozen_indices: list[int] | None = None,
    fmax: float = 0.05,
    max_steps: int = 200,
    optimizer: str = DEFAULT_OPTIMIZER,
    optimizer_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
    lateral_interactions: bool = True,
    lateral_shells: int = LATERAL_SHELLS_DEFAULT,
    gas_g: dict[str, float] | None = None,
    partial_pressures: dict[str, float] | None = None,
    free_energy_options=None,
    vib_cache_root: str | None = None,
    calculation_cache_root: str | None = None,
    calculation_cache_lookup_enabled: bool = False,
    update_site_cache: bool = True,
) -> AdsorptionReaction | None:
    """Evaluate one concrete site member using its current environment."""
    if site.reactant not in gas_energies:
        raise KeyError(
            f"No gas-phase energy supplied for reactant SMILES "
            f"{site.reactant!r}.  Pass it via the ``reactants`` argument."
        )
    index = int(member_index)
    if not hasattr(site, "_member_lc"):
        site._member_lc = {}

    reaction: AdsorptionReaction | None = None
    if is_clique_blocked(G, site, index):
        site._member_lc.pop(index, None)
        if verbose:
            print(f"  BLOCKED iso={site.iso_class} m={index}: clique blocked")
    else:
        try:
            lc = classify_member(
                check_adsorbate_site_lateral,
                G,
                site,
                index,
                n_shells=lateral_shells,
                ignore_lateral=not lateral_interactions,
            )
        except (ValueError, IndexError) as exc:
            site._member_lc.pop(index, None)
            if verbose:
                print(
                    f"  WARNING iso={site.iso_class} m={index}: "
                    f"lateral check skipped ({exc})"
                )
        else:
            if lc.stable is None:
                note_diagnostic("adsorption", site, lc)
                try:
                    check_site_stability(
                        G,
                        site,
                        index,
                        lc,
                        calculator,
                        frozen_indices=frozen_indices,
                        fmax=fmax,
                        max_steps=max_steps,
                        optimizer=optimizer,
                        optimizer_kwargs=optimizer_kwargs,
                        verbose=verbose,
                        free_energy_options=free_energy_options,
                        free_energy_temperature_k=float(temperature),
                        vib_cache_root=vib_cache_root,
                        calculation_cache_root=calculation_cache_root,
                        calculation_cache_lookup_enabled=(
                            calculation_cache_lookup_enabled
                        ),
                    )
                except SiteStabilityError as exc:
                    lc.stable = False
                    lc.invalid_reason = f"{type(exc).__name__}: {exc}"
                    if verbose:
                        print(
                            f"  INVALID iso={site.iso_class} m={index} "
                            f"lat={lc.lateral_class}: "
                            f"{type(exc).__name__}: {exc}"
                        )

            if (
                lc.stable
                and lc.energy_occupied is not None
                and lc.energy_unoccupied is not None
            ):
                site._member_lc[index] = lc
                e_gas = float(gas_energies[site.reactant])
                g_gas_value = (
                    float(gas_g[site.reactant])
                    if gas_g is not None and site.reactant in gas_g
                    else None
                )
                pressure_bar = float(
                    (partial_pressures or {}).get(site.reactant, 1.0)
                )
                occupied = _site_is_occupied(G, site, index)
                kind = "desorption" if occupied else "adsorption"
                delta_e, barrier, rate = _energetics_cached(
                    lc,
                    e_gas,
                    occupied,
                    temperature=temperature,
                    transmission_coefficient=transmission_coefficient,
                    g_gas=g_gas_value,
                    pressure_bar=pressure_bar,
                )
                reaction = AdsorptionReaction(
                    kind=kind,
                    site=site,
                    member_index=index,
                    lateral_class=lc,
                    delta_e=delta_e,
                    barrier=barrier,
                    rate=rate,
                )
            else:
                site._member_lc.pop(index, None)

    if update_site_cache:
        _replace_cached_member_reaction(site, index, reaction)
    return reaction


def get_applicable_reactions(
    G: nx.Graph,
    site: AdsorbateSite,
    calculator,
    gas_energies: dict[str, float],
    *,
    temperature: float,
    transmission_coefficient: float = DEFAULT_TRANSMISSION_COEFFICIENT,
    frozen_indices: list[int] | None = None,
    fmax: float = 0.05,
    max_steps: int = 200,
    optimizer: str = DEFAULT_OPTIMIZER,
    optimizer_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
    lateral_interactions: bool = True,
    lateral_shells: int = LATERAL_SHELLS_DEFAULT,
    gas_g: dict[str, float] | None = None,
    partial_pressures: dict[str, float] | None = None,
    free_energy_options=None,
    vib_cache_root: str | None = None,
    calculation_cache_root: str | None = None,
    calculation_cache_lookup_enabled: bool = False,
) -> list[AdsorptionReaction]:
    """Enumerate all applicable adsorption / desorption events for one site.

    Parameters
    ----------
    lateral_interactions : bool
        When ``False``, neighbouring occupied adsorbate nodes are ignored
        when building the lateral ego-graph, so every member is always
        classified into the single bare lat0.  Default ``True``.
    lateral_shells : int
        Number of surface-neighbour shells included in lateral
        classification.  Defaults to :data:`LATERAL_SHELLS_DEFAULT`.
    gas_g : dict[str, float] | None
        Optional ``{smiles: G_gas_eV}`` lookup used for ΔG-based rates
        when free-energy mode is enabled.  When omitted, the rate falls
        back to electronic ΔE.
    partial_pressures : dict[str, float] | None
        Optional ``{smiles: pressure_bar}`` lookup; the adsorption rate
        for each species is multiplied by its partial pressure (default
        1 bar when missing).
    free_energy_options
        Forwarded to :func:`ogkmc.sites.stability.adsorption.check_site_stability`
        so that harmonic vibrations are computed for every newly-stable
        lateral class.
    vib_cache_root : str | None
        Forwarded to :func:`check_site_stability` for the ASE
        ``Vibrations`` cache.
    """
    if site.reactant not in gas_energies:
        raise KeyError(
            f"No gas-phase energy supplied for reactant SMILES "
            f"{site.reactant!r}.  Pass it via the ``reactants`` argument."
        )
    reactions: list[AdsorptionReaction] = []
    # Publish the live list before the first expensive member calculation.
    # If a later relaxation/NEB raises, KMC's emergency persistence pass can
    # still retain every reaction completed earlier in this site sweep.
    site.applicable_reactions = reactions

    for m_idx in range(len(site.member_node_ids)):
        reaction = get_applicable_reaction_for_member(
            G,
            site,
            m_idx,
            calculator,
            gas_energies,
            temperature=temperature,
            transmission_coefficient=transmission_coefficient,
            frozen_indices=frozen_indices,
            fmax=fmax,
            max_steps=max_steps,
            optimizer=optimizer,
            optimizer_kwargs=optimizer_kwargs,
            verbose=verbose,
            lateral_interactions=lateral_interactions,
            lateral_shells=lateral_shells,
            gas_g=gas_g,
            partial_pressures=partial_pressures,
            free_energy_options=free_energy_options,
            vib_cache_root=vib_cache_root,
            calculation_cache_root=calculation_cache_root,
            calculation_cache_lookup_enabled=calculation_cache_lookup_enabled,
            update_site_cache=False,
        )
        if reaction is not None:
            reactions.append(reaction)

    return reactions


def compute_all_reactions(
    G: nx.Graph,
    adsorbate_sites: list[AdsorbateSite],
    calculator,
    reactants: Reactant | Iterable[Reactant] | dict | None,
    *,
    temperature: float,
    transmission_coefficient: float = DEFAULT_TRANSMISSION_COEFFICIENT,
    frozen_indices: list[int] | None = None,
    fmax: float = 0.05,
    max_steps: int = 200,
    optimizer: str = DEFAULT_OPTIMIZER,
    optimizer_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
    lateral_interactions: bool = True,
    lateral_shells: int = LATERAL_SHELLS_DEFAULT,
    gas_g: dict[str, float] | None = None,
    partial_pressures: dict[str, float] | None = None,
    free_energy_options=None,
    vib_cache_root: str | None = None,
    calculation_cache_root: str | None = None,
    calculation_cache_lookup_enabled: bool = False,
) -> list[AdsorptionReaction]:
    """Compute applicable reactions for every site and return the flat list."""
    gas_energies = _build_gas_energy_lookup(reactants)

    all_reactions: list[AdsorptionReaction] = []
    if (
        isinstance(calculator, CalculatorPool)
        and len(calculator) > 1
        and len(adsorbate_sites) > 1
        and not calculator_batch_active()
    ):
        def _one(site: AdsorbateSite) -> list[AdsorptionReaction]:
            with calculator_batch_context():
                return get_applicable_reactions(
                    G, site, calculator, gas_energies,
                    temperature              = temperature,
                    transmission_coefficient = transmission_coefficient,
                    frozen_indices           = frozen_indices,
                    fmax                     = fmax,
                    max_steps                = max_steps,
                    optimizer                = optimizer,
                    optimizer_kwargs         = optimizer_kwargs,
                    verbose                  = verbose,
                    lateral_interactions     = lateral_interactions,
                    lateral_shells           = lateral_shells,
                    gas_g                    = gas_g,
                    partial_pressures        = partial_pressures,
                    free_energy_options      = free_energy_options,
                    vib_cache_root           = vib_cache_root,
                    calculation_cache_root   = calculation_cache_root,
                    calculation_cache_lookup_enabled = (
                        calculation_cache_lookup_enabled
                    ),
                )

        futures = [
            calculator.submit(copy_context().run, _one, site)
            for site in adsorbate_sites
        ]
        for reactions in calculator.gather(futures):
            all_reactions.extend(reactions)
        return all_reactions

    for site in adsorbate_sites:
        rxns = get_applicable_reactions(
            G, site, calculator, gas_energies,
            temperature              = temperature,
            transmission_coefficient = transmission_coefficient,
            frozen_indices           = frozen_indices,
            fmax                     = fmax,
            max_steps                = max_steps,
            optimizer                = optimizer,
            optimizer_kwargs         = optimizer_kwargs,
            verbose                  = verbose,
            lateral_interactions     = lateral_interactions,
            lateral_shells           = lateral_shells,
            gas_g                    = gas_g,
            partial_pressures        = partial_pressures,
            free_energy_options      = free_energy_options,
            vib_cache_root           = vib_cache_root,
            calculation_cache_root   = calculation_cache_root,
            calculation_cache_lookup_enabled = calculation_cache_lookup_enabled,
        )
        all_reactions.extend(rxns)
    return all_reactions


def gather_all_applicable_reactions(
    adsorbate_sites: list[AdsorbateSite],
) -> list[AdsorptionReaction]:
    """Flatten every site's cached ``applicable_reactions`` into one list."""
    out: list[AdsorptionReaction] = []
    for site in adsorbate_sites:
        rxns = getattr(site, "applicable_reactions", None) or []
        out.extend(rxns)
    return out


# ---------------------------------------------------------------------------
# Fast single-member re-evaluation (KMC inner loop)
# ---------------------------------------------------------------------------

def fast_reaction_for_member(
    G: nx.Graph,
    site: AdsorbateSite,
    member_index: int,
    gas_energies: dict[str, float],
    *,
    temperature: float,
    transmission_coefficient: float = DEFAULT_TRANSMISSION_COEFFICIENT,
    gas_g: dict[str, float] | None = None,
    partial_pressures: dict[str, float] | None = None,
) -> AdsorptionReaction | None:
    """Build the current AdsorptionReaction for one member from cached state."""
    if is_clique_blocked(G, site, member_index):
        return None

    member_lc: dict | None = getattr(site, "_member_lc", None)
    lc = member_lc.get(member_index) if member_lc is not None else None
    if lc is None or not lc.stable:
        return None
    if lc.energy_occupied is None or lc.energy_unoccupied is None:
        return None

    e_gas = gas_energies.get(site.reactant)
    if e_gas is None:
        return None
    g_gas = (
        float(gas_g[site.reactant])
        if gas_g is not None and site.reactant in gas_g
        else None
    )
    pressure_bar = float(
        (partial_pressures or {}).get(site.reactant, 1.0)
    )

    occ = _site_is_occupied(G, site, member_index)
    kind = "desorption" if occ else "adsorption"
    delta_e, barrier, rate = _energetics_cached(
        lc, e_gas, occ,
        temperature              = temperature,
        transmission_coefficient = transmission_coefficient,
        g_gas                    = g_gas,
        pressure_bar             = pressure_bar,
    )
    return AdsorptionReaction(
        kind          = kind,
        site          = site,
        member_index  = member_index,
        lateral_class = lc,
        delta_e       = delta_e,
        barrier       = barrier,
        rate          = rate,
    )
