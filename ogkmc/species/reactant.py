"""
ogkmc.species.reactant
=================
Convert a SMILES string into an optimised 3-D :class:`~ase.Atoms` object,
its atom-connectivity graph, and the metadata needed to place it onto a
surface as a multi-atom adsorbate.

Pipeline
--------
1. Parse SMILES with RDKit and embed a 3-D conformer (ETKDGv3 + MMFF94).
2. Optionally refine with an ASE calculator via the configured optimizer and stamp the
   relaxed total energy onto the :class:`Reactant`.
3. Tag every atom as ``surface = 2`` (molecules will adsorb onto a
   surface; they are neither bulk nor surface themselves).
4. Build a :class:`networkx.Graph` via :func:`~ogkmc.core.graph.build_graph`
   and validate its atom identities and bonds against the requested molecule.
5. Compute intramolecular automorphism orbits (per element) — the
   "unique nodes" used for de-duplicating equivalent anchor permutations
   in :mod:`ogkmc.sites.adsorbate`.
6. Run a convex-hull pass to identify which atoms are *exposed* and
   therefore eligible to bond to a surface (the **anchor atoms**).

Typical usage
-------------
::

    from ase.calculators.emt import EMT
    from ogkmc.species.reactant import build_reactant

    co = build_reactant("[C-]#[O+]", calculator=EMT())
    print(co.atoms.get_chemical_formula())   # CO
    print(co.energy)                         # eV  (nan without calculator)
    print(co.unique_nodes)                   # {'C': [[0]], 'O': [[1]]}
    print(co.anchor_atoms)                   # [0, 1]   (diatomic → both)

Dependencies
------------
* RDKit  (``conda install -c conda-forge rdkit`` or ``pip install rdkit``)
* ASE
* networkx
* scipy  (for :class:`scipy.spatial.ConvexHull`)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real
from typing import Any

import numpy as np
import networkx as nx
from networkx.algorithms import isomorphism

from ase import Atoms
from ase.optimize import BFGS, FIRE, LBFGS, MDMin

from ogkmc.core.graph import build_graph
from ogkmc.core.atom_metadata import node_mass, physical_node_match
from ogkmc.core.constants import NL_MULT_DEFAULT, RANDOM_SEED
from ogkmc.io.calculators import acquire_calculator
from ogkmc.io.atoms import copy_atoms_with_results
from ogkmc.species.smiles import (
    canonical_atom_inventory_smiles, molecule_from_smiles, SmilesError, smiles_to_dirname,
)
from ogkmc.utils.logging import get_logger
from ogkmc.utils.optimizers import (
    DEFAULT_OPTIMIZER,
    REGULAR_OPTIMIZERS,
    normalize_optimizer_name,
    normalize_optimizer_kwargs,
)
from ogkmc.utils.rdkit_logging import silence_rdkit_warnings

_log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Public errors and dataclass
# ---------------------------------------------------------------------------

class ReactantDefinitionError(ValueError):
    """The supplied molecular definition cannot produce a reactant.

    This exception is reserved for deterministic input/chemistry failures,
    such as an invalid SMILES string or a molecule for which RDKit cannot
    construct a 3-D conformer.  Calculator, optimisation, I/O, and runtime
    failures deliberately use other exception types so callers can retry
    them without permanently classifying the species as invalid.
    """


class ReactantConnectivityError(RuntimeError):
    """The generated gas structure does not represent the requested molecule.

    Unrelaxed geometry or atom-identity errors remain explicit failures.
    """


class ReactantGasUnstableError(ReactantConnectivityError):
    """Gas relaxation changed connectivity; exclude this species from discovery."""


@dataclass
class Reactant:
    """A molecule represented as an optimised :class:`~ase.Atoms` object,
    its atom-connectivity graph, and the metadata needed to place it onto
    a surface as a multi-atom adsorbate.

    Attributes
    ----------
    smiles : str
        SMILES string the structure was built from.
    atoms : Atoms
        3-D geometry (optionally calculator-relaxed).  Every atom has
        ``atoms.arrays["surface"] = 2`` (adsorbate) because molecules
        are neither bulk nor surface — they will adsorb onto the surface.
    graph : nx.Graph
        Connectivity graph built by :func:`~ogkmc.core.graph.build_graph`.
        Node attributes: ``element``, ``position``, ``index``,
        ``type`` (always ``"adsorbate"``), ``covalent_radius``.
    energy : float
        Gas-phase electronic energy in eV, including ``energy_correction_ev``.
        ``nan`` if no calculator was supplied to :func:`build_reactant`.
        Used as the gas-phase reference
        ``E_gas`` in :func:`ogkmc.sites.adsorbate.optimise_unique_configurations`.
    unique_nodes : dict[str, list[list[int]]]
        Orbits of the intramolecular automorphism group, keyed by
        element.  Two atom indices in the same orbit are equivalent under
        the molecule's own graph symmetry (with element labels matched)
        and therefore produce identical configurations when used as
        anchors.  Computed by :func:`find_unique_atoms`.
    anchor_atoms : list[int]
        Exposed atom indices eligible to bond to the surface, including
        hydrogen by default. Computed by :func:`find_anchor_atoms`.
    anchor_orbit : dict[int, int]
        Anchor index → orbit id.  Anchors sharing an id belong to the
        same intramolecular orbit and produce equivalent placements when
        the configuration enumerator deduplicates by anchor permutation.
    """
    smiles       : str
    atoms        : Atoms
    graph        : nx.Graph
    energy       : float                       = field(default=float("nan"))
    unique_nodes : dict                        = field(default_factory=dict)
    anchor_atoms : list                        = field(default_factory=list)
    anchor_orbit : dict                        = field(default_factory=dict)
    # The free-energy module populates these vibrational fields.
    #: Gibbs free-energy correction relative to ``energy`` (eV) at the
    #: simulation T / p.  ``nan`` when free-energy mode is disabled.
    g_correction : float                       = field(default=float("nan"))
    #: Absolute gas-phase Gibbs free energy (eV) — equal to ``energy +
    #: g_correction``.  Cached so the rate code does not have to redo the
    #: addition.
    gibbs_energy : float                       = field(default=float("nan"))
    #: Zero-point energy (eV).
    zpe          : float                       = field(default=float("nan"))
    #: Standard-state entropy (eV/K).
    entropy      : float                       = field(default=float("nan"))
    #: Real vibrational mode energies (eV).
    frequencies_ev : list                      = field(default_factory=list)
    #: Imaginary / spurious low-mode energies (eV) — kept for audit.
    imaginary_ev   : list                      = field(default_factory=list)
    #: Partial pressure (bar) of this reactant — multiplies the
    #: adsorption rate in :func:`ogkmc.reactions.adsorption._energetics_cached`
    #: so the persisted ΔG / barrier remain at the 1-bar reference.
    partial_pressure_bar : float               = 1.0
    #: Free-floating dict for thermochemistry metadata, including geometry,
    #: rotational-symmetry inference, spin, temperature, and pressure.
    thermo_meta  : dict                        = field(default_factory=dict)
    #: SMILES with every simulated H explicit; preserves the feed label while
    #: retaining its configured H policy for subsequent bond-network growth.
    atom_inventory_smiles : str                = ""
    #: Signed offset already included in energy and, when computed, gibbs_energy.
    energy_correction_ev : float               = 0.0


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _molecule_from_smiles(smiles: str, *, add_hydrogens: bool):
    """Parse the exact indexed atom/bond inventory used for gas construction."""
    try:
        return molecule_from_smiles(smiles, add_hydrogens=add_hydrogens)
    except SmilesError as exc:
        raise ReactantDefinitionError(str(exc)) from exc


def _validate_reactant_graph(
    graph: nx.Graph, smiles: str, *, add_hydrogens: bool, nl_mult: float,
    relaxed: bool = False,
) -> None:
    """Require the produced graph to match the intended indexed bond graph.

    ASE optimization retains atom order, so comparing indexed bonds also
    prevents an isomorphism from concealing transfers between distinct atoms.
    Graph edges encode adjacency only, not bond order or stereochemistry.
    """
    molecule = _molecule_from_smiles(smiles, add_hydrogens=add_hydrogens)
    expected_nodes = set(range(molecule.GetNumAtoms()))
    if set(graph) != expected_nodes:
        raise ReactantConnectivityError(
            f"Gas structure for {smiles!r} has atom indices {sorted(graph)!r}; "
            f"expected {sorted(expected_nodes)!r} from the requested molecule"
        )
    for atom in molecule.GetAtoms():
        index = atom.GetIdx()
        expected: dict[str, Any] = {"element": atom.GetSymbol()}
        if atom.GetIsotope():
            expected["atom_arrays"] = {"masses": atom.GetMass()}
        actual = graph.nodes[index]
        if actual.get("element") != expected["element"] or node_mass(actual) != node_mass(expected):
            raise ReactantConnectivityError(
                f"Gas structure for {smiles!r} changed atom {index}: expected "
                f"{expected['element']} with mass {node_mass(expected):g} u, got "
                f"{actual.get('element')} with mass {node_mass(actual):g} u"
            )
    expected_bonds = {
        tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())))
        for bond in molecule.GetBonds()
    }
    actual_bonds = {tuple(sorted(edge)) for edge in graph.edges()}
    missing = sorted(expected_bonds - actual_bonds)
    extra = sorted(actual_bonds - expected_bonds)
    if missing or extra:
        error_type = ReactantGasUnstableError if relaxed else ReactantConnectivityError
        raise error_type(
            f"Gas structure for {smiles!r} does not match its requested connectivity "
            f"(nl_mult={nl_mult:g}): missing bonds {missing!r}; extra bonds {extra!r}. "
            "Bond pairs use zero-based indices in the constructed molecule. "
            "Check the generated geometry and neighbor-list cutoff."
        )


def _smiles_to_atoms(
    smiles: str,
    *,
    add_hydrogens: bool = True,
    random_seed: int = RANDOM_SEED,
) -> Atoms:
    """Convert a SMILES string to a 3-D :class:`~ase.Atoms` object.

    Uses RDKit ETKDGv3 for conformer embedding followed by MMFF94 force-field
    minimisation to give a reasonable starting geometry.

    Parameters
    ----------
    smiles : str
    add_hydrogens : bool
        Whether to add explicit hydrogens.  Default ``True``.  Hydrogens
        are only added to atoms whose SMILES specification implies them
        (i.e. those with a non-zero implicit-H count); explicit-H atoms
        and atoms with closed valences (``[O]``, ``[Au]``, …) are left
        untouched.  Pass ``add_hydrogens=False`` to skip this entirely.
    random_seed : int
        Seed used by both the ETKDGv3 embedder and its random-coordinate
        fallback.  Default :data:`~ogkmc.core.constants.RANDOM_SEED`.

    Returns
    -------
    Atoms
        Non-periodic structure with no calculator attached.
    """
    silence_rdkit_warnings()
    try:
        from rdkit.Chem import AllChem
    except ImportError as e:
        raise ImportError(
            "RDKit is required for SMILES parsing.  "
            "Install it with:  conda install -c conda-forge rdkit"
        ) from e

    mol = _molecule_from_smiles(smiles, add_hydrogens=add_hydrogens)

    params = AllChem.ETKDGv3()
    params.randomSeed = int(random_seed)
    result = AllChem.EmbedMolecule(mol, params)
    if result == -1:
        fallback = AllChem.EmbedParameters()
        fallback.randomSeed = int(random_seed)
        fallback.useRandomCoords = True
        if AllChem.EmbedMolecule(mol, fallback) == -1:
            raise ReactantDefinitionError(
                f"RDKit could not embed a 3D conformer for SMILES: {smiles!r}. "
                "Both ETKDGv3 and the random fallback embedder failed. "
                "Try a different SMILES representation or simplify the molecule."
            )

    # Quick MMFF94 pre-relaxation in RDKit before handing to ASE
    AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)

    conf      = mol.GetConformer()
    positions = conf.GetPositions()                        # (N, 3)  Å
    numbers   = [atom.GetAtomicNum() for atom in mol.GetAtoms()]

    atoms = Atoms(numbers=numbers, positions=positions, pbc=False)
    # Atomic numbers alone erase isotopes such as [2H] and [13C]. Retain ASE's
    # default masses for unlabelled atoms and RDKit's mass for explicit isotopes.
    isotope_atoms = [atom for atom in mol.GetAtoms() if atom.GetIsotope()]
    if isotope_atoms:
        masses = atoms.get_masses()
        for atom in isotope_atoms:
            masses[atom.GetIdx()] = atom.GetMass()
        atoms.set_masses(masses)
    atoms.center(vacuum=6.0)   # add vacuum so periodic-code tools don't complain
    return atoms


def _optimise(
    atoms: Atoms,
    calculator,
    *,
    fmax: float = 0.05,
    steps: int = 500,
    logfile: str = "/dev/null",
    optimizer: str = DEFAULT_OPTIMIZER,
    optimizer_kwargs: Mapping[str, Any] | None = None,
) -> None:
    """Relax *atoms* in-place with *calculator* using an ASE optimizer.

    Parameters
    ----------
    atoms : Atoms
        Modified in-place.
    calculator
        Any ASE-compatible calculator.
    fmax : float
        Convergence threshold (eV/Å).  Default 0.05.
    steps : int
        Maximum optimisation steps.  Default 500.
    logfile : str
        Path for the optimizer log.  Default ``"/dev/null"`` (silent).
    """
    atoms.calc = calculator
    optimizer_name = normalize_optimizer_name(
        optimizer,
        allowed=REGULAR_OPTIMIZERS,
        setting="optimizer",
    )
    optimizer_cls = {
        "lbfgs": LBFGS,
        "bfgs": BFGS,
        "fire": FIRE,
        "mdmin": MDMin,
    }[optimizer_name]
    constructor_kwargs = normalize_optimizer_kwargs(
        optimizer_name,
        optimizer_kwargs,
        allowed=REGULAR_OPTIMIZERS,
        setting="optimizer_kwargs",
    )
    opt = optimizer_cls(atoms, logfile=logfile, **constructor_kwargs)
    opt.run(fmax=fmax, steps=steps)
    if not opt.converged():
        raise RuntimeError(
            f"gas-phase optimization did not converge within {steps} steps "
            f"at fmax={fmax} eV/Å"
        )


def _requires_full_periodic_boundaries(calculator) -> bool:
    """Return whether *calculator* rejects non-periodic ASE atoms.

    ASE's VASP calculator requires all three periodic-boundary flags even for
    an isolated molecule in a vacuum cell.  Gas reactants remain logically
    non-periodic; :func:`build_reactant` promotes them only while VASP is
    evaluating energies and forces.
    """
    from ase.calculators.vasp import Vasp

    return isinstance(calculator, Vasp)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Public API — analysis helpers
# ---------------------------------------------------------------------------

def find_unique_atoms(reactant: "Reactant") -> dict[str, list[list[int]]]:
    """Return intramolecular automorphism orbits of *reactant.graph*, by element.

    Two atoms are in the same orbit if there exists a graph automorphism
    preserving elements and per-atom inputs (including isotope masses) that
    maps one to the other. The grouping is partitioned by chemical element.

    Algorithm
    ---------
    Use :func:`networkx.algorithms.isomorphism.GraphMatcher.isomorphisms_iter`
    to enumerate every automorphism of the reactant graph onto itself.
    For each atom *i*, collect every image *σ(i)* across all
    automorphisms — this is the orbit of *i*.  Identical orbits are
    deduplicated.

    For molecules with no non-trivial automorphisms (e.g. CO), every
    atom is its own singleton orbit.

    Parameters
    ----------
    reactant : Reactant

    Returns
    -------
    dict[str, list[list[int]]]
        ``{element: [orbit_1, orbit_2, ...]}``, where each orbit is a
        sorted list of atom indices.

    Examples
    --------
    >>> r = build_reactant("O")            # H2O (no calculator needed)
    >>> find_unique_atoms(r)
    {'O': [[0]], 'H': [[1, 2]]}
    """
    G = reactant.graph
    node_match = physical_node_match
    gm = isomorphism.GraphMatcher(G, G, node_match=node_match)

    # orbit[i] = set of nodes that node i is mapped to under any automorphism
    orbits: dict[int, set[int]] = {n: {n} for n in G.nodes}
    for mapping in gm.isomorphisms_iter():
        for src, dst in mapping.items():
            orbits[src].add(dst)

    seen: set[frozenset] = set()
    by_element: dict[str, list[list[int]]] = {}
    for n in sorted(G.nodes):
        orb = frozenset(orbits[n])
        if orb in seen:
            continue
        seen.add(orb)
        elem = G.nodes[n]["element"]
        by_element.setdefault(elem, []).append(sorted(int(x) for x in orb))

    for elem in by_element:
        by_element[elem].sort(key=lambda lst: lst[0])

    return by_element


def find_anchor_atoms(
    reactant: "Reactant",
    *,
    hull_tol: float = 0.1,
    exclude_hydrogen_anchors: bool = False,
) -> list[int]:
    """Return the atom indices of *reactant* exposed on its convex hull.

    Anchor atoms are the candidates eligible to bond to a surface in
    :func:`ogkmc.sites.adsorbate.enumerate_configurations`.  An atom is
    considered exposed if **either**:

    * it is a vertex of the convex hull of the relaxed Cartesian
      coordinates, **or**
    * its atom centre lies within *hull_tol* Å of any hull facet — i.e. it
      is almost coplanar with the molecular exterior but was not selected
      as a strict hull vertex.

    For fewer than four atoms or a degenerate hull, every atom is treated
    as geometrically exposed before any optional hydrogen filtering.

    Parameters
    ----------
    reactant : Reactant
    hull_tol : float
        Centre-to-facet tolerance in Å for deciding whether a non-vertex
        atom is close enough to the molecular exterior to count as exposed.
        Default 0.1.
    exclude_hydrogen_anchors : bool
        If true, drop exposed H atoms when at least one non-H atom is
        exposed. Methane retains its four H anchors in either mode.

    Returns
    -------
    list[int]
        Sorted unique anchor indices (atom indices in
        ``reactant.atoms``).
    """
    from scipy.spatial import ConvexHull, QhullError

    def eligible(exposed_atoms: set[int]) -> list[int]:
        if exclude_hydrogen_anchors:
            symbols = reactant.atoms.get_chemical_symbols()
            heavy = {i for i in exposed_atoms if symbols[i] != "H"}
            if heavy:
                return sorted(heavy)
        return sorted(exposed_atoms)

    pts = reactant.atoms.get_positions()
    n_atoms = len(pts)
    if n_atoms < 4:
        return eligible(set(range(n_atoms)))

    try:
        hull = ConvexHull(pts)
    except QhullError:
        # Coplanar / collinear → every atom is treated as an anchor.
        return eligible(set(range(n_atoms)))

    exposed: set[int] = set(int(v) for v in hull.vertices)

    eqs     = hull.equations                 # (n_facets, 4) – a x + b y + c z + d = 0
    normals = eqs[:, :3]
    offsets = eqs[:, 3]
    for i in range(n_atoms):
        if i in exposed:
            continue
        # signed distance is negative inside hull, zero on facet, positive outside.
        signed = normals @ pts[i] + offsets
        if np.any(signed >= -float(hull_tol)):
            exposed.add(i)

    return eligible(exposed)


# ---------------------------------------------------------------------------
# Public API — main entry point
# ---------------------------------------------------------------------------

def build_reactant(
    smiles: str,
    *,
    calculator=None,
    add_hydrogens: bool = True,
    fmax: float = 0.05,
    steps: int = 500,
    optimizer: str = DEFAULT_OPTIMIZER,
    optimizer_kwargs: Mapping[str, Any] | None = None,
    nl_mult: float = NL_MULT_DEFAULT,
    random_seed: int = RANDOM_SEED,
    hull_tol: float = 0.1,
    exclude_hydrogen_anchors: bool = False,
    free_energy_options=None,
    free_energy_temperature_k: float | None = None,
    partial_pressure_bar: float = 1.0,
    symmetry_number: int | None = None,
    spin: float | None = None,
    energy_correction_ev: float = 0.0,
    geometry: str | None = None,
    vib_cache_root: str | None = None,
    relax: bool = True,
) -> Reactant:
    """Build a :class:`Reactant` from a SMILES string.

    Parameters
    ----------
    smiles : str
        SMILES representation of the molecule, e.g. ``"[C-]#[O+]"`` for CO.
    calculator : ASE calculator or None
        If provided, the geometry is refined with the selected optimizer and a
        single-point energy is stored on :attr:`Reactant.energy`.  Any
        ASE-compatible calculator works (EMT, XTB, MACE, …).  If
        ``None``, the MMFF94-pre-relaxed RDKit geometry is used as-is and
        :attr:`Reactant.energy` remains ``nan``.
    add_hydrogens : bool
        Add explicit hydrogens to the SMILES before embedding.  Default ``True``.
    fmax : float
        Force convergence threshold for ASE optimisation (eV/Å).  Default 0.05.
    steps : int
        Maximum ASE optimisation steps.  Default 500.
    spin : float or None
        Total spin S for ideal-gas entropy. An explicit S also seeds the
        molecule's initial magnetic moments with a total of 2S.
    energy_correction_ev : float
        Signed eV per molecule added to the isolated electronic energy after
        evaluation and before ideal-gas thermochemistry. The offset also
        applies in electronic-only runs and leaves forces unchanged.
    nl_mult : float
        Neighbour-list multiplier passed to :func:`~ogkmc.core.graph.build_graph`.
        Default ``NL_MULT_DEFAULT`` (currently 0.90).
    random_seed : int
        Seed used for RDKit conformer embedding.  Default
        :data:`~ogkmc.core.constants.RANDOM_SEED`.
    hull_tol : float
        Tolerance passed to :func:`find_anchor_atoms`.  Default 0.1 Å.
    exclude_hydrogen_anchors : bool
        Exclude H anchors when a non-H anchor is exposed. Default False.

    Returns
    -------
    Reactant
        Dataclass with all fields populated (``smiles``, ``atoms``, ``graph``,
        ``energy``, ``unique_nodes``, ``anchor_atoms``, ``anchor_orbit``).

    Raises
    ------
    ReactantGasUnstableError
        Gas-phase relaxation changed the requested bond connectivity. Network
        discovery excludes this species and templates requiring it.
    ReactantConnectivityError
        The final geometry's graph differs from the requested atom and bond
        inventory. Validation also runs when ASE relaxation is disabled or no
        calculator is supplied, before thermochemistry or site generation.

    Examples
    --------
    >>> from ogkmc.species.reactant import build_reactant
    >>> r = build_reactant("O")          # water, no calculator
    >>> r.atoms.get_chemical_formula()
    'H2O'
    >>> r.graph.number_of_nodes()
    3
    >>> all(d["type"] == "adsorbate" for _, d in r.graph.nodes(data=True))
    True
    >>> r.unique_nodes["H"]              # the two H atoms are equivalent
    [[1, 2]]
    """
    if isinstance(energy_correction_ev, bool) or not isinstance(energy_correction_ev, Real):
        raise ValueError("energy_correction_ev must be a finite number")
    energy_correction_ev = float(energy_correction_ev)
    if not np.isfinite(energy_correction_ev):
        raise ValueError("energy_correction_ev must be a finite number")

    # 1. SMILES → 3-D geometry
    atoms = _smiles_to_atoms(
        smiles,
        add_hydrogens=add_hydrogens,
        random_seed=random_seed,
    )
    if spin is not None:
        spin_value = float(spin)
        if spin_value < 0.0:
            raise ValueError("spin must be non-negative")
        # ASE magnetic moments are expressed in Bohr magnetons.  Seed the
        # configured total 2S moment evenly across the isolated molecule;
        # spin-aware calculators such as VASP then enable their polarized
        # calculation automatically.
        atoms.set_initial_magnetic_moments(
            np.full(len(atoms), 2.0 * spin_value / len(atoms), dtype=float)
        )

    # 2. Optional ASE relaxation + energy
    raw_energy = energy = float("nan")
    if calculator is not None:
        optimized_forces = None
        with acquire_calculator(calculator, purpose="gas-phase reactant relaxation") as calc:
            original_pbc = atoms.get_pbc().copy()
            if _requires_full_periodic_boundaries(calc):
                atoms.set_pbc(True)
            try:
                if relax:
                    _optimise(
                        atoms,
                        calc,
                        fmax=fmax,
                        steps=steps,
                        optimizer=optimizer,
                        optimizer_kwargs=optimizer_kwargs,
                    )
                atoms.calc = calc
                try:
                    if relax:
                        optimized_snapshot = copy_atoms_with_results(atoms)
                        if optimized_snapshot.calc is not None:
                            optimized_forces = optimized_snapshot.calc.results.get(
                                "forces"
                            )
                    raw_energy = float(atoms.get_potential_energy())
                except Exception as exc:
                    raise RuntimeError(
                        f"build_reactant({smiles!r}) could not evaluate its gas-phase energy"
                    ) from exc
            finally:
                atoms.calc = None
                atoms.set_pbc(original_pbc)
            if not np.isfinite(raw_energy):
                raise ValueError(
                    f"build_reactant({smiles!r}) returned non-finite gas energy {raw_energy!r}"
                )
        # Shift only the isolated reference. All downstream E and G lookups
        # consume this value, while the live calculator and forces stay intact.
        energy = raw_energy + energy_correction_ev
        if not np.isfinite(energy):
            raise ValueError(f"build_reactant({smiles!r}) has non-finite corrected gas energy")
        if relax or energy_correction_ev != 0.0:
            atoms = copy_atoms_with_results(
                atoms,
                energy=energy,
                forces=optimized_forces,
            )

    # 3. Tag every atom as adsorbate (molecules have no bulk interior and are
    #    not part of the surface — they will adsorb onto it).
    atoms.arrays["surface"] = np.full(len(atoms), 2, dtype=np.int8)

    # 4. Validate the actual produced graph before accepting a gas reference.
    graph = build_graph(atoms, nl_mult=nl_mult)
    _validate_reactant_graph(
        graph, smiles, add_hydrogens=add_hydrogens, nl_mult=nl_mult,
        relaxed=calculator is not None and relax,
    )

    reactant = Reactant(
        smiles=smiles,
        atoms=atoms,
        graph=graph,
        energy=energy,
        energy_correction_ev=energy_correction_ev,
        atom_inventory_smiles=canonical_atom_inventory_smiles(
            smiles, add_hydrogens=add_hydrogens,
        ),
    )

    # 5. Intramolecular orbits
    reactant.unique_nodes = find_unique_atoms(reactant)

    # 6. Convex-hull-exposed anchor atoms + orbit map
    reactant.anchor_atoms = find_anchor_atoms(
        reactant, hull_tol=hull_tol, exclude_hydrogen_anchors=exclude_hydrogen_anchors,
    )

    orbit_id_of: dict[int, int] = {}
    next_id = 0
    for _elem, orbits in reactant.unique_nodes.items():
        for orb in orbits:
            for atom in orb:
                orbit_id_of[atom] = next_id
            next_id += 1
    reactant.anchor_orbit = {a: orbit_id_of[a] for a in reactant.anchor_atoms}

    # 7. Optional gas-phase thermochemistry — IdealGasThermo via ASE Vibrations.
    reactant.partial_pressure_bar = float(partial_pressure_bar)
    if (
        free_energy_options is not None
        and getattr(free_energy_options, "enabled", False)
        and calculator is not None
        and free_energy_temperature_k is not None
        and not (isinstance(energy, float) and np.isnan(energy))
    ):
        from ogkmc.thermo.free_energy import compute_gas_thermo
        from pathlib import Path as _Path

        cache_dir = (
            str(_Path(vib_cache_root) / f"gas_{smiles_to_dirname(smiles)}")
            if vib_cache_root is not None else None
        )
        thermo = compute_gas_thermo(
            atoms,
            energy_ev       = float(energy),
            temperature_k   = float(free_energy_temperature_k),
            pressure_bar    = float(partial_pressure_bar),
            calculator      = calculator,
            options         = free_energy_options,
            symmetry_number = symmetry_number,
            spin            = spin,
            geometry        = geometry,
            cache_dir       = cache_dir,
        )
        reactant.g_correction   = float(thermo["g_corr_ev"])
        reactant.gibbs_energy   = float(thermo["g_total_ev"])
        reactant.zpe            = float(thermo["zpe_ev"])
        reactant.entropy        = float(thermo["entropy_ev_per_k"])
        reactant.frequencies_ev = list(thermo["frequencies_ev"])
        reactant.imaginary_ev   = list(thermo["imaginary_ev"])
        reactant.thermo_meta = {
            "geometry":               thermo.get("geometry"),
            "symmetry_number":        thermo.get("symmetry_number"),
            "symmetry_number_source": thermo.get("symmetry_number_source"),
            "point_group":            thermo.get("point_group"),
            "symmetry_tolerance":     thermo.get("symmetry_tolerance"),
            "spin":                   thermo.get("spin"),
            "temperature_k":          thermo.get("temperature_k"),
            "pressure_bar":           thermo.get("pressure_bar"),
        }

    if calculator is not None and energy_correction_ev != 0.0:
        # Keep the gas reference auditable in the run manifest even when
        # thermochemistry is disabled.
        reactant.thermo_meta.update(
            uncorrected_energy_ev=raw_energy,
            energy_correction_ev=energy_correction_ev,
            energy_ev=energy,
        )

    return reactant
