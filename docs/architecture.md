# Architecture and Scientific Workflow

## Pipeline

One configuration drives the full workflow:

```mermaid
flowchart TD
    A["Load and validate config"] --> B["Build calculator pool"]
    B --> C["Build or load configured catalyst"]
    C --> D["Tag surface atoms and build graph"]
    D --> E["Build gas reactants"]
    E --> F["Enumerate and prune adsorption sites"]
    F --> G["Enumerate diffusion and bond channels"]
    G --> H["Run graph KMC"]
    H --> I["Append events, trajectory, and checkpoints"]
    I --> J["Analyze products and mechanisms offline"]
    F -. "reuse/write" .-> K["ISAAC reaction database"]
    G -. "reuse/write" .-> K
```

`ogkmc/cli/pipeline.py` coordinates the workflow. The implementation is split
across `ogkmc/workflow`. First, `stages.py` prepares the calculator, structure,
graph, reactants, and adsorption sites. Next, `network.py` constructs the
optional diffusion and bond network, while `runtime.py` resolves the cache,
channel, restart, and output collaborators. Finally, `simulation.py` launches
KMC and finalizes the run. The complete sequence is:

1. Build an ASE-compatible calculator or calculator pool.
2. Construct and relax a periodic surface or nanoparticle, or load a selected
   frame from any ASE-readable catalyst file without rebuilding or relaxing
   it. The supplied production examples use built platinum structures.
3. Classify surface atoms and build the atom-connectivity graph.
4. Build gas-phase reactants from SMILES. With `relax_in_gas: false`, OGKMC
   skips geometry relaxation but still requires a finite single-point energy.
   The final molecular graph must match the requested atom and bond inventory.
5. Enumerate adsorption placements and optionally prune unstable classes.
6. Derive `A + B <=> C` bond-changing channels and materialize their fragment
   and product adsorption placements, then enumerate diffusion for all species.
7. Run rejection-free BKL/Gillespie KMC with local rate-index updates and
   on-the-fly network expansion.
8. Persist cumulative outputs and, separately, post-process the event log.

The internal KMC boundary accepts one `KMCRunRequest` and returns one
`KMCRunResult`. Configured workflows construct the typed `KMCSession` directly.
The public `ogkmc.kmc.engine.run_kmc_steps` signature remains as a
compatibility adapter. Separate KMC modules handle session initialization,
local recomputation, dynamic network expansion, outputs, checkpoints, and the
canonical RNG restart state. Each result also carries run-scoped counters,
gauges, and accumulated wall-clock timings.

For configured runs, the YAML or TOML `kmc.n_steps` is the final step target.
The workflow subtracts the checkpoint step before starting the KMC session.
The standalone Python `run_kmc_steps` function and typed `KMCSettings` accept
the number of events to execute in one call. Configured runs at or beyond
the target skip the calculator and KMC session while reconciling outputs.

The KMC system retains iterable reactant inputs, including generators, before
reading their electronic energies, free energies, partial pressures, or
checkpoint data. For a Python dictionary input, checkpoints preserve the
SMILES-to-energy mapping, including species with identical energies. The
graph registry stores the gas data for additional species activated during
network expansion.

The KMC clock carries the rounding error from each addition into subsequent
steps. Consecutive absolute timestamps can still coincide when a waiting
time is smaller than the spacing between representable times. Use the event
log's `tau_s` for individual waits. Results and checkpoints include
`time_residual_s`. Configured runs restore it automatically. When resuming
with `run_kmc_steps`, pass `initial_time_s=state.time_s` and
`initial_time_residual_s=state.time_residual_s`. Older checkpoints start
with a zero residual.

When diffusion is enabled, both feed species and generated surface products
receive a diffusion search. Runtime expansion performs this search even when
a product yields no new bond templates, all proposed templates are filtered
out, or its bond network was already expanded. A completed search with no
legal hops is remembered. Newly discovered hops are evaluated and inserted
into the KMC rate index. Setting `diffusion.enabled: false` disables these
searches.

Before accepting a gas reference, `build_reactant` compares the graph built
from its final coordinates with the bonds specified by the input SMILES,
using the same hydrogen policy and atom ordering as molecular construction.
Missing or additional bonds, changed atom counts, elements, or isotope masses
raise `ReactantConnectivityError` before thermochemistry or adsorption-site
generation. This validation also applies to RDKit-generated structures when
ASE relaxation is disabled or no calculator is supplied. The exception is a
runtime geometry failure, so dynamic expansion retries and reports exhaustion
without permanently classifying a valid molecular definition as invalid.

The comparison uses the configured neighbor-list cutoff and the graph's
undirected adjacency. It does not infer bond orders or stereochemistry from
coordinates. Force convergence alone does not satisfy this connectivity check.

## Graph state

The live NetworkX graph contains the catalyst atoms, materialized adsorbate
atoms, and site bookkeeping. Each concrete adsorbate placement stores its own
occupancy. After each event, reverse indexes identify the adsorption, diffusion,
and bond-reaction members that need new rates. Electronic and free-energy
runs use the same lookup rules.

With lateral interactions disabled, only members that use a changed binding
clique need an update. The first successful classification of each member
is reused for the rest of that KMC run. Blocking, direction, gas pressure,
and rate eligibility are still evaluated when the member is refreshed.
Rate caches use the exact numerical inputs, including the transmission
coefficient. Execution checks all destination cliques before changing
occupancy. A product can reuse a clique vacated by its own reaction.
With interactions enabled, the lookup includes the configured surface shells.
Even at zero shells, distinct cliques can share a surface atom and influence
each other's environment.

Each adsorption, diffusion, and bond site has a persisted `site_id`, and
`(site_id, member_index)` identifies one concrete member. These stable in-run
handles survive checkpoint copying and allow dynamic discovery to recognize a
reconstructed site without using a Python object address. When the network
expands, OGKMC appends only new leaves to the reaction-rate index. Before the
next draw it rechecks active diffusion and bond classes with saved intermediate
geometries against the updated network. Each saved NEB refinement identifies
the member that supplied its coordinates, even when a different member now
uses the shared rate. For older records OGKMC can recover that placement
from the original endpoints. If a later split keeps one end of a shortened
band, the recheck follows its saved history back to the split that first
found that minimum. If newly registered steps explain a direct event,
all members of that direct class lose their rates. This check
uses stored structures and requires no new barrier search. The segment tree
expands only when it runs out of capacity.

Resuming restores the placement and reaction lists stored in the checkpoint.
Start a fresh run in a separate output directory to regenerate those lists
after a change to site enumeration or pruning. A restart keeps the previous
placement multiplicities and the existing event order.

New checkpoints store `reaction_site_order` as a sequence of stable site IDs.
With member order fixed within each site, this restores the same cumulative
rate intervals after expansions that interleave different reaction channels.
The configured workflow restores the order automatically. Standalone Python
callers can pass `initial_reaction_site_order=state.reaction_site_order` to
`run_kmc_steps`. Older snapshots use channel order because they lack this
information.

The rate index batches the changed leaves into one segment-tree update.
For each affected diffusion or bond site, it checks each active transition
class once during installation. If a class becomes inadmissible, the same
batch removes all its active members, including those outside the local
neighborhood.

Site membership becomes immutable when a site enters the reaction index. A new
network discovery therefore adds a complete site instead of appending members
to an indexed site. Common graph metadata is accessed through
`ogkmc/core/graph_state.py`, while the underlying NetworkX dictionaries remain
inspectable for notebooks and checkpoint compatibility. Site-model cache
attributes are declared for static checking and materialized only when needed.
Keeping them out of dataclass serialization preserves older checkpoints and the
established `asdict` and equality behavior.

Run-local identifiers such as `site_id`, graph node ids, adsorption
`iso_class`, and `lateral_class` are stable across restart and reconstruction
within one simulation, but are not portable scientific identifiers across
independently enumerated structures. Portable database matching therefore uses
labelled chemical topology and geometry rather than those counters.

Real atom nodes retain a copy of their per-atom ASE input arrays, including
initial magnetic moments, initial charges, isotope masses, tags, and custom
arrays. Calculation builders and trajectory snapshots restore those arrays in
their exact atom order. Explicit isotope labels in SMILES, such as `[2H][2H]`,
set the corresponding isotope masses; atoms without isotope labels retain
ASE's elemental masses. Molecular and site symmetry, lateral classes, and
portable reaction graphs distinguish these inputs. Bond-path atom matching
also preserves isotope masses across endpoints. Old graphs that already lost
this information need rebuilding from the original inputs.

Adsorption enumeration reduces anchor subsets only when one molecular graph
automorphism maps the entire selected subset onto another. Individual atom
orbits serve as a preliminary grouping. For example, benzene's adjacent, meta,
and opposite carbon pairs remain separate even though every carbon belongs to
the same individual orbit. Retained placements still undergo the usual geometry
and potential-based stability checks.

Process graphs retain the actual intramolecular bonds from the live graph.
The `siblings` attribute identifies all atoms in one placement; it does not
declare bonds. Bond endpoint pruning likewise retains the original atom indices
when checking surface attachments, including atoms with no surface bond.

## Reaction channels

### Adsorption and desorption

Adsorption and desorption share one lateral class. A gas reactant occupies or
vacates a concrete surface placement. Adsorption propensities are multiplied
by the configured partial pressure in bar.
With `adsorption.allow_shared_anchor_cliques`, one pair of directly bonded
anchor atoms in the same molecule may bind to one surface clique. Both atom
nodes and their substrate contacts remain in the graph. The placement is
counted once in occupancy and in the reverse index for that clique.
Lateral graph matching labels the reacting molecule separately from occupied
neighbors, so removing different molecules cannot reuse one removal energy.

### Diffusion

Diffusion connects two placements of the same species. OGKMC relaxes and
checks each endpoint in its original atom order. It then ranks molecular
graph isomorphisms by the RMS displacement of the migrating atoms in the
surface frame. The comparison unwraps bonded atoms and chooses one periodic
translation for the molecule. Atom labels, symmetry orbits and bond
connectivity constrain the allowed mappings. The slab and spectators keep
their indices. Image count and interpolation use the shortest mapping.
A transferred bare band must agree with that atom correspondence.

The default anchored solver checks for valleys after initial relaxation
and around the climbing handoff. It selects the nearest relaxed minima
around the highest interior image and continues only within that interval.
This can repeat when a new minimum appears. The same rule applies to bond
changes.

If the climbing image stretches the band, the solver can insert a midpoint
in each oversized interval once per segment. The initial search, any retry
and the FIRE continuation share that allowance. The solver keeps the endpoints
fixed, repeats ordinary relaxation and checks the climbing handoff again.
The gap limit stays in force. An `excessive_gap` error identifies the interval
and displacement at the rejected step. The saved band may instead show an
earlier step with lower residual forces.

At each split the channel classifier checks the registered placements and
component events. It treats identical poses related by atom relabeling as
one possible intermediate. A diffusion path needs both hops through the
same registered member. A bond path needs an alternative bond reaction
and the diffusion steps connecting its changed endpoint to the original
placement. Each replacement step must be independent of the direct
reaction class because its members can share the rate being suppressed.
Distinct matching poses remain ambiguous. If a diffusion mapping yields a
registered intermediate, OGKMC tries the remaining mappings in order until
one gives a direct hop or all split. A numerical failure does not prove a
split. Before suppressing the shared rate, OGKMC follows known component
dependencies by diffusion site and lateral class. A circular or failed
replacement leaves the event pending and outside the rate table. Its
candidate replacements can be checked again without repeating the bands.
Older single-mapping suppressions with saved endpoints are reconsidered
when a symmetric molecule next needs that rate.

When the network has no proven replacement, a converged
segment on the classified pair supplies the transition energy. The rate
calculation keeps the original
endpoints. Both directions use one effective transition-state level with the
rate floor. A bare call without the classifier withholds a shortened path.
Lateral graph matching preserves the ordered A/B endpoint roles of cached
energies. Each matched member still supports both firing directions.

For a lateral environment containing neighboring adsorbates, the reaction
evaluator first obtains an optimized band for the corresponding no-neighbor
class. It calculates that bare class on demand when necessary. Next, it projects
the bare-band curvature onto the lateral endpoints and performs the full NEB
optimization. If the bare calculation fails or the projection is incompatible,
the channel uses its configured interpolation.

### Bond changes

Bond templates represent reversible `A + B <=> C` chemistry. OGKMC can build
unlisted leaf species implied by the templates at zero gas pressure and can
expand the network when a new surface species first appears. Calculator-based
stability pruning runs before the one-representative-per-adsorption-triple
prune, so a geometrically compact but unstable member cannot displace a stable
candidate prematurely.

Each feed reactant records the atom inventory selected by its
`add_hydrogens` setting separately from its SMILES label. Initial template
generation and later network expansion use that inventory for both coupling
and dissociation. For example, `C=O` with implicit hydrogens added represents
CH₂O, so coupling it with H retains all three product hydrogens. Feed labels
and their pressure settings remain associated with the original species.

Coupling assigns the connecting bond order before registering the product.
Attachment markers retain the order of the broken bond; bare radical pairs
use the smaller radical count, capped at a triple bond. Thus `[O] + [O]`
reforms `O=O`, and `[N] + [N]` reforms `N#N`, allowing the coupling and
dissociation templates to share the same reversible channel. A radical
adding to a saturated atom still forms a single bond and reduces existing
multiple bonds if needed, as in `H + O2 -> HO2`. Geometry relaxation does not
rewrite the product SMILES. Previously saved species and templates retain
their identities; rebuild the network from the inputs to remove erroneous
products generated by older versions.

All molecular entry points share one parser. It preserves indexed atom order,
isotopes, stereochemistry, and explicit H atoms. Atom-map numbers are removed
from chemical identity. Species must be single connected molecules; dummy
attachment atoms are accepted only by fragment helpers. SMILES names and CXSMILES
extensions are rejected instead of being silently ignored. Labels preserve
implicit-H notation, while stored atom inventories contain exactly the atoms
chosen by `add_hydrogens`, with unused implicit valence represented as radicals.
Configuration validation detects duplicate labels and duplicate atom inventories.

`[C-]#[O+]` is an explicit compatibility alias for the bond model's `[C]=O`,
including isotopic variants. Canonicalization otherwise preserves formal charge
and radical state: it does not equate arbitrary resonance structures, tautomers,
or electronic states. The charge-free bond enumerator rejects other formally
charged inputs before attempting chemistry. Reactant-object coupling reads the
stored chemical inventory, retaining multiple bonds that coordinates alone
cannot supply. ASE Atoms inputs still infer single bonds from connectivity;
charged Atoms are rejected on that path.

Generated products reuse registered feed labels through their complete atom
inventory, retaining the feed's pressure. Checkpoint species deduplication uses
that inventory too. Cache keys carry a SMILES identity version, and portable
scientific fingerprints use the normalized labels and an updated schema, so
old calculations with the earlier identity semantics cannot silently match.

Species directories include a readable prefix and a digest of the complete
label. This prevents slash/backslash stereochemistry, letter case, or long
labels from colliding in reaction documents and vibration-cache directories.
Append-mode output retains legacy paths by reading identity from their metadata;
this does not migrate an old chemical network into the new identity policy.

A bond NEB must retain the original A+B and C endpoints to assign their
direct rate. The optional complete-connection workflow can instead search
additional intervals to classify a path involving intermediate minima.

## Lateral interaction range

Electronic and free-energy calculations use an intentional finite-range approximation for
lateral interactions. `constants.lateral_shells` sets the number of
surface-graph hops used to select surrounding occupied molecules. Molecules
outside that neighborhood are omitted from the calculation, truncating their
longer-range interactions with the reacting molecule and the retained
environment. This approximation limits calculation cost and the number of
distinct lateral environments.

Once the shell selects a neighboring molecule, classification includes all of
its atoms, molecular bonds, and surface attachments, including attachments
outside the shell. This keeps cached energies specific to the complete
molecules used in the calculation. Extra attachment nodes do not select
additional neighboring molecules.

The truncation can introduce small errors in reaction energies and small
nonzero sums of energy changes around closed reaction cycles. Adsorption and
desorption select neighbors around one placement, while diffusion selects
neighbors around both endpoints. A surrounding molecule can therefore lie
outside one channel's neighborhood but inside another's, giving slightly
different energies for the same intended surface state. This is an intentional
limitation of the local interaction range.

### CO/Cu(111) example

An electronic-energy calculation with UMA `uma-s-1p2` (`oc20`) used a four-layer,
4×4 Cu(111) slab (64 Cu atoms, lattice constant 3.615 Å), three surrounding CO
molecules, and one additional CO adsorbing at atop site A, moving to adjacent
atop site B, then desorbing. The bottom two Cu layers were fixed; the remaining
atoms were relaxed to forces below 0.005 eV/Å, with all CO retaining their atop
coordination. One surrounding CO was two graph hops from A but one from B.

| Lateral range | Adsorption energy at A (eV) | Energy sum for adsorption A → diffusion A–B → desorption B (meV) |
| --- | ---: | ---: |
| One hop | −0.362268 | −6.932 |
| Two hops / all surrounding CO | −0.343179 | 0 |

The one-hop adsorption energy differed from the all-neighbor result by
19.1 meV. Holding coordinates fixed also gave a cycle residual of −4.11 meV,
showing the contribution from neighbor selection independently of relaxation.
These are small errors for this example, rather than universal error bounds.

Increasing `constants.lateral_shells` extends the interaction range and can
resolve the truncation error. In this 4×4 cell, two hops include every occupied
molecule, so all channels use the same environment and the cycle closes.
For other cells and coverages, increase the hop count until the relevant
energies converge; two hops are not a universal cutoff. See the
[range configuration](configuration.md#lateral-interaction-range).

## Rates and free energy

Rates use an Eyring prefactor:

```text
k = transmission_coefficient * (k_B T / h) * exp(-barrier / (k_B T))
```

Temperature must be finite and positive; the transmission coefficient must be
finite and non-negative. Nonfinite endpoint energies, free energies, barriers,
or rates are errors and are never admitted into KMC.

When `free_energy.enabled` is true:

- gas species use ideal-gas thermochemistry,
- surface endpoints and transition states use a coupled Hessian over the
  adsorbate atoms included in the calculation; catalyst atoms are not displaced,
- adsorption empty endpoints retain the harmonic correction of surviving
  adsorbates, and gas-product bond endpoints add that remaining-surface
  correction to the gas molecule's ideal-gas correction,
- with `kmc.lateral_interactions: true`, calculation structures, lateral class
  identities, and vibrations include the reacting adsorbate plus complete
  neighboring molecules selected within `constants.lateral_shells`; each event
  refreshes rates that depend on the changed local environment,
- with `kmc.lateral_interactions: false`, surrounding adsorbates are omitted
  from structures, vibrations, and lateral classification; free energies remain
  enabled for the reacting species and rate refresh follows local occupancy,
- thermochemistry records the spectra and omits imaginary modes from the
  default free-energy corrections,
- diffusion and bond endpoints and transition states use their populated free
  energies when available,
- vibration caches are separated by species, reaction class, iso-class, and
  lateral class, then content-addressed by geometry, displacement settings, and
  calculator identity,
- independent finite-difference displacements and whole NEB calculations share
  the configured calculator pool without sharing live calculator objects; each
  NEB holds one calculator for its complete lifecycle,
- broad initialization sweeps parallelize independent sites, while isolated
  transition-state work evaluates one band per calculator and thermochemistry
  may parallelize independent displacements; the two levels are never nested.

When free-energy fields are absent, the corresponding channel uses electronic
energies. See [Configuration](configuration.md#free_energy) for the controls.

## Failure behavior

Scientific and persistence failures are explicit:

- failed gas, structure, or endpoint stability invalidates only the affected
  reaction class when that invalidity is an expected chemical result; numerical
  NEB non-convergence preserves the band, omits that candidate from the current
  rate-index sweep, and leaves it undecided for a later retry without stopping
  other valid KMC events,
- on-the-fly species/site/network expansion retries transient runtime failures
  three times, records each stage under the checkpointed
  `bond_registry.expansion_failures` diagnostics, and raises after exhaustion;
  only invalid molecular definitions are permanently excluded,
- unexpected calculator and thermochemistry exceptions propagate,
- calculator failures during adsorption or bond endpoint pruning propagate
  to the expansion retry mechanism instead of permanently discarding sites;
  adsorption failure geometries are still saved before the error is raised,
- requested event, trajectory, summary, and checkpoint writes must succeed,
- JSON output rejects nonfinite numeric values,
- an inconsistent event history is rejected by strict offline analysis,
- checkpoint resume rejects scientific-configuration drift and reconciles the
  event log to the checkpoint's committed count and byte offset before any
  summary is reconstructed,
- reaction folders carry an immutable discovery step, and resume moves
  post-checkpoint discoveries outside the authoritative hierarchy,
- trajectory resume validates a strictly increasing committed `kmc_step`
  prefix and atomically removes frames beyond the checkpoint step before
  append.

File-backed catalysts are parsed during read-only preflight before calculator
probing. Their resolved source path, selected frame, optional explicit format,
and frozen-atom selection are retained with the resolved configuration and
catalyst provenance, so an input-selection mistake is visible before expensive
chemistry begins. A calculator serialized with the selected frame is detached
in favor of the configured calculator. Cell and periodic-boundary metadata are
therefore input responsibilities and must be suitable for surface
classification.

Together, these rules prevent a run from silently continuing with `NaN`
energetics, incomplete provenance, or a checkpoint that was never written.
