# Reactants-only hydrogen oxidation on Pd(111)

This example uses the [stock Pd(111) feed](../h2_oxidation_pd111_uma.yaml)
and the [default anchored solver](../pd111_ooh_neb/DOWNHILL.md).
A 5 × 5 four-layer slab has 100 Pd atoms. The bottom two layers are fixed.
The only reservoirs are H₂ and O₂, each at 1 bar at 300 K. The run uses
UMA-s-1p2, OC20, electronic energies, seed 69 and
a limit of ten million events. Nothing in the offline barrier study is
read by the run.

This first pass sets `kmc.lateral_interactions: false` for the generated
run. It uses bare reaction environments while retaining occupancy constraints.
The stock Pd(111) UMA example also disables lateral interactions. The package default still enables them.

The generator records `constants.adsorbate_bond_tolerance` explicitly.
Its default of 1.6 Å broadens the initial search for pairs of adsorption
sites. The new value applies to feed molecules and to species generated
during KMC. It leaves the relaxed contact cutoff and force tests unchanged.
Set it to 0.4 Å explicitly to reproduce the narrower initial search.

## Run

Run these commands from the repository root with OGKMC, ASE, RDKit,
pymatgen, WulffPack, FAIR-Chem, PyTorch and the UMA weights available.
Choose a fresh directory. Omit `--cpu` to use the original four CUDA devices.

### Default highest-segment run

For a fresh four-GPU campaign run the stock input directly from the project root.

```sh
python -m ogkmc validate-config example/h2_oxidation_pd111_uma.yaml
python -m ogkmc run example/h2_oxidation_pd111_uma.yaml
```

Both channels refine only the segment around the highest interior image.
Use a fresh output directory when switching solvers.

### Debugging complete connections

For a short reactants-only run with the [two-way connection workflow](../pd111_ooh_neb/CONNECTIONS.md),
pass `--connect` and select the event count. This example checkpoints after every event.

```sh
export PYTHONPATH=.
run=runs/pd111_connections
python example/pd111_feed/prepare.py "$run" --cpu --connect --steps 3
python -u example/pd111_feed/observe.py "$run/anchored.yaml" --parallel-screen > "$run/anchored.log" 2>&1
python example/pd111_feed/follow.py "$run/anchored.yaml"
```

Both bond and diffusion channels receive `neb_optimizer_kwargs: {workflow: connect}`.
They pass the reacting atom indices and contact cutoff to the same solver.
Only the diffusion channel probes a nominal site for downhill relaxation.
For direct rates the original endpoints must be retained, both physical
releases must recover the intended geometry and contacts, and the existing
channel topology and energy checks must still pass. These checks may reject a
converged band. They can be sensitive to a contact close to a cutoff.

Extra negative curvature alone never rejects a peak in this workflow.
The solver can test for a distinct minimum transverse to the band.
When the test finds no resolved descent to another minimum,
`continue_release` in the trace records that the original peak still
goes through the ordinary two-sided release checks. Count optimized
segments, complete endpoint connections and accepted KMC rates separately.

For example, the feed reaction H₂(g) + 2* ⇌ 2H* is stored in the
coupling direction. The two adsorbed H atoms approach each other to form
an intact molecule. The geometric shortcut for selecting the optimizer
requires one distance below 1.15 times the sum of covalent radii and the
other above 1.45 times that sum. An H–H distance of 0.75 Å exceeds the
short cutoff of 0.713 Å. When the shortcut misses, the solver checks
whether the KMC contact lists differ by exactly one bond *within* the
reacting atoms. A `graph_bond` record identifies this fallback. It enables
damping of stiff stretches and local refinement of the highest band image
using the force response of up to six reacting atoms.
The calculator still evaluates the actual geometries and the original
force thresholds apply. Diffusion does not use this fallback.

When the final endpoint is a relaxed gas precursor, a force-converged
release can continue into vacuum. See the [gas endpoint checks](../../docs/configuration.md#gas-precursor-release-checks)
for when `gas_release` counts as returning to the molecular side.

Each search has a directory under `anchored_structures/connection_*`. Match
its name to the `band` field in the request trace. Inspect `trace.jsonl`,
`endpoints.extxyz`, the release trajectories and `result.json`.
`verified_pair_*` files preserve individual bands as they converge. The
`link_*` files give their final order. Any `gap_*` needs investigation.
A completed chain goes through the existing registered-intermediate
classifier. No chain, downhill relaxation or unresolved search can assign
a direct rate to the parent. Each local event still needs its own registered
channel. The observer's link count reports solver checks. Consult
`reaction.json` for the channel verdict and `events.jsonl` for executed steps.

### Observing the default workflow on CPU

```sh
export PYTHONPATH=.
run=runs/pd111_anchored
python example/pd111_feed/prepare.py "$run" --cpu
python -u example/pd111_feed/observe.py "$run/anchored.yaml" --parallel-screen > "$run/anchored.log" 2>&1
```

The CPU copy keeps four calculator instances. The example observer sets
four PyTorch threads per process unless `OGKMC_TORCH_THREADS` is set.
The optional `--parallel-screen` flag uses available calculator copies
for independent initial site and pair relaxations. The graph is updated
in candidate order. The flag stops applying when KMC starts.
The observer wraps the CLI and records completed model evaluations, their
durations and non-Pd coordinates. It saves the slab, both feeds and the
initial and completed NEB bands under `anchored_structures/`. Raw force
maxima in the request trace include fixed atoms. Use the projected
forces and convergence decisions in the stage or band logs.

To use ordinary CLI output without the observer, run
`ogkmc run "$run/anchored.yaml"` on a fresh configuration instead.
For long runs plan adequate disk space for checkpoints and trajectories.
A manifest in preparation does not guarantee a resumable checkpoint.

## Follow the simulation

After the manifest exists, run in a second terminal from the same directory.

```sh
export PYTHONPATH=.
run=runs/pd111_anchored
python example/pd111_feed/follow.py "$run/anchored.yaml" --interval 15
```

Omit the interval for a single snapshot. The monitor reads complete event
and request rows. It writes `anchored.status.json` beside the configuration.
It records surface bond products, direct gas products and desorption
separately. A diffusion hop, proposed structure or unexecuted barrier does
not count as formation. Feed desorption is excluded. For final strict
product counts and causal pathways use `ogkmc analyze "$run/anchored"`
after the simulation has stopped. The live counts cover flushed events and
can lead or lag a durable checkpoint.

To extract the diatomic adsorption screen, run

```sh
python example/pd111_feed/screen.py "$run/anchored.yaml"
```

The CSV links the original site index to the first and last calls,
model time, relaxed energy, force on free atoms, and measured molecular
geometry. Energies relative to the clean slab and isolated molecule are
reported in eV. The EXTXYZ contains just the two adsorbate coordinates per
trial, in the slab frame. Full rejected structures and their connectivity
changes are in `anchored/diagnostics/invalid_adsorption/`. Calls can
interleave. Use the one-based `screen` trial ID in the request trace
to identify calls for each CSV row. The extractor checks the final energy
against each logged decision. For older serial traces it infers boundaries
from changes of species or displacements over 0.25 Å.

## How the default anchored solver is used

Both diffusion and bond channels use the same settings. The initial image
count follows the maximum atomic displacement with 0.575 Å target spacing,
3 to 40 interior images, IDPP and spring constant 3.0 eV/Å². The preset
starts ordinary NEB and checks the relaxed profile at the first scheduled
check or climbing handoff. It requires the same highest image in two
consecutive checks at or below 0.50 eV/Å before climbing. It requires 0.05 eV/Å on
both the final NEB residual and the climbing atom forces. Fast attempts
use up to 45 steps per stage. After those retries a stalled or unfinished
band gets a check for missed minima and can continue with FIRE for up to
955 more steps per stage at the reference settings. After 100 steps
without a lower maximum residual the continuation stops and reports a
numerical stall. Force, spacing and midpoint checks still apply.
The channel settings
`bond.neb_max_steps` and `diffusion.max_steps` also control the endpoint
relaxations, including the adsorbed gas precursor. Keep the reference
1,000-step budgets there. After relaxing a gas precursor with its
environment fixed, the anchored workflow checks the forces with the
band constraints restored. If needed it relaxes the mobile atoms together
and checks that the molecule remains intact and near the surface.
The two separate adsorbates in an A + B seed can briefly overlap the
neighbor cutoff. Their relaxed state must have no A–B bonds and must
preserve the internal, surface and spectator contacts.
The product seed uses the slab relaxed with A + B. If it loses only
extra metal contacts during relaxation, the resulting product coordination
must agree with the original slab and retain all intended site contacts.
Retries and separate downhill checks cost
additional evaluations. Valleys are checked every five steps and at stage
boundaries, with a prominence of 0.025 eV. The method also checks the
midpoint mesh and independently rechecks changed brackets.

For offline diagnosis, use the last complete band and its spring vector
from the same trace. Set `start_climbing` to the saved stage and pass
`resume_after_limit=True` to `run_anchored_neb` with a positive
`BandSettings.continuation_steps` value. This re-evaluates every image,
skips the exhausted fast attempts on this band, and retains the usual
checks on new segments. Compare both terminal structures with the initial
path before interpreting any barrier. A saved leaf can already be local.

With a continuation allowance, the efficient solver probes the endpoints
before extending a stalled climb and before accepting a fast direct path.
The probe costs up to six force evaluations per endpoint for positive
curvature. A negative response triggers a displacement test. Only a
monotone relaxation that settles in a distinctly lower, displaced basin
produces `endpoint_escape`. The trace carries `endpoint_probe` and
`escaped` fields. The observer writes the replacement candidate with
the `_escape_minimum_` suffix. No KMC site is rewritten. The check
is local and can miss motion outside the tested coordinates.

For a direct candidate rescued by FIRE, the solver also releases two
copies of the converged peak in opposite directions along the tangent.
They must recover the original pair within 0.25 Å at 0.01 eV/Å for
this example. An early downhill mismatch can veto the rate. These
independent relaxations cost additional model calls only on the rescue
route. The peak and full band still use 0.05 eV/Å.

For a new run, set `optimization.neb_optimizer_kwargs` to
`{band_optimizer: anderson, downhill_optimizer: spectral}` to test the
adaptive release. The default uses FIRE for that check. Both choices
keep the initial endpoint screen and the independent flanks.
To compare band optimizers on a single pair before doing KMC, see the
[offline grid](../pd111_ooh_neb/README.md#comparing-band-optimizers-and-image-counts).
Three interior images give a useful starting mesh. Keep the spacing
guard and midpoint test for longer paths.

If an exploratory split is contradicted by both settled flanks, one
retry can restore the exact original pair. Look for `retry_original`
in the trace. The solver re-spaces the stretched side while retaining
the summit and checks the new band and both downhill directions. A
failed release keeps the rate out of KMC. For offline recovery of a
different local pair from its trajectory, see
[`seed_neb_from_descent`](../../docs/configuration.md).

Only the bracket around the highest image is refined. If the final
downhill check changes an anchor, the solver keeps the seed image
that relaxed to that anchor, unless they coincide. It drops images
outside the bracket and slices the spring vector to match. The updated
segment must pass the force, mesh and downhill checks again. A registered
composite event is suppressed by the existing classifier. An unclassified
shortened segment is withheld from the parent rate calculation even when
the local peak converges. Reaching the force threshold alone does not
establish a chemical channel. Check the topology and rate diagnostics,
especially if a feed has no surviving dissociation route.

## Independent reachability control

```sh
python example/pd111_feed/inventory.py "$run/anchored.yaml" "$run/graph_control" --gas
```

This optional control conserves the explicit atoms in one molecule of each
feed. It enumerates connected molecular graphs and records shortest paths.
The gas option relaxes each new species in isolation. The control is
separate from the simulation. Graph reachability and isolated gas minima
cannot establish surface production, rates or selectivity.

## Audit a contact change

The following two controls read the feed screen and write new files beside
its configuration. Run them after the screen finishes. Neither supplies
initial states or reactions to KMC.

```sh
python example/pd111_feed/contacts.py "$run/anchored.yaml"
python example/pd111_feed/recheck.py "$run/anchored.yaml"
```

The first command compares intact, rejected O₂ geometries to all raw
placements at each search tolerance. It requires the same surface atom
indices, allowing exchange of the two O atoms. A match is an enumeration
result. The second command projects each eligible pose back onto a clean
copy of the same slab, reoptimizes it with the original model and compares
the contacts. These separate controls distinguish omission from the
original search, reproducibility of a relaxed contact pattern, and
acceptance under the intended site in an independent run.
