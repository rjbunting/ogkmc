# Configuration Reference

OGKMC reads YAML (`.yaml` or `.yml`) and TOML (`.toml`) configuration files.
Every file begins with the top-level `schema_version`, which is currently
`"1"`. The loader rejects unknown keys, coercible string booleans, nonfinite
values, invalid enums, and out-of-range values.

The adsorption controls now live in one top-level `adsorption` section.
Configs using the former `adsorbate_sites` section must rename it and replace
`fmax`/`max_steps` with `prune_fmax`/`prune_max_steps`. The former
`kmc.fmax`/`kmc.max_steps` controls are now
`adsorption.endpoint_fmax`/`adsorption.endpoint_max_steps`. These retired keys
are rejected rather than silently ignored.

Always validate before launching an expensive run:

```bash
ogkmc validate-config CONFIG.yaml
ogkmc preflight CONFIG.yaml
```

First, `validate-config` rejects empty feeds, invalid or duplicate canonical
SMILES, unsupported bond types, non-mapping calculator arguments, ambiguous
`import_path`/`factory` declarations, inconsistent calculator
copies/workers/devices, and unsafe or overlapping managed output names. Next,
`preflight` checks output collisions and active locks, checkpoint compatibility,
file-backed catalyst readability, calculator imports, and the effective
worker/device assignment. It does not write configured outputs. Add
`--check-calculator` to construct the calculator in a temporary directory and
require finite probe energy and forces.

Start with [`example/all_options.yaml`](../example/all_options.yaml) when you
need a complete input. It is valid as written, documents every public option,
and includes competing structure and calculator modes as commented
alternatives. Then use the palladium examples in [`example/`](../example/) as
production-style starting points. Some internal dataclasses retain generic
legacy defaults, so a production configuration should set its catalyst,
calculator, thermochemistry, and convergence settings explicitly.

## `output`

| Key | Default | Meaning |
| --- | --- | --- |
| `dir` | `ogkmc_run` | Run directory. |
| `reactions_filename` | `events.jsonl` | Append-only event log name. |
| `summary_filename` | `summary.json` | Cumulative summary name. |
| `run_manifest_filename` | `run_manifest.json` | Reproducibility manifest name. |
| `trajectory_filename` | `kmc.extxyz` | Extended-XYZ trajectory name. |
| `trajectory_dump_every` | `10` | Write every Nth KMC step; `0` disables it. |
| `calculation_cache_enabled` | `true` | Enable the ISAAC reaction database. |
| `calculation_cache_lookup_enabled` | `false` | Reuse matching database records when `true`; the default write-only mode only generates database records. |
| `calculation_cache_dir` | `calculation_cache` | Database directory below `output.dir`. |
| `isaac_export_enabled` | `false` | Write a portable ISAAC record-array export at finalization. |
| `isaac_export_filename` | `isaac_records.json` | Export name used when `isaac_export_enabled` is true. |
| `log_level` | `INFO` | `CRITICAL`, `ERROR`, `WARNING`, `INFO`, or `DEBUG`. INFO prints stage and periodic KMC progress; DEBUG also enables detailed site/network diagnostics. |

## `constants`

This section contains scientific and algorithmic values shared by several
stages. OGKMC first resolves these values and then records them in the run
manifest. Controls used by only one channel, such as NEB image counts and force
thresholds, remain in that channel's section.

| Key | Default | Meaning |
| --- | --- | --- |
| `neighbor_list_multiplier` | `0.90` | Multiplier for ordinary ASE natural-cutoff bonds: $d_{ij} \le f(r_i+r_j)$. |
| `co_bond_factor` | `0.90` | Covalent-radius factor for simultaneous surface bonding to one adsorbate anchor: $d_{ij} \le f(2r_\mathrm{ads}+r_i+r_j)$. |
| `anchor_bond_factor` | `0.85` | Target anchor-bond factor: $d_\mathrm{ideal}=f(r_\mathrm{ads}+r_i)$. |
| `anchor_repulsion_weight` | `0.20` | Weight of the non-bonded $1/r^2$ term used while positioning anchors; zero disables it. |
| `site_repulsion_cutoff` | `10.0` Å | Radius around the clique centroid included in the repulsion sum; `null` includes all surface atoms. |
| `adsorbate_contact_factor` | `1.05` | Minimum rigid-body steric-contact factor: $R_\mathrm{min}=f(r_\mathrm{ads}+r_\mathrm{surface})$. |
| `adsorbate_standoff_factor` | `0.90` | Rigid-body restraint target height above the surface-clique centroid, in summed-covalent-radius units. Replaces the optimized anchor target; it is not an additional lift. Set `0.0` to use the optimized anchor target directly. |
| `adsorbate_rotational_restarts` | `6` | Rigid-body starting orientations tried during placement; one disables multi-start. |
| `typical_neighbor_distance` | `2.5` Å | Typical metal neighbor distance used to choose automatic anchor isomorphism depth. |
| `adsorbate_bond_tolerance` | `1.6` Å | Initial tolerance for matching molecular and surface anchor-pair distances. Larger values admit more candidate geometries, including off-centre binding. Relaxed contact checks use the separate neighbor-list multiplier. |
| `anchor_hull_tolerance` | `-0.2` Å | Signed-distance threshold for rejecting anchor centroids inside nanoparticle hulls. |
| `raycast_coverage_threshold` | `0.7` | Required exposed ray-disc fraction for slab surface classification; must be in `[0, 1]`. |
| `raycast_disc_samples` | `10` | Ray-disc sampling resolution per axis. |
| `kabsch_max_mappings` | `6969` | Maximum graph automorphisms examined during local Kabsch alignment. |
| `lateral_shells` | `0` | Surface-graph depth for lateral environments in electronic and free-energy calculations; zero requires sharing an anchor surface atom. Selected neighboring molecules participate in full, including their vibrational corrections. |

The three covalent-radius factors serve different purposes:
`neighbor_list_multiplier` defines ordinary graph bonds, `co_bond_factor`
determines which multi-coordinate anchor cliques can exist, and
`structure.surface_radius_factor` changes the ray-casting discs used only for
slab surface classification.

### Fourfold hollows on Pd(100)

The [Pd(100)](../example/h2_oxidation_pd100_uma.yaml) and
[Pd(111)](../example/h2_oxidation_pd111_uma.yaml) UMA examples use
`constants.co_bond_factor: 1.15` and `adsorption.anchor_k_max: 4`.
The four Pd atoms must pass all six pair tests, including the two 3.89 Å
diagonals. With the ASE radii, a factor of 1.15 allows 3.91 Å for H and
4.715 Å for O. At the default 0.90 the corresponding cutoffs are 3.06 Å
and 3.69 Å, so increasing the coordination cap alone cannot add these sites.

On clean Pd(111) at the same lattice constant, 1.15 preserves the atop,
bridge, fcc and hcp candidates for both elements. The next Pd–Pd separation
is 4.764 Å. For an open surface such as Pd(110), a single atom in a hollow
can sit below a ridge. When mapping a relaxed atomic hollow to equivalent
placements, OGKMC checks that the atom is outward of the mean height of
its bonded Pd atoms and preserves all intended contacts.

This factor affects molecular placements too. Keep stability pruning enabled
and inspect the surviving sites after changing it. For a different metal,
facet or strain, check the actual surface distances. Use a fresh output
directory and checkpoint when changing the site inventory.

### Lateral interaction range

With `kmc.lateral_interactions: true`, `constants.lateral_shells` controls the
range of surrounding occupied molecules included in both electronic-energy
and free-energy calculations. Zero includes only molecules
sharing an anchor surface atom; one also includes molecules attached to
nearest-neighbor surface atoms, and larger values extend this range.

The finite range is intentional: it truncates longer-range lateral interactions
to keep local calculations and classification tractable. It can introduce
small reaction-energy errors and nonzero closed-cycle energy sums when
different channels retain different surrounding molecules. Increase
`constants.lateral_shells` until the energies of interest converge. Including
the complete occupied environment consistently across channels resolves this
truncation. Larger neighborhoods increase calculation cost and can create
more distinct lateral classes.

For example, this fragment selects two hops for energies and coupled vibrational
corrections of the reacting adsorbate and its selected neighbors:

```yaml
constants:
  lateral_shells: 2
kmc:
  lateral_interactions: true
free_energy:
  enabled: true
```

In the [CO/Cu(111) UMA example](architecture.md#cocu111-example), increasing
from one to two hops removed a 6.93 meV relaxed cycle discrepancy because two
hops covered the entire occupied environment in that cell. The required range
and remaining error depend on the system and coverage.

`diffusion.max_hops` controls which diffusion moves are generated; it does not
set the lateral interaction range. When `kmc.lateral_interactions: false`,
all calculations omit surrounding occupied molecules regardless of
`constants.lateral_shells` or `free_energy.enabled`. Free-energy corrections
remain enabled for the reacting adsorbates and gas species. Site blocking and
reaction applicability still follow the actual surface occupancy.

The shell search starts at the reacting site's anchor surface atoms, or the
union of all endpoint anchors for diffusion and bond reactions. Selecting any
anchored atom of a neighboring molecule includes that entire molecule, without
recursively adding further neighbors through its other anchors.

## `optimization`

```yaml
optimization:
  optimizer: lbfgs
  optimizer_kwargs: {}
  neb_optimizer: anchored
  neb_optimizer_kwargs: {}
  neb_climb_optimizer: null
  neb_climb_optimizer_kwargs: null
  neb_method: improvedtangent
  neb_band_eval: images
  neb_geometry_guard_multiplier: 3.0
  neb_intermediate_check_interval: 10
  neb_intermediate_minimum_recheck_tolerance: 0.1
  neb_intermediate_minimum_max_candidates: 20
  neb_intermediate_stagnation_steps: 100
  neb_intermediate_max_refinements: 10
  neb_intermediate_energy_tolerance: 0.001
  neb_intermediate_minimum_prominence: 0.01
```

`optimizer` controls calculator-backed ordinary relaxations, including
generated catalyst structures, gas-phase reactants, adsorbate and bond-site
pruning, adsorption stability, and NEB endpoint relaxation. Valid values are
`lbfgs`, `bfgs`, `fire`, and `mdmin`.

`optimizer_kwargs` is a YAML mapping forwarded to the selected ASE
optimizer constructor for every ordinary relaxation. OGKMC supplies the
object being optimized and the logfile, so `atoms` and `logfile` cannot be
overridden. All other constructor keywords supported by the installed ASE
version are accepted and checked by `ogkmc validate-config`.

The default `neb_optimizer: anchored` selects the highest-energy segment
for both diffusion and bond changes. Keep `neb_optimizer_kwargs: {}`,
`neb_climb_optimizer: null`, `neb_climb_optimizer_kwargs: null`,
`neb_method: improvedtangent`, `neb_band_eval: images` and climbing enabled
for both active channels. The prominence must be positive.

The solver uses `BandSettings.efficient(reuse_curvature=True)` with
highest-segment selection and local repair of stretched gaps. It inspects
a fresh ordinary band after the first check interval or at the climbing
handoff, whichever comes first. It also checks at the stage limit.
When it finds intermediate minima, it fixes the nearest relaxed pair
around the highest interior image and repeats the search on that segment
only. A side without a new minimum keeps its current endpoint. Two
consecutive ordinary evaluations must have the same highest image and
a maximum residual of at most 0.50 eV/Å before climbing. A stretched
interval can be bisected once during a climb, followed by ordinary NEB
and a fresh handoff. A change of endpoints triggers the registered
intermediate check described below.

The Pd(100) and Pd(111) UMA examples set the
image grid, springs, valley settings and force thresholds explicitly.
For a new campaign, use a fresh output directory. Older input files
that specify a different optimizer or `workflow: connect` keep that choice.
For the previous default, set `neb_optimizer: bfgs` explicitly.
The ASE alternatives `bfgs`, `fire` and `mdmin` accept ordinary and
climbing constructor keywords via `neb_optimizer_kwargs` and
`neb_climb_optimizer_kwargs`. A null climbing optimizer or keyword
mapping inherits the ordinary choice. Each ASE stage starts a fresh
optimizer. All choices enter the calculation-cache identity.

Select `neb_optimizer_kwargs: {workflow: connect}` on a fresh anchored run
to use the experimental [connection workflow](../example/pd111_feed/README.md#debugging-complete-connections).
This workflow sets its own band and release optimizers and cannot be combined
with the anchored options below. It uses up to 56 steps per band stage
and 220 per release, subject to the configured channel step limits.
For a bond change, 12 steps without a lower maximum force trigger local
refinement from the best band in that stage. The correction uses force
differences on up to six reacting atoms. A corrected peak still requires
a converged climbing band and both downhill checks.
During climbing the bond workflow can repair a newly stretched band
once by bisecting the oversized intervals and returning to ordinary NEB.
If repeated changes in the moving images erase the Anderson history and
progress slows, the solver switches to fitting all residuals together.
When a deeper valley appears during reconstruction, the solver can
[restart from the relaxed minima](../example/pd111_ooh_neb/CONNECTIONS.md#when-a-rebuilt-band-develops-a-deeper-minimum).
New intervals consume the existing pair budget. The offline example's
`--defer-site-moves` option is unavailable in KMC.
If a reconstructed band reaches its step allowance with a stationary
peak and a residual within three times the force threshold, the solver
can continue for one additional stage. The continuation ends early after
24 steps without a smaller maximum force.
One additional mesh refinement is available if the spacing or midpoint
audit fails. All stages use the original acceptance criteria.
For a chemical CI band on the original pair, a release can miss the
pose tolerance because its force target is tighter than the input's.
With unchanged contact identity the solver can relax a copy of the
input at the release tolerance and compare the two minima. This
[endpoint check](../example/pd111_ooh_neb/CONNECTIONS.md#comparing-endpoints-at-the-same-force-tolerance)
keeps the original CI endpoints fixed and requires both sides to pass.
Each parent can search up to thirteen pairs, reduced to one plus twice
the configured refinement limit when that is smaller. An unseeded bond
search that finds no verified link on its first interval can spend one
of those slots on a fresh band with two extra images between the original
inputs. Geometry vetoes and endpoint escapes suppress that retry. The solver can
rebuild a denser mesh to satisfy the spacing check. It checks both downhill
branches of a saddle, probes nominal diffusion sites for downhill motion,
and retains intermediate minima. Only a direct result is eligible for the
existing transition-state checks. Other outcomes are withheld. No local
barrier is inserted automatically into a different reaction channel.

The connection search can follow additional bond changes during relaxation.
If a downhill branch reaches a distinct minimum, the solver can use it as a
new endpoint and search the remaining intervals. The direct-rate checks
still refer to the original reactant and product sites.

The default anchored search uses Anderson mixing on the band and FIRE
for final downhill verification. To test adaptive steepest descent for
the two verification runs only, use the following options on a new run.

```yaml
optimization:
  neb_optimizer: anchored
  neb_optimizer_kwargs:
    band_optimizer: anderson
    downhill_optimizer: spectral
  neb_climb_optimizer: null
  neb_climb_optimizer_kwargs: null
  neb_method: improvedtangent
  neb_band_eval: images
```

`band_optimizer` accepts `anderson`, `fire`, `sd` or `spectral` for
the initial ordinary and climbing stages. The solver still manages
retries and continuations. `sd` takes a capped step along the NEB force.
`spectral` adapts its length using consecutive force differences, with
a fresh scale when the active images or climbing image change.
`bond_precon: true` damps short light-atom stretches in the band updates
for Anderson and either descent method. It defaults to `false` and
cannot be enabled with FIRE. The independent `downhill_optimizer`
accepts `fire` or `spectral`. The latter
uses physical forces with no velocity, damps short bond stretches, and
halves steps that increase energy. It switches to limited-memory BFGS
near a basin. Near a shallow summit, a small force far from the intended
anchor triggers a tighter finish at one quarter of the release tolerance.
The endpoint is used only for verification and never attracts the atoms.
The final distance and energy checks still apply. These options leave
the early valley relaxations and the KMC rate safeguards in place.

Image counts exclude both endpoints. For a fixed-count experiment set
`bond.neb_n_images` and `diffusion.n_images`, disabling their respective
spacing rules. For a variable mesh keep the spacing rules active. A supplied
restart path defines its own initial count. See the [offline grid](../example/pd111_ooh_neb/optimizers.json)
for controlled optimizer comparisons using a fixed pair.

The anchored preset first runs short attempts of up to 45 steps per stage.
After the fast retries, a stalled or unfinished band can use the remainder
of `bond.neb_max_steps` or `diffusion.max_steps` beyond 45. A 1,000-step
setting allows 955 continuation steps per stage. These allowances apply
per segment. Earlier retries and separate minimum checks cost extra.
When a continuation allowance is available, the efficient solver screens
stalled climbs before continuation and screens fast direct candidates
after the midpoint test. It starts with the higher-energy anchor and uses
one-sided force differences (0.005 Å) on up to two mobile atoms that moved
furthest between the endpoint and peak. This costs at most six force calls
per side when the projected curvature is nonnegative. For negative curvature,
it tests both signs of a displacement along the softest direction (at most
0.12 Å). Only a downhill displacement may start a relaxation. The lower
candidate must descend monotonically to a force below 0.0025 eV/Å or 5%
of the band threshold, whichever is tighter, within 85 steps or the available
continuation allowance. Its displacement must exceed the pose tolerance
(0.25 Å) and its energy drop must exceed the configured prominence.
`endpoint_escape` withholds this path and records the new pose in the
solver's minimum callback. The original site and channel stay unchanged.
This limited probe can miss an escape. Small negative curvature alone
never invalidates an endpoint. Only an actual relaxation consumes a minimum
check. The solver reserves four checks before a long continuation and skips
the probe if no additional checks are available.

The solver checks for missed minima near the peak and continues an
unchanged band with FIRE, preserving the springs and the current climbing
state. During continuation, `neb_intermediate_stagnation_steps` bounds
the number of steps without a lower maximum force residual (default 100).
The ordinary ASE energy stagnation trigger, FIRE rollback and valley
recheck tolerances below apply to the standard workflow.

The anchored solver uses the configured minimum-check interval (five when
null), prominence and candidate limit (at most 16), and enforces an adjacent
gap of at most 1.15 Å or the configured spacing guard, whichever is tighter.
The climbing image and band must still meet the requested force threshold.
A direct candidate that needed FIRE continuation gets a final connectivity
test. Two copies displaced along the peak tangent relax without springs.
Both must return within 0.25 Å of their respective endpoints at a force
of at most 0.01 eV/Å or one fifth of the band threshold, whichever is
tighter. These checks reserve two minimum-candidate slots. A trajectory
that has already left its endpoint tolerance and fallen below that
endpoint by more than the prominence can veto the path early.
`unresolved_downhill` withholds the rate and leaves site stability undecided.

An exploratory flank relaxation can suggest a different pair before the
peak settles. If both final flank relaxations return to the original pair,
one early split can be reconsidered. This requires remaining check capacity
and a continuation allowance. The solver restores the exact input endpoints,
preserves the peak as a seed, and adds images only on sides whose mean
configuration-space spacing exceeds 80% of the gap limit. It solves a new
climbing band with uniform springs, checks all residuals and missing midpoints,
then releases two copies of the new peak using the same damped FIRE test
as for other rescued direct paths. A fast quasi-Newton flank check alone
cannot establish which endpoints a saddle connects.
A confirmed valley, repeated split or registered composite veto precludes
this retry. At every split, bond and diffusion channels check whether a
registered intermediate and its component events already represent the
route. A proven alternative suppresses the direct event. Without a proven
alternative the default anchored search keeps the selected segment. If it
converges, the rate uses the transition energy on the original energy scale
and the original KMC endpoints. The relaxed local bounds and the parent
profile are recorded in the refinement diagnostics. A standalone call
without a network classifier cannot make this decision for a shortened path.

For offline recovery from a verified downhill release to a different minimum,
`seed_neb_from_descent` keeps the summit and undisturbed side of a climbing
band, resampling the other side in periodic arc length. Supply the frames
in order from the displaced peak through the relaxed minimum. The returned
seed has no cached energies. The new calculation is local to this pair.

```python
from ogkmc.sites.stability import BandSettings, run_anchored_neb, seed_neb_from_descent

settings = BandSettings.efficient(start_climbing=True)
seed = seed_neb_from_descent(
    band, peak_index, release_frames, side="left", max_gap=settings.max_gap
)
[local] = run_anchored_neb(seed, calculator, settings)
```

Recheck both releases, topology and endpoint identities on the final band
before using a local energy difference. Where the adsorbates are identical,
keep their ordering consistent throughout a band. A new mapped interpolation
can choose an equivalent ordering at the outset.

`neb_geometry_guard_multiplier` controls the geometric rollback threshold for
both diffusion and bond NEBs. The maximum adjacent-image atom displacement is
the multiplier times `diffusion.image_spacing` or `bond.neb_image_spacing`.
The default `3.0` therefore gives a 0.75 Å limit for the default 0.25 Å image
spacing. Changing this multiplier does not change the dynamically selected
number of images. It must be finite and greater than zero, and it is included
in calculation-cache identities.

### ASE optimizer workflow

The following periodic inspection, rollback and stagnation rules apply to
explicit `bfgs`, `fire` and `mdmin` workflows.

`neb_intermediate_check_interval` inspects the initial band and every ten
optimizer steps by default, during both ordinary NEB and CI-NEB. It is independent
of stagnation and segment-refinement budgets. Set it to `1` for every step, or
`null` to disable periodic inspection while keeping the established final-profile
and recovery checks. The observer uses ASE's current band energy cache; the
`aseneb` method additionally evaluates its unevaluated endpoint energies once.
Every interior valley with at least `neb_intermediate_minimum_prominence` (0.01 eV)
of topographic prominence is a candidate, including broad or flat valleys and
valleys away from the highest peak. A valley in an unconverged band does not prove
a stable minimum.

Each new pose is copied and relaxed without NEB springs, using the ordinary
`optimizer`, its settings, and the channel's force tolerance and step budget.
The current calculator lease is reused sequentially, so a single-calculator pool
can run this search without taking a second lease. The surface's PBC, frozen
atoms, atom order and other constraints remain intact. The live band, optimizer
velocities and adaptive controls are preserved. A finite relaxation that exhausts
its budget is recorded as an unstable candidate and NEB continues. Calculator
errors, invalid layouts and nonfinite results remain failures.

Force-converged candidates immediately enter the existing registered-placement
and component-event topology classifier. Only a proven composite suppresses the
direct event; unmatched candidates leave the live band optimizing. Candidate
relaxation by itself supplies neither a transition state nor a rate. The channel's
existing transition-state topology and thermochemistry checks still govern rates.

`neb_intermediate_minimum_recheck_tolerance` defaults to 0.1 angstrom maximum
ordered displacement under the minimum-image convention. It skips repeated source
or relaxed poses while allowing changed valleys to be reconsidered. It does not
align or translate a surface-relative pose, which would erase changes in adsorption
placement. `neb_intermediate_minimum_max_candidates` bounds these relaxations to
20 per NEB attempt, separately from the segment-refinement budget. All three
settings and the updated policy participate in calculation-cache identities.

Periodic outcomes appear in `neb_minimum_checks` in reaction/diagnostic JSON and
survive checkpoints. The `minimum_checks/` directory beside each reaction or
diagnostic stores each candidate, relaxed pose, complete source band and JSON
outcome, including unstable and failed candidates. Its `results.json` lists them.
These diagnostic assets are retained regardless of `persist_neb_path`.

The remaining `neb_intermediate_*` controls define a deliberately narrow
stalled-path refinement. During the ordinary stage, OGKMC tracks the lowest
interior-image electronic energy. After 100 consecutive optimizer steps
without a decrease of at least `neb_intermediate_energy_tolerance`, it finds
the highest-energy interior image and the nearest local minimum on each side.
An interior image counts as a minimum only when it lies below both neighboring
images by at least `neb_intermediate_minimum_prominence`; the original
endpoints also count as bounding minima.

Every successfully converged ordinary or CI-NEB stage also receives a final
energy-profile inspection, without waiting for the stagnation threshold. If a
usable minimum bracket remains, OGKMC shortens and reruns that segment before
advancing from ordinary NEB to CI-NEB or returning a final result. This catches
bands that converge in fewer than 100 steps as well as profiles reshaped by the
climbing-image stage.

A distance-guard rollback is a second, immediate trigger for the same check:
OGKMC first restores the whole valid band with the lowest maximum NEB force
in the current optimizer stage, then evaluates that restored band's electronic
energy profile. It does not inspect the rejected stretched geometry or merely
the most recent valid frame. This check runs during either ordinary or CI-NEB
and does not wait for the 100-step stagnation threshold, even if rollback
consumes the last allowed stage step. A usable minimum bracket starts a fresh
ordinary/CI-NEB calculation with the normal per-stage budget. Otherwise, the
existing reduced-step rollback resumes within the remaining budget, or reports
non-convergence when that budget is exhausted.

If the two bounding states include at least one interior minimum, OGKMC
optimizes the selected interior state or states with the ordinary `optimizer`
and runs the standard ordinary/CI-NEB workflow between that pair. A replacement
band is checked by the same stagnation and rollback rules and may be shortened
again, up to `neb_intermediate_max_refinements` times in one calculation
(default 10). It does not run NEBs between the other minima or refine the
remaining path segments. This is faster but can miss a competing barrier. The
final transition energy is nevertheless
combined with the original reaction endpoint energies (A/B for diffusion or
A+B/C for bond changes) for the stored forward and reverse energetics. The
most recently selected optimized states are written as
`neb_refinement_initial.extxyz` and `neb_refinement_final.extxyz`, and the
indices, detected electronic-energy profile, and policy are stored in
`reaction.json` and the calculation cache. The metadata also distinguishes
`energy_stagnation`, `geometry_rollback`, and `converged_profile`, and records
the source stage and, for rollback, the checkpoint's maximum NEB force and
optimizer step. It also records the total refinement count and configured
limit.

### Transition energy and rates

The calculated transition energy remains the raw recorded value. At
rate construction, both reversible directions use the same effective level,
`max(E_ts, max(E_initial, E_final) + 0.1 eV)`. Thus the direction from the
higher-energy endpoint receives the 0.1 eV minimum while the opposite barrier
also includes the endpoint energy difference; this preserves detailed energy
consistency rather than independently forcing both directions to 0.1 eV.

Bond and diffusion checks compare the raw electronic peak with the higher of
the two starting energies before applying any rate floor. This includes both
the original endpoints and the endpoints of any refined segment. A gas-product
reaction also checks the surface plus isolated gas reference and the physical
precursor. A peak more than 0.001 eV below any of these levels leaves the
search unresolved and receives no direct rate. The endpoints can still be
stable. The same check applies to saved results on reuse.

Energies within 0.001 eV of the higher endpoint are compatible with a vanishing
barrier, subject to the usual convergence and connectivity checks. Bond events
record the matched endpoints, raw energies, tolerance and rate floor in
`ts_energy_diagnostic`. This tolerance is independent of intermediate-minimum
prominence. The experimental `connect` solver requires each verified climbing
image to be strictly above its own two minima. A measured downhill diffusion
path is reported separately and does not count as a converged saddle.

`neb_method` selects ASE's NEB force and tangent formulation for both the
ordinary and climbing-image stages. Valid values are:

- `improvedtangent` (default): energy-weighted Henkelman--Jónsson tangents and
  tangential spring forces.
- `aseneb`: ASE's standard tangent, selected relative to the current
  highest-energy image.
- `eb`: the full elastic-band spring force, including perpendicular spring
  components.
- `spline`: spline-derived tangents plus ASE's spline-curvature spring force.
- `string`: spline-derived tangents with equal-arc-length redistribution after
  optimizer position updates instead of an explicit spring force.

The method is part of the calculation-cache identity. `spline` and `string`
fit splines through Cartesian image coordinates; for periodic paths, unwrap
cross-boundary atomic trajectories consistently before using them. Changing
the method can substantially change the projected force norm, so compare
methods from the same saved coordinates rather than treating their reported
`fmax` values as directly interchangeable.

For a conservative FIRE setup that limits bad initial geometries, configure
both the initial adaptive timestep and its upper bound; `dt` alone will grow
toward ASE's `dtmax`. `maxstep` adds a separate displacement cap:

```yaml
optimization:
  optimizer: fire
  optimizer_kwargs:
    dt: 0.01
    dtmax: 0.05
    maxstep: 0.05
    downhill_check: true
  neb_optimizer: fire
  neb_optimizer_kwargs:
    dt: 0.01
    dtmax: 0.05
    maxstep: 0.05
    downhill_check: true
  neb_climb_optimizer: mdmin
  neb_climb_optimizer_kwargs:
    dt: 0.05
    maxstep: 0.01
  neb_method: improvedtangent
```

### FIRE downhill recovery for NEB

ASE's FIRE `downhill_check` compares the maximum potential energy along the
band before accepting a step. NEB, however, follows projected physical and
spring forces, which are not the negative gradient of that maximum-energy
scalar. An ordinary NEB step can therefore be useful even when the maximum
image energy rises. Repeated rejection of such steps restores the same
coordinates, zeros the FIRE velocity, and multiplies `dt` by `fdec`; the
visible symptom is many identical energy and `fmax` lines while `dt` approaches
zero.

OGKMC treats `downhill_check: true` for ordinary FIRE NEB as a temporary
preconditioner:

1. FIRE begins with downhill checking enabled and retains ASE's normal rollback
   behavior.
2. OGKMC watches the rollback callback and the live FIRE timestep.
3. After five rollback halvings, OGKMC disables downhill checking, restores
   the stage's initial `dt`, and continues with the velocity reset performed by
   FIRE. The change is internal; no second optimizer or YAML setting is needed.
4. A warning containing `disabling it and restoring dt=` records the switch.

If FIRE is selected for CI-NEB, OGKMC disables downhill checking immediately
because the climbing image is intentionally driven uphill. A separate MDMin
climbing stage is the conservative configuration shown above. When
`downhill_check` is already `false`, OGKMC does not install the recovery
behavior.

This recovery prevents a zero-timestep loop; it does not prove that a band is
chemically valid. Inspect the saved initial and optimized paths for image
continuity, overlaps, endpoint integrity, topology, energies, and forces before
accepting a barrier or transition state.

Numerical NEB non-convergence is likewise not a chemical stability result.
OGKMC preserves the last-known band, leaves the lateral class undecided, and
omits only that reaction from the current rate-index sweep. Other valid
reactions remain available, so one exhausted optimizer cannot prevent the KMC
loop from starting. A recorded numerical failure, an invalid structure or a
registered composite event disables both the target NEB and any preparatory
bare NEB for that target, including after checkpoint resume. The failed
structures remain available for diagnostics. Other local environments are
evaluated independently. If the optional bare warm start fails, an eligible
target can still use its configured interpolation.

The supported algorithmic keywords depend on the selected optimizer and the
installed ASE version. Common controls are `maxstep` and `alpha` for BFGS;
`dt`, `maxstep`, `dtmax`, `Nmin`, `finc`, `fdec`, `astart`, `fa`, `a`, and
`downhill_check` for FIRE; and `dt` plus `maxstep` for MDMin. ASE lifecycle
keywords such as `restart` and `trajectory` are also forwarded, but a single
global path is reused by many relaxations and can collide in concurrent runs;
omit those keywords unless the path lifecycle is managed externally.

`neb_band_eval` controls how OGKMC evaluates the band during each optimizer
step. The default `images` mode sends one image at a time through the calculator
leased by that NEB. The `batched` mode sends the whole band through one stacked
model call when the calculator supports it. This allows a single-GPU MLIP to
amortize dispatch and host-device overhead across the band. The NEB physics,
optimizer, and constraints do not change; only the force-evaluation access
pattern changes. An unsupported calculator logs a warning and uses `images`.

**When to use `batched`.** It helps when the calculator is a GPU machine-learned
potential and the barriers are real (multi-step NEBs). On UMA (`uma-s-1p2`) it
gives roughly 10x faster barriers with the barrier value unchanged to within
model round-off. It does nothing useful for near-instant CPU calculators such as
EMT. When a run is left on the `images` default but the calculator would support
batching, a one-time `INFO` hint is logged suggesting the flag.

**Which calculators batch.** FAIR-Chem calculators (UMA and its sibling
checkpoints) are batched automatically. Any other calculator is batched if it
exposes an `evaluate_band(images)` method returning one `(energy, forces)` pair
per image; otherwise the run falls back to `images`. To add a new model, either
give its calculator an `evaluate_band` method (the `CallableBandEvaluator` path)
or add a small evaluator class in `ogkmc/sites/stability/band_eval.py` next to
`FairChemBandEvaluator`. The evaluator returns *raw* model forces per image;
`FixAtoms` and all NEB projections are applied afterward by the unchanged ASE
path, so a new backend only has to answer "energy and forces for these
structures in one call."

## `structure`

| Key | Default | Meaning |
| --- | --- | --- |
| `kind` | `surface` | `surface`, `nanoparticle`, or `file`. |
| `path` | `null` | Catalyst file for `kind: file`. Relative paths resolve from the configuration file's directory. |
| `format` | `null` | Optional ASE reader format. `null` lets ASE infer the format from `path`. |
| `index` | `-1` | Frame selected from a multi-frame catalyst file. ASE indexing is used; `-1` selects the last frame. |
| `frozen_indices` | `null` | Optional zero-based catalyst atom indices to constrain for `kind: file`. |
| `composition` | internal default `Cu` | Element/composition accepted by the structure builder. Set `Pt` for the supplied examples. |
| `crystal_structure` | `fcc` | Crystal structure passed to the builder. |
| `miller_index` | `[1, 1, 1]` | Three-index surface orientation. |
| `lattice_constant` | `null` | Explicit lattice parameter or builder-specific value; `null` requests calculator/reference handling. |
| `min_slab_size` | `8.0` Å | Minimum slab thickness. |
| `min_vacuum_size` | `12.0` Å | Minimum vacuum thickness. |
| `goal_x`, `goal_y` | `12.0` Å | Target lateral dimensions. |
| `n_freeze_layers` | `2` | Number of bottom layers to constrain. |
| `surface_side` | `top` | Slab face classified as exposed: `top`, `bottom`, or `both`. Anchors and molecules extend outward from each selected face (+z at the top, -z at the bottom). |
| `surface_radius_factor` | `1.0` | Covalent-radius multiplier for slab ray-casting discs. |
| `nanoparticle_hull_tolerance_factor` | `0.5` | Covalent-radius multiplier for nanoparticle hull-atom classification tolerance. |
| `fmax` | `0.05` eV/Å | Structure relaxation threshold. |
| `max_steps` | `1000` | Maximum structure relaxation steps. |
| `n_atoms` | `null` | Approximate nanoparticle atom count. |
| `surface_energies` | `null` | Explicit facet energies; `null` calculates them when needed. |
| `surface_energy_facets` | `[[1,1,1],[1,0,0],[1,1,0]]` | Facets used for nanoparticle surface-energy calculations. |
| `surface_energy_layers` | `6` | Layers in facet calculations. |
| `surface_energy_vacuum` | `10.0` Å | Vacuum in facet calculations. |
| `surface_energy_fmax` | `null` | Optional facet-specific force threshold. |
| `surface_energy_max_steps` | `null` | Optional facet-specific step limit. |
| `extra_kwargs` | `{}` | Additional builder keyword arguments. |

Positive sizes and force thresholds are required for built structures.
`n_freeze_layers` may be zero. Unconverged structure optimization is an error.

Surface slabs use the shortest equivalent in-plane lattice vectors before
tiling to `goal_x` and `goal_y`, so an integer-sheared primitive cell from
pymatgen does not change the repeat counts. This basis reduction preserves
the layers and vacuum; `extra_kwargs.orthogonalise: false` still retains
naturally skewed surfaces such as FCC(111).

File-backed structures use any single-frame or multi-frame format supported by
the installed ASE version:

```yaml
structure:
  kind: file
  path: ./structures/catalyst.extxyz
  index: -1
  # format: extxyz
  frozen_indices: [0, 1, 2, 3]
```

OGKMC does not rebuild or relax a file-backed catalyst. It first loads the
selected frame and detaches any serialized calculator. For a periodic slab, it
then detects the two connected lattice directions and, when necessary, applies
one rigid rotation that aligns the surface normal with Cartesian +z. This
preserves the cell Gram matrix, interatomic geometry, atom order, and frozen
atoms for skew and arbitrarily oriented cells. The catalyst provenance records
the original surface normal and the applied transform. Subsequent chemistry
uses the configured calculator.

The `path` is required, and the file must provide cell vectors and
periodic-boundary metadata suitable for surface classification. Explicit
`frozen_indices` are checked against the selected atom count and become the
portable frozen mask used by chemistry, KMC, checkpoints, and trajectory
output. Omit the field to combine `atoms.info["frozen_indices"]` with ASE
`FixAtoms` constraints from the selected frame. Other constraint types do not
mark atoms as fully frozen. Set `frozen_indices: []` to discard imported frozen
metadata. During preflight, OGKMC resolves the source path, parses the frame,
and reports the resolved path, frame index, atom count, and frozen count before
it checks the calculator.

## `reactants`

`reactants` is a list. `smiles` is required for each entry.

| Key | Default | Meaning |
| --- | --- | --- |
| `smiles` | required | Input SMILES; canonicalized internally. |
| `add_hydrogens` | `true` | Add implicit hydrogens during molecular construction; the resulting atom inventory is retained during coupling, dissociation, and later network expansion. |
| `relax_in_gas` | `true` | Relax gas geometry. If false, a finite single-point energy is still computed. |
| `fmax` | `0.05` eV/Å | Force threshold for the optional gas-phase relaxation. |
| `max_steps` | `500` | Optimizer step limit for the optional gas-phase relaxation. |
| `partial_pressure_bar` | `null` | Species partial pressure; when omitted, inherits `free_energy.pressure_bar`. Zero prevents gas adsorption. |
| `symmetry_number` | `null` | Optional ideal-gas symmetry-number override. By default it is inferred from the final gas geometry with pymatgen. |
| `spin` | `null` | Total spin S for the ideal-gas entropy term `k_B ln(2S + 1)`. An explicit value also seeds molecular initial magnetic moments. The fallback is `free_energy.default_spin`. |
| `energy_correction_ev` | `0.0` | Signed energy in eV added once per isolated gas molecule, including in electronic-only runs. |
| `geometry` | `null` | `auto`, `linear`, `nonlinear`, or `monatomic`. |

Isotope labels in SMILES set ASE isotope masses. For example, `[2H][2H]`
constructs deuterium with approximately `2.014102 u` per atom. These masses
are preserved in adsorption structures, reaction paths, thermochemistry, and
fragmentation/coupling of Reactant or ASE Atoms inputs. Unlabelled atoms retain
ASE's elemental masses. Atoms inputs with arbitrary masses that cannot be
represented by isotope-labelled SMILES are rejected during fragmentation or
coupling instead of silently changing their masses.

With `add_hydrogens: false`, only written hydrogen atoms and bracket hydrogen
counts are materialized. For example, `[H]C` contains one H and one C, while
`[CH3]` contains one C and three H atoms.

SMILES must describe one connected molecule, without dummy atoms, trailing
names, or CXSMILES extensions. Atom-map numbers do not distinguish species;
isotopes and stereochemistry do. Duplicate feeds are rejected by both their
normalized labels and their materialized atom inventories.

The CO spellings `[C]=O` and `[C-]#[O+]` both use OGKMC's neutral `[C]=O`
bond-chemistry convention. When `bond.enabled: true`, other formally charged
species are rejected because the enumerator uses a charge-free radical model.
This restriction also applies to the direct fragmentation and coupling APIs.
It is not a general resonance, tautomer, or spin-state equivalence rule.

The produced gas graph is checked against the input SMILES after optional
relaxation, including its materialized hydrogen inventory. Missing or extra
bonds cause `ReactantConnectivityError`; the diagnostic reports atom-index
pairs and the applied `constants.neighbor_list_multiplier`. Atom counts,
elements, and isotope masses must also agree. `relax_in_gas: false` skips ASE
optimization but retains this validation of the generated structure.

If gas-phase relaxation changes connectivity, `ReactantGasUnstableError`
(a `ReactantConnectivityError` subclass) identifies a chemically unstable
species. Initial leaf discovery and runtime expansion exclude that species
and every template requiring it, record `unstable_gas` in the bond registry,
and continue without retrying it, including after checkpoint resume.
Explicitly configured feed species still fail validation instead of silently
changing the requested feed. Unrelaxed geometry errors, atom-identity errors,
and calculator/backend failures are not classified as gas instability.

Feed reactants define which desorbing gas species are excluded from the strict
post-processing product definition. Species auto-built from bond templates
are surface-generated leaf species and receive zero gas pressure.

### Gas energy references

Each configured molecule can have its own spin and energy offset. Both
[Pd(100)](../example/h2_oxidation_pd100_uma.yaml) and
[Pd(111)](../example/h2_oxidation_pd111_uma.yaml) use the following O₂ entry.

```yaml
reactants:
  - smiles: "O=O"
    add_hydrogens: false
    geometry: linear
    spin: 1.0
    energy_correction_ev: -0.46772
```

The isolated gas reference is `E_gas = E_calculator + energy_correction_ev`.
When `free_energy.enabled` is true, `G_gas = E_gas + g_correction`. The
ideal-gas correction already includes the spin entropy. For triplet O₂,
S = 1 gives a contribution of −0.02840 eV at 300 K. The energy offset
leaves this term, forces, vibrations, surface energies and NEB images
unchanged. A negative offset stabilizes the gas and raises the adsorption
energy by the same magnitude. Reactions that release gas use the same
shifted reference.

For nonzero offsets, `run_manifest.json` records `uncorrected_energy_ev`,
`energy_correction_ev` and `energy_ev` in the feed's `thermochemistry`
entry. Changing the offset requires a fresh run with a new output directory
and checkpoint path. Zero retains compatibility with unshifted references.

#### How the Pd examples were calibrated

[FAIR-Chem's OC20 guidance](https://facebookresearch.github.io/fairchem/uma-tutorial/)
uses H₂O and H₂ to establish an oxygen reference because OC20 was trained
on surface systems. Here we keep the two gas energies computed by
`uma-s-1p2`/`oc20` for H₂ and H₂O and assign the entire water-formation
error to O₂. This fits the gas reaction at the example conditions. It
does not measure the singlet–triplet splitting or validate surface barriers.

At 300 K and 1 bar, the [NIST-JANAF water vapor table](https://janaf.nist.gov/tables/H-064.html)
gives ΔfG° = −228.500 kJ/mol = −2.368236 eV for
H₂(g) + ½ O₂(g) → H₂O(g). The following unshifted values include
OGKMC's ideal-gas contributions with symmetry number 2 for each molecule.

| Gas | SMILES | S | E (eV) | G° (eV) |
| --- | --- | ---: | ---: | ---: |
| H₂ | `[H][H]` | 0 | −6.940631 | −6.990119 |
| O₂ | `O=O` | 1 | −8.519200 | −8.971695 |
| H₂O | `[H]O[H]` | 0 | −14.151879 | −14.078063 |

The unshifted ΔfG° is −2.602097 eV. Because the reaction consumes half
an O₂ molecule, the per-molecule shift is
`2 × (ΔfG°_model − ΔfG°_target) = −0.46772 eV`. OGKMC applies the
configured value as a constant at any temperature. Recalibrate for other
models or reference conditions. The DFT example keeps its own gas reference.

## `calculator`

Exactly one calculator construction style is required:

```yaml
calculator:
  import_path: ase.calculators.emt.EMT
  kwargs: {}
```

or:

```yaml
calculator:
  factory: fairchem.core.FAIRChemCalculator
  factory_kwargs:
    predict_unit:
      factory: ogkmc.io.fairchem.get_predict_unit_on_device
      factory_kwargs:
        name_or_path: uma-s-1p2
        device: cuda
    task_name: oc20
  copies: 4
  gpu_devices: [cuda:0, cuda:1, cuda:2, cuda:3]
  gpu_device_arg: predict_unit.factory_kwargs.device
  max_workers: 4
```

| Key | Default | Meaning |
| --- | --- | --- |
| `import_path` | `null` | Dotted calculator class. |
| `kwargs` | `{}` | Class constructor arguments. |
| `factory` | `null` | Dotted factory callable; mutually exclusive with `import_path`. |
| `factory_kwargs` | `{}` | Factory arguments. |
| `copies` | `1` | Number of independent calculator instances. Independent site/NEB work and vibration displacements share this pool; one NEB holds one copy for its full lifecycle. |
| `gpu_devices` | `null` | Optional device list assigned across copies. |
| `gpu_device_arg` | `device` | Constructor/factory argument that receives a device. |
| `max_workers` | `null` | Maximum concurrent calculator tasks; defaults to the number of copies. |

These settings define two levels of concurrency. First, `copies` creates
independent calculator objects, and `max_workers` limits the number of
concurrent OGKMC tasks. Separate NEBs may run concurrently, but each NEB keeps
one calculator for its complete lifecycle and does not distribute its images
across the pool. Second, calculator-specific factory arguments control
parallelism inside one calculator.

For FAIR-Chem UMA, configure one OGKMC copy per GPU and pass each ordinal to
the nested `get_predict_unit_on_device` factory. The helper selects that ordinal
while constructing the `device: cuda` predictor and verifies the resolved
device. It requires one FAIR-Chem worker so each calculator remains on one
device. FAIR-Chem's own `workers` option distributes one predictor calculation
internally and should not be combined with per-GPU OGKMC copies.

Every configuration must set exactly one of `calculator.import_path` or
`calculator.factory`. Omitting both is a validation error. EMT is used only
when selected explicitly.

`import_path` and `factory` are mutually exclusive. Their corresponding
argument fields must be mappings, `max_workers` cannot exceed `copies`, and a
non-empty `gpu_devices` list must contain one unique string per calculator
copy. The same mapping and callable-declaration checks apply to nested generic
factory specs inside calculator arguments.

Local files and directories nested anywhere in `kwargs` or `factory_kwargs`
are identified by their contents for cache and resume compatibility. Remote
model names cannot be inspected, so OGKMC retains those aliases literally.
Use an immutable model revision, commit, or digest rather than a mutable alias
such as `latest`; otherwise a remote artifact could change without the local
cache or resume contract being able to detect it.

## `adsorption`

| Key | Default | Meaning |
| --- | --- | --- |
| `prune_stable_only` | `true` | Optimize one representative per candidate class with the potential and retain stable classes. Each representative first undergoes a fixed-slab rigid-molecule optimization, then the ordinary relaxed optimization. |
| `prune_fmax` | `0.05` eV/Å | Convergence threshold for each stable-site optimization stage. The rigid stage tests net translation and length-scaled torque; the relaxed stage tests free-atom forces. |
| `prune_max_steps` | `500` | Per-stage stable-site optimization limit; each candidate may use this many rigid steps followed by this many relaxed steps. |
| `endpoint_fmax` | `0.05` eV/Å | Occupied/unoccupied endpoint threshold used to construct adsorption/desorption rates. |
| `endpoint_max_steps` | `200` | Occupied/unoccupied endpoint step limit. |
| `anchor_k_max` | `4` | Maximum anchor clique size. Four covers atop, bridge, three-fold, and four-fold sites while bounding dense-graph enumeration; set to `null` for legacy unbounded enumeration. |
| `exclude_hydrogen_anchors` | `false` | Allow every exposed atom to anchor. Set to `true` to exclude H when at least one non-hydrogen atom is exposed. |
| `allow_shared_anchor_cliques` | `false` | Also try a directly bonded pair of eligible anchors in one molecule on the same surface clique. |
| `n_shells_anchor` | `null` | Anchor-environment graph depth; `null` selects it automatically from molecular reach. |
| `pair_n_shells` | `1` | Local graph depth used to classify multi-anchor molecular placements. |
| `max_pair_shells` | `10` | Maximum allowed surface-graph path length between anchors in one placement. |

By default, methanol has five candidate anchors (O and four H). Its carbon
lies inside the molecular convex hull. With `exclude_hydrogen_anchors: true`,
only O is eligible. Methane retains its four H anchors in both modes.
This setting affects anchor selection for feed and newly discovered species.
It leaves the molecular atom inventory and subsequent symmetry and stability
checks unchanged. To resume a checkpoint written before this setting existed,
use `true` to match its stored anchors. Start a fresh run to include the new
H candidates.

Changing `constants.co_bond_factor` or `anchor_k_max` on a reused graph rebuilds its anchor cache, including
when changing a finite cap to `null` (`None` in Python) for uncapped enumeration.

With `allow_shared_anchor_cliques: true`, a pair may share a surface atom,
bridge or hollow if both elements have that clique in their anchor lists.
Other anchors in that placement each use their own clique. A shared pair
keeps its initial bond length and starts along a gap in the local substrate
directions. The usual geometry and stability filters apply. Symmetry-related
assignments are grouped. Each retained molecular placement occupies the
clique once and prevents another molecule from taking it.

Each physical placement contributes one adsorption rate. Exchanging identical
atoms in a trial pose counts once when a single permutation preserves the
molecular bonds, atom properties, surface contacts and all positions under
periodic boundaries. Different orientations, isotope assignments and
placements on different surface atoms remain distinct.

This option applies to feed species and newly generated species. It can
introduce a molecular adsorption step before dissociation. The gas fallback
is only used for a molecule with no surviving adsorbed site. Changing the
option changes the site catalogue and requires a fresh checkpoint.

### Adsorption rate per placement

The reversible adsorption model sets one common energy level 0.100 eV
above the higher endpoint. Define Δ as the occupied energy minus the sum
of the empty surface energy and the standard-state gas energy. When the
free energies are available, Δ is ΔG at the run temperature. The
electronic-energy calculation uses ΔE instead.

| Direction | Barrier | Rate per placement |
| --- | --- | --- |
| Adsorption | `EA_MIN + max(0, Δ)` | `κ (kBT/h) exp(−barrier/kBT) (p/p°)` |
| Desorption | `EA_MIN + max(0, −Δ)` | `κ (kBT/h) exp(−barrier/kBT)` |

Here `EA_MIN` is 0.100 eV and `p°` is 1 bar. A negative adsorption energy
can become a positive adsorption free energy when gas entropy is lost.
For example, ΔG of +0.234 eV gives a 0.334 eV adsorption barrier and a
0.100 eV desorption barrier. The KMC propensity for a species sums rates
over its applicable placements. A subsequent surface bond change has
its own NEB transition energy.

## `kmc`

| Key | Default | Meaning |
| --- | --- | --- |
| `temperature_k` | `500.0` K | KMC temperature; must be positive. |
| `n_steps` | `1000` | Total target step across all restarts. Zero is allowed. |
| `transmission_coefficient` | `1.0` | Non-negative Eyring coefficient. |
| `log_every` | `100` | Concise KMC progress cadence; `0` disables step messages. |
| `random_seed` | `69` | Initial random seed. Checkpoint resume restores RNG state. |
| `lateral_interactions` | `true` | Include neighboring molecules within `constants.lateral_shells` in reaction energies, free-energy corrections, and classification. `false` omits neighboring molecules in both electronic and free-energy modes. |

## `diffusion`

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `false` | Enable diffusion channels. |
| `max_hops` | `0` | Maximum surface-graph separation used to form hop candidates. |
| `n_shells_pair` | `1` | Local graph depth used for pair classification. |
| `prune_by_adsorption_pair` | `true` | Select the smallest local graph for each pair of adsorption classes and keep distinct orientations on those same sites. |
| `fmax` | `0.01` eV/Å | NEB force threshold. |
| `max_steps` | `200` | NEB optimization limit. |
| `n_images` | `10` | Fixed interior-image count when `image_spacing` is `null`; total frames add two endpoints. |
| `image_spacing` | `0.25` Å | Enable dynamic image selection and limit every adjacent-image atom displacement to three times this value. |
| `min_images` | `6` | Minimum dynamically selected interior-image count, giving at least eight total frames. |
| `max_images` | `8` | Maximum dynamically selected interior-image count, giving at most ten total frames. |
| `climb` | `true` | Refine the ordinary NEB with a climbing image unless either raw directional barrier is below 0.1 eV. |
| `spring_k` | `5.0` eV/Å² | NEB spring constant used for both optimization stages. |
| `interpolation` | `linear` | `linear` or `idpp`. |
| `persist_neb_path` | `false` | Save both image sequences for successful runs; failed NEBs retain their initial and last-known bands automatically. |

Dynamic image selection begins after both endpoints are relaxed and their atoms
are paired. OGKMC first finds `d_max`, the largest minimum-image displacement
between corresponding atoms. It then calculates
`ceil(d_max / image_spacing) - 1`, clips the result to
`min_images`/`max_images`, and adds the two endpoint frames. Set
`image_spacing: null` to use exactly `n_images`. If the maximum bound limits the
count, the persisted `estimated_linear_spacing_ang` can exceed the requested
target and `count_limited_by` becomes `maximum`. The bond channel follows the
same sequence through `neb_image_spacing`, `neb_min_images`, `neb_max_images`,
and `neb_n_images`.

Dynamic spacing also supplies a geometric guard during both the ordinary and
climbing-image stages. After every optimizer step, OGKMC measures the
MIC-aware displacement of every unfrozen atom between adjacent images. If any
displacement exceeds `optimization.neb_geometry_guard_multiplier` times the
configured spacing, the step is rejected and
the lowest-force geometrically valid band from that stage is restored. A fresh
optimizer resets its velocities and continues within the original step budget.
For FIRE, both `dt` and `dtmax` are halved on every geometric restart. MDMin
halves `dt`; BFGS, which has no timestep, halves `maxstep`. Set the spacing to
`null` to use a fixed image count without this derived geometric limit.

## `bond`

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `false` | Enable bond-changing channels. |
| `bond_max_hops` | `0` | Maximum distance in surface graph edges between A and B, and from adsorbed C to the union of A and B. Zero requires a shared surface atom at each check. |
| `include_parent_bridges` | `false` | Also allow disjoint A and B placements that retain the separate surface anchors of adsorbed C. Prune this family separately. |
| `bond_types` | `["SINGLE", "DOUBLE", "TRIPLE"]` | Allowed RDKit bond types. |
| `include_ring_bonds` | `false` | Include ring-bond transformations. |
| `include_homo_coupling` | `true` | Permit A + A coupling templates. |
| `include_dissociation` | `true` | Generate C to A + B templates. |
| `include_coupling` | `true` | Generate A + B to C templates. |
| `deduplicate_iso` | `true` | Deduplicate graph-isomorphic classes. |
| `gas_lift_height` | `6.0` Å | Staging lift used to align a gas product above the reacting site. |
| `gas_precursor_relax` | `true` | For gas products, relax an intact adsorbed molecular precursor before the bond NEB. The slab and lateral environment are fixed for this step. |
| `gas_precursor_distance` | `2.5` Å | Initial minimum molecule-to-slab distance for the precursor relaxation. |
| `auto_build_leaf_species` | `true` | Build implied species absent from the feed list. |
| `pair_n_shells` | `1` | Ego-graph depth for triple pruning. |
| `prune_by_triple` | `true` | Select the smallest local graph for each adsorption triple within each enabled family and keep distinct orientations on those same sites. |
| `prune_with_calculator` | `true` | Relax and reject unstable A+B endpoints. |
| `prune_fmax` | `0.05` eV/Å | Bond-pruning threshold. |
| `prune_max_steps` | `500` | Bond-pruning step limit. |
| `neb_fmax` | `0.01` eV/Å | Bond NEB threshold. |
| `neb_max_steps` | `200` | Bond NEB step limit. |
| `neb_n_images` | `10` | Fixed bond-NEB interior-image count when `neb_image_spacing` is `null`. |
| `neb_image_spacing` | `0.25` Å | Enable dynamic bond-NEB selection and limit every adjacent-image atom displacement to three times this value. |
| `neb_min_images` | `6` | Minimum dynamically selected bond-NEB interior-image count, giving at least eight total frames. |
| `neb_max_images` | `8` | Maximum dynamically selected bond-NEB interior-image count, giving at most ten total frames. |
| `neb_climb` | `true` | Refine the ordinary bond NEB with a climbing image unless either raw directional barrier is below 0.1 eV. |
| `neb_spring_k` | `5.0` eV/Å² | Bond NEB spring constant used for both optimization stages. |
| `neb_interpolation` | `idpp` | `linear` or `idpp`. |
| `atom_matching` | `auto` | Atom correspondence seed (`auto`, `greedy`, `hungarian`, or `reactant_index`); all modes preserve unchanged A/B bond connectivity. |
| `matching_trials` | `8` | Maximum connectivity-preserving mapping trials used to minimize endpoint displacement. |
| `persist_neb_path` | `false` | Save both bond NEB paths for successful runs; failed NEBs retain them automatically. |

#### Surface coordination during splitting and coupling

OGKMC enumerates A* + B* ⇌ C* in both directions from the same placements.
The ordinary zero-hop search starts by requiring the two fragments to touch
at least one common surface atom. They still cannot occupy the same anchor
clique. This first check can miss a molecule spanning two distinct sites.
For example, O₂ on Pd(100) can bind through two separate Pd pairs. Each O
can retain its own pair as it moves into a fourfold hollow, even though the
two final hollows have no common Pd atom.

Both Pd UMA examples use the following settings.

```yaml
bond:
  bond_max_hops: 0
  include_parent_bridges: true
  prune_by_triple: true
```

With this option, disjoint A and B can also connect through C. Each fragment
must contain at least one complete anchor of C. Every nonempty anchor of C
must be contained in the contact set of a single atom in A or B. This is a
geometric candidate test. Atom mapping, endpoint stability and the reaction
path still need to pass their usual checks.

For each adsorption triple, pruning selects the most compact arrangement
separately for ordinary reactions and for disjoint fragments that preserve
the parent anchors. Several molecular orientations can occupy the selected
sites. Each must touch the same set of substrate atoms as the selected
arrangement **for each endpoint separately**. For example, moving the
atop end of a molecule between vertices of a threefold hollow can change
which bond reaction connects to a diffusion step.

Increasing the hop limit alone can admit a candidate that triple pruning
later discards. The graph size used for pruning does not measure the
barrier. Changing the option changes the reaction inventory and requires
a fresh checkpoint.

#### Gas-fed dissociation

When C has no adsorbed sites and a gas reactant is available, the gas
channel uses the A/B hop limit alone. No adsorbed parent is required.
With `gas_precursor_relax: true`, OGKMC aligns the intact molecule above
the reacting site, lowers it to `gas_precursor_distance` and relaxes it
with the slab and lateral adsorbates fixed. The relaxed precursor becomes
the molecular endpoint of the bond NEB. With `false`, the lifted intact
molecule is used directly. Neither choice guarantees a direct path.

In both cases the KMC energy `energy_c` is the sum of the empty surface
and gas-phase energies. When calculated, the separate precursor energy is
stored as `energy_c_precursor` and `energies_ev.state_c_precursor` for
diagnostics.

#### Gas precursor release checks

In the experimental `connect` workflow a release may pass through the
relaxed precursor and continue away from the slab. The solver tries the
ordinary geometry and contact test first. The additional check is confined
to the original relaxed gas endpoint of a bond channel. It requires a
force-converged release from the surface side, an intact detached molecule
and a sampled crossing of the precursor's minimum molecule–slab distance
within 0.075 Å and the configured minimum prominence in energy (0.025 eV
in the Pd example). From the crossing onward, the contact list must stay
unchanged, the molecule must remain at least that far away, and the
slab/environment displacements and changes in internal distances must
remain within 0.25 Å. The final separation must exceed the greater of
`gas_precursor_distance + 1 Å` and `1.5 × gas_precursor_distance`.
This heuristic treats translation and rotation of a detached molecule
as part of the gas channel. It does not establish a bound molecular
minimum. KMC keeps the original slab plus gas energy reference.

When reconstructing a band, the solver keeps the release through the
first verified crossing. To reach the original precursor it interpolates
the detached molecule's rotation separately from its translation and
internal distortions. This avoids an excursion into vacuum and reduces
bond compression in a Cartesian interpolation. The observer retains the
full measured release. The interpolated poses only initialize the band.

#### Warm starts with lateral interactions

When lateral interactions are enabled, diffusion and bond channels
automatically retain the optimized no-neighbour NEB band as an internal
warm-start asset. Before evaluating an eligible lateral class with a neighbouring
adsorbate, OGKMC runs the corresponding bare calculation if no compatible
band exists, projects that band into the new endpoint layout, and reoptimizes
all images. If the bare calculation fails or its band is incompatible, the
channel uses its configured interpolation. This behavior is automatic and
does not change the output-only `persist_neb_path` setting.

A bare path calculated solely to initialize a different environment needs
only electronic energies and structures. If the active event itself has
no neighbours, its calculation includes the requested thermochemistry.
If an earlier bare path later becomes active, OGKMC computes missing
vibrational corrections once from its saved endpoints and saddle, including
the separate surface and isolated gas references for gas products. If an
older checkpoint lacks the required structures, OGKMC reruns the normal
calculation for that event. With `free_energy.enabled: true`, both endpoints
and the transition state must have free energies before a bond or diffusion
rate can be used. An incomplete result raises a calculator error. The
cache-only Python helpers apply this check when passed enabled
`free_energy_options`.

The source is the final optimized band, including any shortened segment left
by intermediate-minimum refinement. Its slab/reacting-atom displacements from
its own straight path are transferred between the fully relaxed lateral
endpoints. If the new band needs a different image count, these displacements
are resampled with minimum-image interpolation instead of discarding the seed.
Neighbouring adsorbates follow the configured linear or IDPP interpolation;
the relaxed lateral endpoints remain fixed. Transfer requires the same concrete
reaction member and compatible atom ordering, elements, cell, and periodicity.
The full lateral NEB is then optimized normally, including its own intermediate
refinement and CI-NEB stages when enabled.

## `free_energy`

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `true` | Enable vibrational/ideal-gas corrections. |
| `pressure_bar` | `1.0` bar | Default partial pressure for every reactant that omits `partial_pressure_bar`; may be zero. |
| `vibration_displacement` | `0.01` Å | Finite-difference displacement. |
| `vibration_nfree` | `2` | Must be `2` or `4`. |
| `include_ts_vibrations` | `true` | Compute transition-state vibrations. |
| `min_frequency_ev` | `0.0015` eV | Low-frequency floor used by thermochemistry. |
| `symmetry_tolerance` | `0.3` Å | Cartesian tolerance used by pymatgen for molecular point-group and rotational-symmetry inference. |
| `default_spin` | `0.0` | Gas spin fallback. |
| `default_geometry` | `auto` | `auto`, `linear`, `nonlinear`, or `monatomic`. |
| `cache_dir` | `null` | Persistent vibration-cache root; defaults below the run directory. Completed content-addressed displacement calculations are reused after interruption. |

`free_energy.pressure_bar` is a feed-wide fallback despite its placement in the
`free_energy` section, and it applies even when `free_energy.enabled` is false.
Each explicit `reactants[].partial_pressure_bar` takes precedence. Gas-phase
thermochemistry always uses a fixed standard-state pressure of 1 bar; the
resolved partial pressure is applied separately to adsorption rates through
the ideal-gas activity `p / p°`.

Surface thermochemistry displaces the reacting adsorbate and all atoms of the
selected local neighboring molecules together, retaining their intermolecular
Hessian coupling. Catalyst atoms are not displaced. Adsorption/desorption
includes the selected neighbors in the empty endpoint; diffusion and bond
reactions include the same selected neighbors at both endpoints and, when
enabled, the transition state. For a gas-product bond endpoint, the separately
relaxed slab plus local neighbors supplies its harmonic correction and the gas
molecule supplies ideal-gas thermochemistry; the lifted NEB precursor is not
used as an equilibrium gas reference.

`constants.lateral_shells` limits these endpoint/NEB structures and vibrations
just as it limits electronic calculations. With `kmc.lateral_interactions: false`,
only the reacting adsorbates enter the structures and vibrations. Rate refresh
uses local occupancy dependencies to update the affected environments while
retaining site blocking and applicability.

Free energies from the former whole-surface and reactive-only cache policies
are incompatible; matching electronic structures may be reused for local
thermochemistry recalculation.

Free-energy work can dominate runtime. The supplied platinum GPU examples
disable it intentionally for network-debug runs and can be switched on for
production thermochemistry. For multi-atom gas species, OGKMC records the
inferred rotational symmetry number, point group, tolerance, and inference
source in the reactant thermochemistry metadata and run manifest. Rotational
symmetry counts only operations that preserve isotope masses: HD has symmetry
number 1, while H2 and D2 have 2. The reported nonlinear point group describes
the elemental geometry before filtering operations by isotope. Set a
reactant-specific `symmetry_number` only when an explicit override is
scientifically necessary.

Interrupted vibration calculations can reuse completed displacements on retry.
Abandoned empty cache files are removed under the same lock that serializes
calculations sharing a cache, so active displacement writes remain protected.
The Python thermochemistry helpers use `atoms.calc` when `calculator` is omitted.

Thermochemistry records real and imaginary mode energies. Imaginary modes
and real modes below `min_frequency_ev` are omitted from the default
free-energy corrections.

## `checkpoint`

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `true` with a path, otherwise `false` | Enable automatic loading and saving. Explicit `false` disables both. |
| `path` | `null` | File to load and update. With checkpointing enabled, the default is `OUTPUT_DIR/checkpoint.pkl`. |
| `every_n_steps` | `1` | Checkpoint cadence. |

Rerun the same configuration to continue automatically. Keep `output.dir`
and the checkpoint path together with the original output files. An explicit
relative checkpoint path is resolved from the working directory. If the
file is absent, a fresh run requires a clear output location. An unreadable
or incompatible checkpoint stops the run. Use only trusted pickle files.

The remaining event budget is `max(0, kmc.n_steps - checkpoint_step)`.
Increasing the target extends a run. Lowering it below the saved step keeps
all committed events. After reaching the target, reruns reconcile outputs
without loading the calculator or running KMC.

Before resume, OGKMC verifies the checkpoint's scientific configuration.
Legacy checkpoints without a scientific fingerprint cannot resume a bond
network because the saved atom inventories cannot be verified. Such runs
require a fresh output directory and an unused checkpoint path.

For a compatible resume, OGKMC reconciles the event and trajectory files to the
checkpoint. It atomically removes uncommitted trajectory bytes, including an
interrupted final append, and rejects malformed or non-monotonic committed
`kmc_step` metadata. It then
restores the reaction-folder counters, reconstructs the cumulative summary from
`events.jsonl`, and continues with the saved NumPy or Python RNG state, including
the original NumPy bit-generator type. A resume rejected during compatibility
validation leaves the previous run manifest unchanged.
