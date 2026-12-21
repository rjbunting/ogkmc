# Connecting two minima

Use `connect_minima` when the question is whether the two supplied minima
can be joined by checked local steps. Use the [highest-segment workflow](PEAK.md)
when only the locally dominant barrier is needed. A saddle that relaxes to
a newly found minimum belongs to that new pair. A complete path may contain
several elementary events.

## From the command line

With the project installed and UMA-S-1p2 available locally, run from the
repository root. This example reads two relaxed structures and leaves
the supplied files unchanged. Choose a new directory for each run.

```sh
python example/pd111_ooh_neb/connect.py example/pd111_ooh_neb/inputs/bare_pair.extxyz \
    --adsorbates 100 101 102 --model uma --output runs/oo_h_connection
```

Use `--diffusion` for a site hop, `--seed previous.extxyz` to offer a prior
CI band and `--peak-first` to compare search orders. `--model emt` is for
numerical controls with EMT-supported elements. The command saves
`result.json`, the event history, downhill trajectories, converged links
and any unresolved endpoint pairs. The `verified_pair_*.extxyz` snapshots
are written in discovery order, before searching remaining gaps. They can
seed a later search even if a long job is interrupted. Use the `link_*.extxyz`
files for the final path order. An incomplete or indistinguishable pair
gives exit status 2. The command uses geometric identity. For chemical and
site checks, use the callbacks below.

### Surveying reactions before resolving site moves

For a manual survey add `--defer-site-moves` to the command above, or
pass `defer_site_moves=True` to `connect_minima`. Supply all reacting
adsorbate indices. The original pair and any finer retry still run.
For subsequent pairs the solver looks for a clear change in an internal
bond distance, or an edit reported by the optional `bond_hint` callback.
If neither detects a change, the solver records `defer_site_move` and
saves the pair as a gap. The callback receives `pair=None` for this event
because a deferred pair consumes no search slot.

Use the saved `gap_*.extxyz` pairs as inputs to full searches to resolve
the missing steps. The distance test can miss subtle bond changes.
Even rotations or site hops with nearly equal endpoint energies can have
barriers. Any remaining gap gives `incomplete`, no overall barrier and
exit code 2. This option is for offline bond searches only. The KMC
adapter always requests a full connection.

## Python API

Start with two relaxed ASE structures in the same cell, with the same atom
mapping, PBC, fixed positions and `FixAtoms` mask. Pass a concrete ASE
calculator. The example assumes an existing OGKMC calculator pool and
an adsorbate following the slab in atom order.

```python
from ogkmc.io.calculators import acquire_calculator
from ogkmc.sites.stability import connect_minima

events = []
with acquire_calculator(pool) as calc:
    result = connect_minima(
        initial, final, calc,
        adsorbate_indices=range(n_slab, len(initial)),
        diffusion=is_diffusion,  # True only for a nominal site-to-site move
        seeds=previous_bands,  # an empty list for an endpoint-only search
        record=events.append,
    )

for link, (forward, reverse) in zip(result.segments, result.local_barriers_eV):
    print(link.peak, forward, reverse, link.fmax)

if result.status in {"direct", "via_minima", "downhill"}:
    print(result.status, result.maximum_eV)
else:
    print(result.status, len(result.gaps))
```

A seed is a sequence of aligned ASE images including both endpoints.
The solver compares each orientation, replaces the two endpoints and
remeasures the images. It does no atom permutation or surface alignment.
Use the same potential, electronic state and constraints throughout.
All adsorbate indices must be distinct and mobile.

By default identity means a maximum per-atom minimum-image displacement
of at most 0.25 Å. Supply `same_basin(a, b)` for additional site or bond
identity rules, and `validate(segment)` for application-specific transition
geometry. The callbacks return booleans. Geometry alone cannot distinguish
every chemical state. For contacts near a distance cutoff, compare the
two independently relaxed poses at the same force tolerance. Never broaden
the cutoff to force a match. To inspect trajectories, supply
`save_release(name, side, frames)`. It receives independent snapshots.
A recorded release alone does not certify a link.
The `save_link(pair_number, segment)` callback receives a checked band
immediately after its two endpoint checks.

## Distinguishing downhill diffusion from a missed barrier

Use `diffusion=True` to test an apparent site before NEB. Supply the
indices of the moving adsorbate and keep the initial force tolerance.
The higher site may be a high-symmetry stationary point that loses
energy immediately upon moving laterally. Test 0.010, 0.025 and 0.050 Å
toward the destination, with an energy drop greater than 0.000001 eV at
each sample and outward force larger than the starting projection.
Continue on physical forces with a 0.030 Å step cap, energy backtracking
and a tighter check if a shallow site satisfies the usual stopping test
before leaving its original neighborhood. The drift is unrestrained
except for the original slab constraints.

Only a descent that reaches the requested lower basin within the pose,
identity, force and energy tests can give `downhill`. The trace in
`result.downhill.path` runs from the higher input to the lower basin.
`from_index` is 0 for the supplied initial structure or 1 for the final
one. No saddle is implied. The result describes finite samples on this
potential and cannot exclude arbitrarily small intervening barriers.

If a different nearer minimum is found, the solver retains the descent
and searches the remaining interval. Read **all** entries in
`result.local_barriers_eV`. A positive local barrier can lie completely
below the original starting energy, giving a path maximum of zero relative
to that start. With unresolved gaps the maximum is withheld. A rejected
probe, a step limit or a site name can never supply a zero barrier.

## Search and checks

The default optimizes a band first. For comparisons, `peak_first=True`
tries the local peak search on a perpendicularly relaxed interpolation
before that band. This can save work on simple rotations. It can also
lead to an unrelated local pair. The same link checks apply in either
order. Use `record` to inspect the actual sequence of attempts.

1. Check the endpoint forces. Try a compatible earlier band if supplied.
   Otherwise start an IDPP band with at least three interior images and
   increase the count for long displacements. The spring constant is
   3 eV/Å². Use Anderson mixing and ordinary NEB before climbing. Clear
   adsorbate bond changes enable bond damping and require two consecutive
   checks at or below 0.30 eV/Å with the same highest image. The ordinary
   handoff otherwise uses 0.50 eV/Å.
   If climbing stretches a previously resolved interval beyond the gap
   limit, the bond workflow can bisect it once, double each half's spring
   constant and repeat ordinary relaxation before climbing. This repair
   requires the largest gap to be no more than twice the limit.
2. Follow the highest segment through any resolved valley. On a bond
   change, retain the band with the smallest maximum force in each stage.
   After 12 steps without improvement, use its highest image for a local
   correction. This can also rescue an ordinary band that never started
   climbing. The `handoff` record gives the reason, stage and force.
   When a climb ends with a stationary peak and unfinished neighbors, discard the
   mixing history and relax the flanks. The peak can move again if its
   physical or reflected force fails. A step allowance never certifies
   convergence or endpoint instability.
   During climbing, an active-image Anderson fit can lose its history
   when the set of moving images changes frequently. If this happens at
   least four times in eight updates and the best force improves by at most
   20% between the two parts of the window, `stable_fit` switches to fitting
   the full band. Converged neighbors can still pause.
3. Try both signs of the local tangent. If one starts uphill, try shorter
   displacements and refine the peak using a local force-response matrix
   with Bofill updates. For a bond change, measure the force response of
   up to six reacting atoms, prioritizing motion along the band tangent.
   After a split, retry the interval between the newly relaxed minima
   around the peak. Further attempts use the highest image of that
   interval's interpolation, with and without perpendicular relaxation.
   Limit the displacement of a chemical saddle search by the largest
   atomic displacement between its anchors, with a floor of the pose
   tolerance. The image spacing limit applies to the band. A single-image result
   still needs a climbing band rebuilt from its two descent trajectories.
4. Treat extra negative curvature as a suggestion for a transverse
   probe. It cannot reject a peak by itself. If the estimated second
   curvature is below −0.25 eV/Å², remeasure up to four directions
   with central differences at ±0.02 Å. A second curvature below
   −0.5 eV/Å² triggers a short transverse test at the ordinary release
   scale, starting at 0.09 Å. Split only if both signs lower the
   measured energy by more than the configured prominence and a
   release settles in a distinct lower minimum. Otherwise continue
   checking both sides of the original peak. The prominence does
   not set a minimum height for the requested barrier. This is a
   force-based acceptance test, with no guarantee of saddle order.
   The archived runs on this page used the earlier curvature veto.
5. For each accepted link, require an interior maximum strictly above
   both of its local minima, including after a band rebuild. A direct
   KMC event also checks the original reaction energies before applying
   any rate floor. Require forces on the climbing band and physical
   peak at or below 0.05 eV/Å. Limit the image gap to 1.15 Å and check
   midpoints for missed peaks or valleys at 0.025 eV prominence.
   Both downhill trajectories must start below the peak and settle under
   physical forces to 0.01 eV/Å or tighter. A separate local displacement
   test checks each anchor for a resolved escape. The checks sample finite
   directions and image spacings. If a spacing or midpoint check fails
   during reconstruction, resample the affected side of the same downhill
   trace once and repeat the climbing and midpoint checks. If only the
   flanks miss the force threshold by a factor of up to three at the step
   limit, the solver can continue on the same mesh for one more stage
   with all flank images moving together. Stop after 24 steps without
   improvement or at the stage limit. The peak must stay stationary.
6. When the downhill endpoints change, keep the verified local band and
   search only the missing intervals. If a later pair of descents returns
   to both ends of an already verified link in either direction, record
   `repeated_link` and try the next method on the open interval. The
   default limits are 56 optimizer steps per stage, 220 downhill steps
   per release and thirteen pair searches including the original pair.
   If the first unseeded bond search finds no link, `refine_original`
   spends one remaining pair slot on two more interior images with the
   same endpoints. This retry starts with a full band even in peak-first
   mode. It does not run after a geometry veto or an endpoint escape.
   The default budget covers six binary splits without this retry. Increase
   `max_links` for longer chains. Each attempt can require many model calls.
   When the spectral descent switches to L-BFGS, that optimizer can use
   the remaining release budget, including any backtracking.

### When a rebuilt band develops a deeper minimum

During a refit the solver checks for a prominent valley below the endpoint
on the same side of the peak by more than the configured prominence.
With valley checks and splitting enabled, `refit_valley` interrupts that
refit. If an original bond search has already relaxed to an intermediate
whose internal bonds differ clearly from both inputs, `rebracket_releases`
starts a fresh band between the two independently reached basins. The
central interval runs first, followed by the missing outer intervals.
Each new search draws from the same pair budget. Returned links stay in
reaction order.

Otherwise the solver can recheck the interrupted band once per pair,
relaxing candidate valleys before splitting around the highest image.
Each new saddle requires its own climbing band and two downhill checks.
The interrupted refit supplies no barrier.

### Changes in molecular connectivity

The bond change between mapped endpoints guides the optimizer. Molecular
bonds remain free throughout the band search and both downhill relaxations.
For example, a release from an OH + OH coupling search may transfer H and
reach H₂O + O. A distinct relaxed minimum can anchor a local band even when
its molecular connectivity differs from both inputs. The solver checks the
local barrier against those minima and searches the remaining gaps within
the pair budget. KMC can classify a completed chain through the intermediate.
Only a verified direct connection can supply the original elementary rate.

### Comparing endpoints at the same force tolerance

The supplied minima can pass the band force test while a soft coordinate
is still moving. When a downhill release misses the 0.25 Å pose tolerance,
the solver can check this on a copy of the original input. This comparison
requires a converged chemical climbing band with the exact input endpoints
and an explicit `same_basin` predicate that distinguishes those endpoints.
Both releases must retain the identities of their respective inputs.

Relax each mismatched, loosely converged input under its own forces to the
release threshold. Each accepted step must lower the energy and preserve
the input identity. The step cap is 0.06 Å or one quarter of the pose
tolerance, whichever is smaller. At the default thresholds, require the
independently relaxed copy and the release to agree within 0.25 Å and
0.0025 eV. All mismatches must pass together. The original band, its energy
references and both endpoint escape tests remain in place.

The `endpoint_descent` event records the costs and agreement. The
`save_release` callback receives the extra traces with an `_endpoint`
suffix. A failed comparison leaves the ordinary search for intermediate
minima available. This check samples a descent and cannot establish the
absence of very small barriers between samples.

### Shallow releases

For a side within 0.025 eV of the saddle, the default workflow can try
physical L-BFGS descent early on a copy. The displaced image must be
within 0.50 Å of its proposed endpoint at the default tolerances and
its maximum force must lie between the release target and 0.18 eV/Å.
The trial uses backtracking, a 0.06 Å step cap and at most 32 steps
or half of the release budget. It must lose energy, converge, and match
the proposed basin in geometry, identity and energy. Otherwise the
solver resumes the ordinary descent from the original displacement
with the remaining budget. The `nearby` record reports these trials.
The endpoint exerts no force on a release.

## Reading the result

| Status | Interpretation |
|---|---|
| `direct` | A single checked band joins the input pair. |
| `via_minima` | The ordered bands and any terminal descent join the pair through new minima. |
| `downhill` | The higher input relaxes into the requested lower basin with no sampled rise. |
| `incomplete` | At least one gap remains. Keep the checked segments for reuse and inspect `gaps`. |
| `indistinguishable` | The supplied identity test cannot resolve two minima. |

Only complete connections have a `maximum_eV`. It is the highest sampled
energy along the returned path, including either endpoint, minus the
requested starting energy. A failed release or a finite search with
gaps cannot prove that no route exists.

This experimental API never writes to a KMC catalog. A chain requires
separate state identities, local forward and reverse barriers, and rate
validation before use in a kinetic model. Keep the original channel
unresolved if its supplied endpoints change.

## Method background

The [original climbing-image paper](https://theory.cm.utexas.edu/henkelman/pubs/henkelman00_9901.pdf)
explains the projected force and the handoff after ordinary relaxation.
The [ORCA NEB manual](https://www.faccts.de/docs/orca/6.1/manual/contents/structurereactivity/neb.html)
discusses extra images for long paths and hidden features between samples.
The [Q-Chem reaction path guide](https://manual.q-chem.com/6.4/Ch9.S7.SS1.html)
describes the two-direction connectivity check. These numerical releases
use physical force descent and do not compute a mass-weighted IRC.
The [Pt(111) hydrogen study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10938496/)
illustrates how an atop site can itself be a minimum. The trigger values
and recovery policy here are experimental OGKMC settings.
