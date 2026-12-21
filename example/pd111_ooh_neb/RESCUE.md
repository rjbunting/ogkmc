# Recovering stalled climbing images on Pd(111)

See [earlier minimum detection](EARLY.md) for the subsequent shared workflow and its 351-call OO–H result.

**Use `BandSettings.robust()` when consistent force convergence is the priority.**
It met the 0.05 eV/Å target on all 12 matched Pd searches, including the two
previous failures. Ten passed the separate barrier screen. The far-side
OO–H peak required a separate change of local endpoints. The H hop had no
qualifying interior maximum. No KMC rates have been installed.

**Final local candidates after endpoint checks.** The faster [OO–H band](candidates/OO-H.extxyz)
gave **0.5055 eV**. A second endpoint search gave [0.5144 eV](candidates/OO-H-alternate.extxyz).
The [O + O band](candidates/O-O.extxyz) has a forward height of **2.1079 eV**.
The [verification table](flank_results/verified.csv) includes follow-up costs.
The table and figure below refer to the original matched searches.

| Pd(111) case | Previous calls | New calls | Band | Physical peak | Endpoints | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| Far-side OO–H | 280 | 229 | 0.0467 | 0.0481 | 0.0406 | Force and mesh pass, O–H distance flagged |
| O + O, second pair | 231 | 139 | 0.0386 | 0.0333 | 0.0482 | Local forward barrier 2.1079 eV |
| O₂ hop with two higher shoulders | 138 | 129 | 0.0489 | 0.0406 | 0.0471 | Local forward barrier 0.0945 eV |

The three force columns give maximum atomic norms in eV/Å. The band column
uses the projected CI-NEB residual. The peak and endpoints use the physical
force with slab constraints applied. The solver requires all three to pass.
The [matched table](rescue_results/comparison.csv) gives all twelve cases.
The [segment table](rescue_results/segments.csv) adds geometry, peak index
and the local reverse barriers that passed screening.

![Climbing forces and midpoint energies for the two recovered paths](rescue_results/recovery.png)

## Cost and scope

The two failures together took **368 instead of 511 evaluations** (28.0%
fewer). The whole suite used **1,192 instead of 1,233** (3.3% fewer).
The ten formerly force-converged paths went from 722 to 824 evaluations.
Eight paths cost more, one tied and three cost less. OOH reorientation
rose from 52 to 102 calls. The [earlier preset](SPEED.md) remains faster on
many uncomplicated paths. Across the nine accepted in both suites, the
largest change in the local forward barrier was 8.1 meV for OOH motion.

Each paired comparison counts one run per starting band, including
endpoint checks, minimum relaxations, retries and final probes. The cap is
280 model evaluations per search, enforced by the study calculator.
Development trials, geometry preparation and **optional** follow-up checks
are separate. The matched jobs reused exactly the earlier input files from
[fast.json](fast.json) and [unseen.json](unseen.json). These include guided
paths, a previously prepared OOH climbing band and unseeded endpoint pairs.
The far-side input was already guided by [the geometry helper](guide.py).
These are development paths and include repeated chemistry.

All 12 runs use [one manifest](rescue.json) and the same force controls.
The sole restart flag follows the supplied climbing band. The benchmark
uses UMA-S-1p2 with OC20 on CPU, ASE 3.29.0, NumPy 2.4.6, PyTorch 2.8.0
and fairchem-core 2.21.0. Concurrency varied, so the comparison uses
model evaluations. Replaying a snapshot with rounded coordinates can
change the optimizer trajectory.

## Running the workflow

Use mapped ASE endpoints relaxed with one calculator. Keep the cell, atom
order and fixed slab atoms identical. The solver accepts an optional
interior path. No reaction identifier enters the optimizer.

```python
from ogkmc.sites.stability import BandSettings, run_anchored_neb

history = []
[leaf] = run_anchored_neb(
    [reactant, product], calculator, BandSettings.robust(), record=history.append
)
if leaf.status == "converged":
    candidate = leaf.path[leaf.peak]
    local_height = leaf.energies[leaf.peak] - leaf.energies[0]
```

1. Begin with three interior IDPP images for a fresh pair. Keep the supplied
   image count for a seeded path. Use improved tangents, springs of 3 eV/Å²,
   Anderson mixing with α = 20 and a 0.10 Å step cap. Pause images below the
   larger of 0.05 eV/Å and 18% of the largest residual. Recompute every tangent
   and residual on every step. Reuse exact unchanged single points only
   within this search.
2. Check valleys initially, every five steps and before changing stages.
   Independently relax candidate minima to 0.04 eV/Å. Pin the nearest distinct
   accepted minima around the highest interior image. Rebuild only that
   interval and repeat if it splits again. Check a retained peak's force
   and rank before temporarily holding it. This process gives a **local**
   barrier. The highest image can change as the path relaxes.
3. Switch from ordinary to climbing NEB below 0.50 eV/Å with a fresh
   optimizer. Only set `start_climbing=True` for a previously prepared CI
   band. Children go through the ordinary gate. Allow 45 steps per stage,
   one reduced-step retry and one local recovery per segment.
4. When a climb stalls or runs out of steps between one and three times the
   target with an interior peak above both endpoints, evaluate the two
   adjacent midpoints. Use the same 25 meV prominence throughout.
   * **One missed peak.** If one probe exceeds the crest by more than
     25 meV and the opposite probe is no higher than the crest, divide the
     offending interval into thirds. Use three springs of triple stiffness.
   * **Two higher shoulders.** If both are above the crest and at least
     one exceeds it by more than 25 meV, insert both probes. Double each
     subdivided spring and check for a newly exposed valley.
   * **No missed peak.** Freeze the neighbors temporarily. For up to 15
     steps, move the peak along the reflected climbing force with a
     0.08 Å cap. Then fit Anderson steps to the moving image alone with
     α = 15 and a 0.085 Å cap. A 1.15 Å displacement limit bounds this
     exploration. An overtaking image ends the isolated climb.
5. Regate the full selected band at 0.18 eV/Å with fresh history. Use α = 15,
   a maximum step of 0.10 Å and short-bond damping on the inserted mesh.
   A stationary peak can be held while its neighbors settle. Release it if
   it loses rank or exceeds tolerance. Check the full unscaled CI residual,
   physical force, fixed endpoints, spacing, interior maximum and all missing
   midpoint energies before reporting convergence. A detected minimum can
   split the path again. A missed high point or unresolved valley fails.

The [development runs](rescue_trials/jobs.csv) show why placement matters.
One extra image got OO–H to a small force in 223 calls but left a midpoint
33 meV above the peak. One extra image failed on the O₂ hop in 214 calls,
and two on just one side exhausted 280. Distributing them across the two
higher shoulders passed in 129. The development traces predate the final
placement rule. The [comparison script](compare_rescue.py) verifies the
branch taken in every matched run against the final rule.

## Checking the two recovered peaks

The O + O peak has a 1.828 Å O–O separation. Independent relaxations
from the two adjacent midpoints reached the two expected minima within
0.0311 and 0.0218 Å after **42 extra evaluations**.
[O + O checks](rescue_results/flanks/pair20/flanks.json)

The far-side addition selected images **0–4** after independently relaxing
image 4. Its candidate is 0.36365 eV above the original left structure.
The peak O–H distance is 1.955 Å, beyond the existing 1.90 Å screen.
The left and right midpoints lie just 2.8 and 18.4 meV below it.
The left relaxation found a separated O₂ + H pose 1.286 Å away and
0.14465 eV lower. The right relaxation moved away from OOH and remained
at 0.0944 eV/Å after 60 steps. These checks cost **88 extra evaluations**.
[OO–H checks](rescue_results/flanks/ooh_other/flanks.json)

[Rebracketing](rebracket.py) replaces only a distinct, lower,
force-converged downhill endpoint. It leaves the original case intact.
The unsuccessful right relaxation did not replace the accepted OOH minimum.
Restarting the changed segment with the previous nonuniform spring profile
took **17 further evaluations**, including fresh endpoint and image forces
and all midpoint probes. The peak force was 0.0481 eV/Å. The local height
from the new left anchor was 0.50830 eV. The candidate failed the same
assignment screen. Neither height is an accepted OO–H barrier.
The main run plus the midpoint checks and this restart cost 334 calls.

### Rebuilding the local OO–H path

The [route audit](flank_results/routes.csv) counts the shared prefix of
each route once. The earlier 17-call restart was a comparison trial.
A fresh three-interior IDPP band from the changed left anchor gave an
O–H separation of 1.829 Å and passed the screens in 121 evaluations.
Relaxing its two neighboring interiors cost 35 evaluations and found
an OOH orientation 0.717 Å from the previous product. Updating just that
endpoint, keeping the converged band and reevaluating all images took
20 calls. This gave **0.51441 eV forward and 1.04318 eV reverse**.
The band residual was 0.04882 eV/Å, the physical peak force 0.04877
and the largest endpoint force 0.03174. Independent releases of both
neighbors returned within 0.037 and 0.146 Å of their fixed endpoints.
[Final releases](rescue_results/images/updated_product/flanks.json)

The cost of this route was 229 + 88 + 121 + 35 + 20 = **493** model
evaluations, plus 41 for the final confirmation. Only the first 229
are in the 12-case benchmark. The additional calculations were separate
diagnostics and searches. A strict 280-call end-to-end budget would have
left this assignment unresolved.

A second route started from the two neighboring optimized images
instead of interpolated midpoints. Their independent relaxations took 52
calls and found two local endpoints. A fresh band reached 0.04587 eV/Å
in 63 calls. Retaining the old peak instead took 60 and again failed the
distance screen. The new path's neighbor check took 44 calls and found a
different OOH orientation. Replacing that endpoint took another 18.
The [faster band](candidates/OO-H.extxyz) gave 0.50551 eV
from its own left minimum, after **406** evaluations before confirmation.
The final releases took 40 calls and returned within 0.2072 Å and 0.0643 Å
of the two fixed minima, giving **446 calls including checks**. This saves
88 calls versus the midpoint route. The two accepted geometries have slightly
different reference minima. [Faster route checks](rescue_results/images/neighbor_product/flanks.json)

For other reactions, use the fixed policy first. When connectivity matters
or the peak assignment is unclear, relax copies of neighboring images.
Check forces, energy decrease, atom mapping and minimum-image distances.
If a distinct minimum appears, save the old band and test the new bracket.
A fresh interpolation avoids preserving a suspect peak. If the peak
already passes the assignment screen and only a flank changed, a restart
with the saved spring profile can be cheaper. Recheck the new neighbors.
Independently relaxing each side tests the sampled basins. Soft adsorbate
rotations can move by several tenths of an Å for only a few meV. This is
a local diagnostic, not a proof of a unique reaction path.

## Transfer tests

[EMT results](rescue_results/emt_summary.csv) cover 24 relaxed adatom hops
and three sets of 72 displaced bands. The metals are Pd, Pt, Ni, Cu, Ag
and Au, with (111) and (100) facets and either H or a metal adatom.
The original 24 are counted once. Each displacement is 0.25 Å.

| Policy | Force passes | Qualifying peaks | Calls |
|---|---:|---:|---:|
| Conservative reference | 240/240 | 223 | 9,015 |
| Earlier fast preset | 237/240 | 221 | 9,204 |
| Shared recovery | 240/240 | 224 | 8,883 |

The new seed 20261219 gave 72/72 force passes and 71 qualifying peaks in
2,717 calls. Eight local recoveries occurred across the whole EMT set.
EMT exercises numerical behavior. It cannot establish accuracy for other
surface chemistry, and no finite grid guarantees convergence. The mesh
test samples straight-line midpoints. Even a clean profile and small forces
cannot establish saddle order or downhill connectivity. No mode filter was
used to accept or reject a force pass.

## Reproduction

From the project root, run the offline checks without UMA weights.

```sh
export PYTHONPATH="$PWD"
d=example/pd111_ooh_neb
python "$d/audit.py" "$d/rescue_results"
python "$d/compare_rescue.py"
python "$d/plot_rescue.py"
python "$d/audit.py" "$d/rescue_trials"
python "$d/audit.py" "$d/flank_results"
python "$d/compare_flanks.py"
python -m pytest -q tests/test_anchored_neb.py
```

For new runs choose an unused output directory and use a Python
environment with access to the UMA checkpoint. The older reference
tables remain under `speed_results`.

```sh
export PYTHONPATH="$PWD"
d=example/pd111_ooh_neb
out=runs/replay_rescue
python "$d/study.py" --grid "$d/rescue.json" --output "$out" all
python "$d/stress_emt.py" --robust "$out/stress.csv"
python "$d/stress_emt.py" --robust --validate "$out/validation.csv"
python "$d/stress_emt.py" --robust --validate --seed 20261219 "$out/fresh.csv"
python "$d/stress_emt.py" --validate --seed 20261219 "$out/fresh_baselines.csv"
python "$d/audit.py" "$out"
python "$d/compare_rescue.py" "$out"
python "$d/check_flanks.py" "$out/pair20" "$out/ooh_other" --output "$out/flanks"
python "$d/check_flanks.py" "$out/ooh_other" --images --output "$out/images"
python "$d/rebracket.py" "$out/ooh_other" "$out/flanks/ooh_other" "$out/proposed"
python "$d/rebracket.py" "$out/ooh_other" "$out/images/ooh_other" "$out/alternate"
python "$d/study.py" --grid "$d/flanks.json" --output "$out/restarts" all
python "$d/check_flanks.py" --images --output "$out/images" \
    "$out/restarts/cold_flanks" "$out/restarts/neighbor_cold" \
    "$out/restarts/updated_product" "$out/restarts/neighbor_product"
python "$d/compare_flanks.py" --primary "$out" --reruns "$out/restarts"
```

The second study command replays the six archived [restart inputs](flanks.json).
The regenerated candidate structures in `proposed` can differ on other
machines. To run a new proposed band directly, pass the returned path
and `initial_springs` from `propose` to `run_anchored_neb` with
`BandSettings.robust(start_climbing=True)` for a retained climbing mesh.
