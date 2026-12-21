# O₂* + H* → OOH* on Pd(111)

For a mapped pair of relaxed structures, see [Connecting two minima](CONNECTIONS.md).
It covers stalled climbs, strong extra downhill directions and paths with multiple steps.

### Comparing band optimizers and image counts

The [optimizer grid](optimizers.json) starts every search with the two
relaxed endpoints in `bare_pair.extxyz`. Run from the repository root
with the local UMA weights and a fresh output directory.

```sh
python example/pd111_ooh_neb/study.py --grid example/pd111_ooh_neb/optimizers.json --list
python example/pd111_ooh_neb/study.py --grid example/pd111_ooh_neb/optimizers.json \
    --output runs/oo_h_optimizer_comparison cold_optimizer-anderson_images-3 \
    cold_optimizer-anderson_images-5 damped_optimizer-spectral_images-3
```

Use `all` for every combination. The count is the number of **interior**
images. Three gives five frames including both endpoints. Only use
two-frame inputs when sweeping this count, since a supplied band already
defines its mesh. The test fixes the endpoints and disables retries and
splitting so that all methods are measured on the same event. It retains
the physical peak, force, gap and midpoint checks. Reaching the 135-call
comparison budget is inconclusive. Use the full anchored workflow for
discovery, recovery and reassignment of minima.

#### Choosing a starting mesh

Use three interior images as a minimum and allow the spacing rule to add
more on longer paths. In a CPU comparison using UMA-S-1p2 on OC20,
Anderson mixing with the same IDPP start, 3 eV/Å² springs and 0.50 eV/Å
climbing switch gave the following results. Each band passed the
0.05 eV/Å test, including the physical peak force, and the midpoint
check. The calls here include the band and midpoint checks only.

| Path | 3 interior images | 5 interior images | Barrier difference |
|---|---:|---:|---:|
| OO–H coupling | 88 calls | 133 calls | 1.30 meV |
| O₂ diffusion (D13) | 45 calls | 75 calls | 1.35 meV |

For OO–H, bond-damped adaptive steepest descent took 80 calls but
184 worker seconds, against 178 seconds for Anderson. It also missed
the comparison budget on D13. Three images with Anderson gave 24/24
numerical passes on a separate EMT surface-hop screen in 577 calls.
Five images took 905. Keep the gap guard, independent endpoint
relaxations and local mesh refinement for difficult paths. Neither
fixed count consistently recovered the harder O + O reference barriers
from endpoints alone.

#### Checking the minima on both sides

The [anchored configuration](../../docs/configuration.md#optimization)
can use `downhill_optimizer: spectral` independently of the band optimizer.
On five previously corrected local paths (four distinct endpoint pairs)
this reduced the cost of the ten releases from 772 FIRE calls to 388,
and from 1,712 to 853 cumulative worker seconds. Both methods reached
the intended minima at 0.01 eV/Å within 0.25 Å and rejected a separate
wrong-anchor control. This timing covers only the final releases on
the same saved peaks. It excludes finding the peaks and any new minima.
Check borderline contact changes against independently relaxed endpoints
at the same force tolerance. With OO–H, tightening the product from
0.0475 eV/Å changed a Pd–O contact also seen in all four product releases.

### Workflow studies

**For faster downhill checks**, see the [comparison and timing measurements](DOWNHILL.md).
The [curvature reuse grid](reuse.json) keeps separate relaxation histories
on each side of the selected peak. The [independent alternative](efficient.json)
starts with empty histories on every release.

**For earlier minimum detection**, use [the adaptive workflow](EARLY.md).
The [12 matched searches](early_results/comparison.csv) include the cost
of rechecking any newly selected local endpoints. The [earlier recovery
study](RESCUE.md) explains the CI switch and local image refinement. The earlier
[fast preset](SPEED.md) costs less on many simpler paths.

**For the highest barrier search**, see [the matched reruns and CI timing
study](PEAK.md). The experimental solver now defaults to `scope="highest"`.
The original experiments below use `scope="all"` for complete pathways.

This experiment separates H addition from motion of adsorbed OOH. The input
can contain more than one barrier. A successful coupling segment alone cannot
certify the complete path to the specified product or supply every KMC rate.

The calculations use UMA-S-1p2 with the OC20 task, a periodic 5×5 four-layer
Pd slab and 50 fixed bottom-layer atoms. For OOH the last three atoms are the reacting
O, O and H. A label such as “clean” means there are no additional spectators.
All energies are potential energies in eV. No free-energy, spin-crossing,
solvent, tunneling or DFT corrections are included.

![Convergence, detection of intermediate OOH poses and coupling profiles](results/convergence.png)

## Force-converged clean-surface path

**Update from the [highest-segment study](PEAK.md#curvature-and-connectivity)**.
The first OOH motion below has two negative curvatures in the adsorbate
subspace. Its 0.2401 eV value is a numerical NEB estimate. Exclude this
step from rate calculations. The O₂ + H coupling has a separate check.

![Energy along the four segments with barriers from each local minimum](results/clean.png)

[Open the 17-frame trajectory](results/clean.extxyz) to inspect the
four force-converged segments from the original reactant to the original
product. Each minimum occurs once. Frames 0, 4, 8, 12 and 16 are the
fixed minima. The columns below use each segment's own endpoints.

| Step | Source | Forward (eV) | Reverse (eV) | Maximum NEB / physical peak force (eV/Å) |
|---|---|---:|---:|---:|
| O₂* + H* → OOH* | mix_bare / AL | 0.6554 | 0.7410 | 0.0442 / 0.0260 |
| OOH motion 1 | motion_peak / A | 0.2401 | 0.2364 | 0.0483 / 0.0499 |
| OOH motion 2 | dense_motion / A_1_ | 0.0342 | 0.0656 | 0.0478 / 0.0461 |
| OOH motion 3 | dense_motion / A_2_ | 0.0147 | 0.0101 | 0.0386 / 0.0380 |

The four contributing runs, including the coarse seed donor, cost **749
evaluations** in total. This includes work on failed branches of those
runs. It excludes creation of the original archive, independent optimizer
screens, unused retries and downhill checks. The full path was assembled
after several attempts. [The chain audit](results/chains.csv) checks the
original endpoints, atom order, frozen atoms and the coordinates and
energies at each join. Force convergence alone does not prove each
rearrangement is a separate elementary event.

## Which settings worked?

Compare these *fresh IDPP* searches at identical local endpoints. They use
three interior images, the improved tangent, the same final tolerance and
the same per-image cache. The switch force, spring in the H-neighbor case
and step limit differ, so these are comparisons of complete settings.

| Spectators | Job | Optimizer | k (eV/Å²) | Evaluations | Forward (eV) | Band / peak force (eV/Å) |
|---|---|---|---:|---:|---:|---:|
| None | cold | L-BFGS | 3 | 136 | 0.6549 | 0.0339 / 0.0152 |
| None | mix_cold | Anderson | 3 | 85 | 0.6576 | 0.0444 / 0.0413 |
| H | lb2 | L-BFGS | 2 | 134 | 0.6390 | 0.0393 / 0.0256 |
| H | mix_lat | Anderson | 3 | 66 | 0.6424 | 0.0416 / 0.0464 |

The two Anderson runs used **37.5% and 50.7% fewer model evaluations**
than the respective successful L-BFGS runs. These savings apply to these
local bands. Each call counts one actual ASE calculator evaluation and includes
endpoint checks, valley checks and failed attempts within that job. Loading
the model, preparing seeds and subsequent checks are separate. Concurrent
CPU jobs make elapsed times unsuitable for a speed comparison.

The 2×2 initial screen varied FIRE / L-BFGS and k = 2 / 5 with the H neighbor.
At 35 evaluations the ordinary forces were 1.048 / 1.046 and 0.250 / 0.208
eV/Å respectively. FIRE with the Pd example's more conservative time step
gave 1.459. The FIRE screens were capped at 15 steps. Their cost and force
describe early progress only. L-BFGS with k = 5 looked best early but later
violated the spacing guard during climbing. Rank by completed, checked
segments before comparing cost. The archive used more images and a different
refinement policy. It is not a controlled timing baseline.

The no-spectator guided coupling from `mix_bare/AL` gave 0.6554 eV.
Inserting one midpoint in every interval of that band and of `lb2/A` gave
seven interior images in `dense_bare` and `dense_lat`. Both passed, retaining
the old peaks within 0.001 eV. The restart includes the previous saddle and
can hold a low-force image in place. The independent IDPP trials above are
a stronger test of seed sensitivity.

## What the force criterion misses

With the *original* clean endpoints, the guided `auto` trial fixed one OOH
minimum and converged both pieces after one restart in 221 evaluations.
It found a 0.6554 eV coupling peak and a 0.2416 eV OOH rearrangement peak
referenced to different local minima. The latter just passed at 0.04997
eV/Å. The unseeded five-image `direct` search spent 537 calls without
meeting the same tolerance. These initializations have different costs.
The archived seed was available before this experiment.

The `repair` restart stalled at 0.0542 eV/Å. Inserting midpoints in
`dense_motion` exposed *two* candidate wells on this rearrangement. The
last two pieces passed at 0.0342 and 0.0147 eV. The first remained above
tolerance until the peak from the coarse run was transferred into the
failed branch. This last restart took 76 calls, passed at 0.0499 eV/Å
and found no further prominent valleys in its midpoint check. A 0.025 eV
prominence check can itself miss a barrier of 0.015 eV.

With O₂ and H spectators, `heldout` located the coupling peak at 0.7544 eV
in 107 calls including the first pin. A second pin appeared ten climbing
steps into the OOH rearrangement. The last motion passed, but its reverse
barrier is only 0.0067 eV. The middle motion missed tolerance. Smaller
L-BFGS steps on the failed motions (`motion_lb`, `heldout_lb`) triggered
the gap limit in both cases. [Restart bookkeeping](results/chains.csv)
counts failed work and checks that reassembled paths retain both endpoints.

### Connectivity check on the clean coupling

[check_peak.py](check_peak.py) finite-differences forces at ±0.01 Å along
all nine Cartesian coordinates of O, O and H and diagonalizes the symmetric
part. The clean `mix_bare/AL` peak has one negative curvature (−5.52 eV/Å²)
in this subspace. Both 0.18 Å displacements along that mode lower the energy.
All mobile atoms are free to relax after the displacement.

- The fast L-BFGS descent reached a different O₂ pose on one side and
  failed to settle on the other. It also failed the analogous two-sided
  check for `heldout`. These attempts are retained in [the checks](results/checks/lbfgs).
- Damped FIRE with downhill checking returned to within 0.100 Å of the
  clean reactant. It formed OOH on the other side but initially missed
  the reference by 0.346 Å. Independent relaxation of both OOH poses
  to 0.01 eV/Å reduced their separation to 0.020 Å and the energy
  difference to 0.000010 eV. The [raw FIRE check](results/checks/fire/mix_bare_AL/check.json)
  retains the original mismatch. The [tighter comparison](results/checks/clean_product/check.json)
  documents its resolution.

This supports the local clean coupling. It leaves slab modes outside the
curvature calculation, is sensitive to the downhill optimizer, and cannot
establish a global minimum-energy pathway. These are candidate potential
barriers, with no automatic insertion into the KMC network.

## How the search works

Use [the implementation](../../ogkmc/sites/stability/anchored.py) through the
experimental API. It leaves the normal single-event KMC pathway separate.

```python
from ase.io import read
from ogkmc.sites.stability import BandSettings, run_anchored_neb

path = read("example/pd111_ooh_neb/inputs/bare_seed.extxyz", ":")
settings = BandSettings(scope="all", steps=35, retry=True, verify_mesh=True)
segments = run_anchored_neb(path, calculator, settings)
for part in segments:
    print(part.label, part.status, part.fmax)
```

1. Supply two relaxed endpoints with matching atom indices, fixed coordinates
   and cell. Extra frames seed the initial band. Without them the solver uses
   minimum-image IDPP interpolation. It recalculates both endpoint forces and
   rejects mobile-atom forces above 0.05 eV/Å.
2. Inspect the starting profile, every five moves and each stage exit. For
   each valley of at least 0.025 eV prominence, run a separate L-BFGS relaxation
   to 0.04 eV/Å, keeping the slab constraints. Repeat checks on a geometry
   within 0.10 Å are suppressed. A candidate must converge, have no energy
   increase above 0.001 eV and differ by more than 0.25 Å from **every**
   known minimum. The metric is the largest ordered atomic displacement
   with periodic minimum images. The search allows 16 checks and six pins.
3. Fix all accepted minima before resampling. Solve every adjacent pair in
   order, retaining both original endpoints. Each shared minimum has identical
   coordinates and energy on both sides. A label such as `ARL` follows the
   right branch and then its left branch. Multiple simultaneous splits get
   numbered children. Only a failed branch needs more work.
4. Start each short segment with three interior images. The recommended
   initial settings here use Anderson mixing with k = 3 eV/Å², inverse scale
   1/20, a 0.10 Å displacement cap and a switch to climbing at 0.35 eV/Å.
   The solver fits up to 12 changes in the NEB force residual and resets
   history when the climbing image changes. It holds images below 70% of
   the final tolerance for one step, rechecking all forces after each move.
   The per-image cache reuses raw forces at unchanged coordinates.
5. With `retry=True`, save the best band before restarting once on a large
   force increase, 12 steps with no improvement, a spacing violation or
   the step limit. A gap over 1.15 Å triggers denser redistribution.
   A stalled climbing band gets midpoints by default. This preserves all
   previous images and exposes hidden valleys before the next move. The
   `auto` and `direct` comparison jobs explicitly use the earlier
   same-density retry for stalls.
6. With `verify_mesh=True`, evaluate the midpoints of all intervals after
   force convergence, reusing the converged frames. This costs four calls
   for a three-image band. Relax and split any new prominent valleys.
   Reject an unresolved valley or a newly exposed higher peak.
   `tighten_nearby=True` adds a further check for provisional minima
   between one and two pose tolerances apart and within the prominence
   energy window. Relax both copies at 0.01 eV/Å or tighter, suppress
   duplicates and retain the original fixed reference. This last option
   was added after the transfer trials and is disabled by default.
7. Require the maximum NEB force and the maximum physical atomic force at
   the climbing image to pass 0.05 eV/Å. Require an interior peak above both
   endpoints by more than 0.001 eV and no unresolved prominent valley.
   [audit.py](audit.py) reconstructs the ASE forces from saved energy/force
   snapshots. It checks the slab, continuity, original endpoints, segment
   count, O–O retention and O–H geometry. Its CSV barrier columns are blank
   for failed segments. Raw trace energy differences are diagnostic only.

## Settings grid and transfer checks

[The numerical grid](results/ranking.csv) contains 576 searches. Each
configuration sees the same 24 EMT hops, from self-adatoms and H on the
(111) and (100) facets of Pd, Pt, Ni, Cu, Ag and Au. A 4×4 three-layer slab
has two frozen layers. Endpoints relax first to 0.015 eV/Å. The grid
crosses Anderson / L-BFGS, k = 2 / 3 / 5, switch = 0.20 / 0.35, and
three / five interior images. All cases passed for every configuration,
without splits or retries. Three images, Anderson and switch 0.35 tied at
600 calls for k = 2 and k = 3. The best five-image setting took 960 calls.
These are simple hops and test optimizer behavior only. They say little
about bond making or the accuracy of EMT.

Choose settings by full-path pass count first, then total calls including
failures, then upper-tail costs. Preserve the same final force threshold
and chemistry checks across configurations. Repeat with new reactions
before adopting any change in production. [transfer.json](transfer.json)
fixes a common test policy on five archived Pd(111) pairs with no archived
path as input. [rechecks.json](rechecks.json) contains follow-up diagnostics
which are scored separately. A run that exhausts the evaluation budget
cannot count as a successful path, even if earlier branches passed.

**Two of the five new UMA cases passed the whole-path checks** at the
280-evaluation cap. The five consumed 681 evaluations in all. Keep this
score separate from the EMT grid and the previously examined OOH classes.

| Original Pd(111) endpoints | Calls | Pins | Outcome |
|---|---:|---:|---|
| H hop with H neighbor | 42 | 0 | Passed force, peak 0.0083 eV below reactant. Rejected. |
| O₂ hop with H neighbor | 33 | 0 | Passed, 0.0243 eV forward. |
| O₂ hop without neighbors | 70 | 0 | Passed, 0.5760 eV forward. |
| O + O coupling | 256 | 2 | Coupling passed at 1.8155 eV and last motion at 0.0278 eV. Middle reverse peak only 0.0003 eV. Rejected as a complete chain. |
| Alternative O₂ + H geometry | 280 | 2 | Two gap recoveries. Budget exhausted before a complete path. |

The H case illustrates a limit to numerical convergence. Tightening both
endpoints to 0.01 eV/Å cost 16 calls. Five images and a 0.015 eV/Å force
target took 134 more calls, reaching 0.0145 eV/Å with a peak still
0.0008 eV below the reactant. This does not establish a positive activation
barrier. The 0.001 eV peak threshold is a numerical guard, not an estimate
of physical accuracy.

In the O + O trial the first 95 evaluations *appeared* sufficient until
four new midpoints exposed a valley. Relaxing it took four more calls and
revealed a pose 1.107 Å from the nearest known minimum. A second pin
appeared during the new coupling search. Treat estimates from distant
endpoints cautiously. For example the archive reported 0.128 eV for the
clean O₂ hop but replaced its product by a pose 0.802 Å away. Those are
different endpoint pairs. [Reference values and shifts](transfer_archive.json)
include the archive's separate raw and rate-adjusted barriers.

For new cases, start with three images per short segment and turn on the
midpoint check. A gap, multiple peaks or disagreement across initial paths
is a reason to revisit the geometry. A missing peak warrants tighter
endpoint relaxation and a check of the two basins. Avoid increasing every
band's step limit or accepting a barrier solely because an optimizer reports
convergence. The current workflow is a screening tool. It does not yet
establish all elementary connections in a general reaction network.

The additional oxygen-hop check used five linear images. The initial
force was 100 eV/Å and the band was still unconverged after 180 calls.
The two intermediate O₂ geometries from the O + O trial remained
0.931 Å apart [after tighter relaxation](results/checks/oo_pins/check.json).
Distinct relaxed poses can still have an unresolved barrier.

## Reproduce or extend

Run from the repository root with the project installed, or add the root to
`PYTHONPATH`. Auditing needs NumPy, SciPy and ASE. Plotting also needs Matplotlib.
Fresh model calculations need FAIR-Chem and authorized access to UMA-S-1p2.
The saved CPU runs used ASE 3.29.0, NumPy 2.4.6, torch 2.8.0 and fairchem-core
2.21.0. Each process used one torch thread. Small numerical differences can
change optimizer histories. All geometries required for the recorded jobs
are included.

```bash
export PYTHONPATH="$PWD"
study=example/pd111_ooh_neb
python "$study/audit.py" "$study/results"
MPLBACKEND=Agg python "$study/plot.py" "$study/results"
python "$study/study.py" --list
python "$study/study.py" mix_cold mix_lat --output runs/ooh_local
python "$study/audit.py" runs/ooh_local
python "$study/study.py" mix_bare heldout --output runs/ooh_full
python "$study/check_peak.py" runs/ooh_full/mix_bare/AL.extxyz runs/ooh_full/heldout/AL.extxyz
python "$study/check_peak.py" --optimizer fire --output runs/fire_check runs/ooh_full/mix_bare/AL.extxyz
python "$study/compare_minima.py" runs/ooh_full/mix_bare/AL.extxyz runs/fire_check/mix_bare_AL/right.extxyz runs/tight
python "$study/study.py" --grid "$study/transfer.json" all --output runs/transfer
python "$study/audit.py" runs/transfer
python "$study/transfer_emt.py" --grid runs/emt_grid.csv
python "$study/rank_grid.py" runs/emt_grid.csv runs/ranking.csv
```

`study.py all` runs every named job serially. Use an unused output directory.
For a new grid, supply `--grid file.json --list` to preview the Cartesian
product, then `--grid file.json all --output runs/ooh_sweep`. For example,

```json
{
  "local": {
    "input": "bare_pair",
    "settings": {"optimizer": "anderson", "steps": 40},
    "vary": {"spring": [2, 3, 5], "images": [3, 5], "switch_force": [0.2, 0.4]}
  }
}
```

Use a two-frame input when varying the initial image count. A supplied path
determines that count itself. Screen ordinary progress at equal model calls,
then continue promising cases through climbing, preferably with a second
seed and a denser mesh. Keep the final tolerance fixed. A cheaper loose
solution does not qualify. The proposed 12-point example is a template.
The initial OOH trials are in [grid.json](grid.json), with [job costs](results/jobs.csv)
and [audited segments](results/segments.csv).

## Input provenance

The structures come from the `bond_iso30` classes in the November 4 Pd(111)
H₂ oxidation archive, `pd111h2-3/runs/h2_oxidation_pd111_uma`. The small
[archive extract](archive.json) records reference energies, refinement
triggers and the failure. Stored endpoints avoid regenerating a different
slab. Archive-only metadata and old calculated results were removed.

- `bare_full` contains the original clean reactant and product. `bare_pair`
  ends at the archived local OOH minimum. `bare_seed` contains a resampled
  archived coupling path and an IDPP continuation to the original product.
- `bond_iso30_lat1_local` contains the archived refined endpoints with one H
  spectator. `drift` is a four-image band after 20 ordinary L-BFGS steps
  on this pair. A transient valley relaxed to a distinct reactant pose,
  but both subsequent L-BFGS branches exceeded the gap limit.
- `heldout` transfers the clean seed's displacements using OGKMC's
  `project_neb_path` to the original endpoints with O₂ and H spectators.
  The archived search had exhausted ten refinements and failed its final
  1,000-step stage. This case was selected because it failed.
- `bare_restart` is the failed OOH-motion portion of `mix_bare`.
  `dense_motion`, `dense_lat` and `dense_bare` were generated by midpoint
  insertion. The saved inputs make each run independently repeatable.


The OOH trials were iterative. Earlier traces recorded the projected force
only. Later ones also tested the physical peak force during optimization.
The offline audit recomputes both for every saved leaf and uses the same
acceptance rules. Files inside job directories are compressed ASE extended
XYZ snapshots with energies and forces. Reruns produce uncompressed files.
Each job records its effective settings at the time of calculation. Old
records omit flags introduced later. The original and final comparison
poses of the shallow OOH well stayed 0.356 Å apart after tightening, with
an energy difference of 0.0019 eV ([check](results/checks/small_well/check.json)).
That small separation in energy makes the state assignment provisional.

### Reuse only the peak of a related band

The follow-up `motion_peak` takes the first OOH motion from `dense_motion`
and replaces its peak guess with the converged coarse `auto` peak. The
`h_tight` pair uses [the re-relaxed H endpoints](results/checks/h_tight/check.json).
`oxygen_mesh` uses linear interpolation instead of IDPP on the original
clean O₂ endpoints. These attempts are excluded from the frozen five-case
score. The 280-call cap is a benchmark budget, not a recommended global limit.


The code below reproduces the stored `motion_peak` input from the
completed jobs. Check that the donor represents the same chemical event,
atom mapping and spectators. The helper uses the closest interior image,
rejects a match to an endpoint or a displacement over 0.5 Å, and leaves
both ends unchanged. The new band recalculates all model outputs.

```python
from ase.io import read
from ogkmc.sites.stability import BandSettings, run_anchored_neb, seed_neb_peak

root = "example/pd111_ooh_neb/results/"
branch = read(root + "dense_motion/A_0_.extxyz.gz", ":")
donor_peak = read(root + "auto/AR.extxyz.gz", 1)
restart = seed_neb_peak(branch, donor_peak)
settings = BandSettings(scope="all", start_climbing=True, alpha=40, maxstep=0.04,
                        steps=36, verify_mesh=True)
segments = run_anchored_neb(restart, calculator, settings)
```
