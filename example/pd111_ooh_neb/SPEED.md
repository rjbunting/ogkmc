# Reaching 0.05 eV/Å on Pd(111)

The [fast preset](fast.json) reached the force target in **9 of 10** matched
searches and used **864 model evaluations**. The previous highest-segment
method reached it in 8 and used 1,075. That saves 211 evaluations (19.6%).
Median cost fell from 77.5 to 67. Eight cases got cheaper, one was slower
and one exhausted its budget in both runs. Seven of the earlier local
barriers passed the geometry and peak checks, compared with eight now.

Across development, transfer and recovery, the [full ledger](speed_results/trials.csv)
contains **57 Pd jobs and 7,953 model evaluations**. The ten-case figures
compare one run per case, excluding the cost of selecting the settings.
The separate EMT grid and robustness checks used 1,512 runs.

![Work per case and force histories on the two largest improvements](speed_results/speed.png)

## Which improvement survives a fair comparison?

The large saving on OOH motion includes replacing a failed run. The previous
successful repair used 75 calls on this same starting path. Substituting
that repair gives a stronger reference of **989 calls and 9 force passes**.
The fast preset saves **12.6%** against that reference at the same pass count.
On the four originally successful O₂ + H coupling paths alone it saves
50 of 305 calls (16.4%). The rejected H hop is included in all ten-case totals.

| Matched starting path | Prior calls | Fast calls | Highest final force¹ | Local result |
|---|---:|---:|---:|---|
| Guided O₂ + H | 47 | 42 | 0.0446 | 0.6556 eV |
| Clean local O₂ + H | 85 | 77 | 0.0475 | 0.6564 eV |
| O₂ + H with H | 66 | 56 | 0.0450 | 0.6422 eV |
| O₂ + H with O₂ and H | 107 | 80 | 0.0493 | 0.7574 eV |
| OOH motion, 0–4 | 161 | 52 | 0.0493 | 0.2440 eV |
| O + O | 184 | 112 | 0.0493 | 1.8196 eV |
| O₂ hop | 70 | 66 | 0.0477 | 0.5778 eV |
| O₂ hop with H | 33 | 31 | 0.0492 | 0.0247 eV |
| H hop with H | 42 | 68 | 0.0498 | Peak below reactant |
| Far-side O₂ + H | 280 | 280 | — | Budget exhausted |

¹ Maximum of the largest atomic CI-NEB residual on the band, the actual
constrained peak force and both endpoint forces, in eV/Å. Each is checked
separately. [Matched data](speed_results/comparison.csv) include the three
values reconstructed from saved single points. A force pass still needs a
peak more than 1 meV above both endpoints and other path checks to supply a
local barrier estimate. The H hop peaked 9.3 meV below its reactant.
The largest shift among the seven previously accepted estimates was
4.14 meV. Minima identified independently can move slightly between runs.
The values describe the selected local segments. They do not certify a
first-order saddle, establish connectivity to both original endpoints
or update KMC rates.

## Using the solver

Run this from the repository root with two mapped, relaxed ASE structures,
or supply a longer band. Use one calculator for a single potential with
the same atom ordering, cell and fixed atoms throughout.

```python
from example.pd111_ooh_neb.guide import prepare
from ogkmc.sites.stability import run_anchored_neb

path, options = prepare([reactant, product])
history = []
[leaf] = run_anchored_neb(path, calculator, options, record=history.append)
print(leaf.label, leaf.status, leaf.fmax)
if leaf.status == "converged":
    print(leaf.energies[leaf.peak] - leaf.energies[0])
```

The example helper selects controls from O/H geometry. For other reaction
classes choose `BandSettings.fast()` or `BandSettings.fast(stiff_bonds=True)`
directly. These are opt-in settings. The 280-call ceiling belongs to the
study calculator. The solver itself bounds optimizer steps and valley checks.

1. Keep supplied interior images. For endpoints only, use three IDPP
   interiors. When one O–H bond forms or breaks on intact O₂ and the lateral
   directions differ by more than 120°, [the guide](guide.py) first brings
   H to the near side and rotates the product around the O–O axis. It uses
   the first two cell vectors for the surface plane. Only starting guesses
   are adjusted. No bond restraints act during optimization.
2. Run ordinary NEB with Anderson mixing and springs of 3 eV/Å². Recheck
   valleys initially, every five steps and before each handoff. Follow the
   [highest-segment selection](PEAK.md) recursively. Relax each candidate
   independently to 0.04 eV/Å. Pin the nearest accepted minimum on each
   side, discard the other intervals and resample the segment with three
   interiors. Hold an already stationary, still-highest peak when it is
   within 0.5 Å of a resampled interior. Release it if it ceases to qualify.
3. Use the controls below. The short-bond correction damps relative stretches
   along short light-atom contacts. It uses a small dense linear solve intended
   for adsorbates on metal slabs. The final residual is always unscaled.
   The ordinary-to-climbing switch starts a fresh optimizer. The supplied
   OOH climbing restart is explicit. Newly selected children go through the
   ordinary gate even after that restart.
4. Pause an image below the larger of 0.05 eV/Å and the chosen fraction of
   the current worst residual. Recompute all tangents and residuals after
   each step. An image can reactivate. Reuse raw single points on unchanged
   poses within the run, including the start of valley relaxations. External
   energies and forces are discarded at entry.
5. Allow 45 steps per stage and one retry per segment. Keep the best band,
   reduce the step, and refine on a stretched or stalled climbing band.
   Probe all missing midpoints after convergence. A newly exposed valley can
   trigger another split. A missed higher peak or unresolved valley fails
   screening. The midpoint check is a resolution diagnostic.

| Fast controls | Anderson α | Step limit (Å) | Switch (eV/Å) | Pause fraction | Bond correction |
|---|---:|---:|---:|---:|---|
| O–H present at either endpoint within 1.20 Å | 9 | 0.085 | 0.35 | 0.32 | On |
| Other tested cases | 20 | 0.10 | 0.70 | 0.18 | Off |

## What the other trials showed

Pausing images at 40% of the worst residual saved calls on simpler hops but
left clean coupling at 0.105 eV/Å after 104 calls. Bond damping with a smaller
step and 32% cutoff brought the same case to 0.0463 eV/Å in 73 calls plus
four midpoint probes. The guided OOH motion needed 49 calls without the
probes. The matched run reused the retained peak and added four probes,
for a total of 52. It retained the parent peak while changing the neighbors.

On O + O, four midpoint evaluations exposed a well after the first apparent
solution. The solver retained 0–6 and then 0–3. Reusing the stationary peak
and allowing an earlier switch reduced the total from 184 to 112 calls.
Adding more images by default would spend calls on every step. Earlier
[image-insertion trials](PEAK.md) and the current five-interior far-side
trial support using extra images selectively.

### Transfer across starting paths

The [EMT screen](speed_results/emt.csv) tested 18 settings on 24 hops
(Pd, Pt, Ni, Cu, Ag and Au, (111) and (100), with H or a metal adatom).
All 432 runs converged. The cheapest clean grid point used 562 calls for
24 hops. That clean grid alone could not discriminate reliability.

We repeated the comparison with three deterministic random perturbations
of each path. Each internal adatom was moved 0.25 Å from its linearly
interpolated position. The same displacements were used for every policy.
The [second grid](speed_results/emt_summary.csv) varied the switch, pause
fraction and number of consecutive qualifying steps with the same peak.
All controls kept the force criterion fixed.

| EMT policy | 24 clean, calls | 72 displaced, calls | Force passes on displaced | Positive peaks on displaced |
|---|---:|---:|---:|---:|
| Reference, switch 0.35 | 600 | 2,881 | 72 | 65 |
| Fast, switch 0.70 | 578 | 3,024 | 71 | 64 |
| Fast with two consecutive qualifying steps | 587 | 2,840 | 72 | 65 |

The two-step rule improved the worst perturbed cost from 113 to 88 calls
in that grid. I then locked those three choices and repeated the comparison
using [72 fresh displacements](speed_results/validation.csv) on the same
24 systems. The two-step result did not carry over.

| New displacements | Force passes | Calls | Most expensive path |
|---|---:|---:|---:|
| Reference | 72/72 | 2,809 | 100 |
| Fast | 71/72 | 2,831 | 110 |
| Fast with two qualifying steps | 70/72 | 2,862 | 131 |

For a supplied hop band with no O–H bonds, `prepare` therefore keeps the
reference switch at 0.35 and pauses images below 0.035 eV/Å, without a
relative threshold. This applies to ordinary starts. Endpoint-only starts
and explicit CI restarts keep the fast controls in the table. None of the
ten matched cases change. The two-step gate remains available via
`dataclasses.replace(options, climb_hold=2)`. All 1,512 EMT runs are
retained, including failed attempts and duplicate settings across grids.
These are numerical tests on simpler potentials. They are evidence about
optimizer behavior, with no implication for the accuracy of peroxide barriers.

## Trials outside the ten-case comparison

The [additional Pd cases](unseen.json) were chosen after fixing the fast
controls. They use O₂ diffusion class 12 and O + O class 20, both without
spectators, from the same archive. The initial-state files failed the
endpoint screen at 0.301 and 0.904 eV/Å. I used the archived relaxed pair
from `neb_refinement_initial` and `neb_refinement_final` instead and
recomputed both endpoint forces. These tests concern the relaxed local
pairs. The rejected endpoints never entered NEB.

The extra O₂ hop passed at 0.0949 eV after 138 evaluations, including a
denser retry. The two-check switch took 158 calls. The additional O + O
path stalled. Its first attempt reached 0.0657 eV/Å in 61 calls. A denser
retry finished above threshold after 231 calls in total. This result is a
reason to retain an explicit failure state and avoid guarantees on new chemistry.

The [pilot runs](speed.json) include altered springs, earlier climbing,
bond damping, five interiors, lateral bends and near-side precursors.
The [hold tests](hold.json) require two qualifying ordinary steps for
six paths. Both versions met the force target on five of these six
paths. The two-check version used 739 calls versus 646 for one check.
The [restarts](recovery.json) compare fitting only moving
images with L-BFGS. The run ledger records restart work separately in
`calls` and accounts for parent work in `including_parent`. The latter
must never be added to a separately counted parent. None of these trials
are silently substituted for a failure in the fixed comparison.

### Why the far-side pair is still difficult

The two input minima differ by a 3.58 Å H displacement. The ordinary
three-interior seed reached an O–O separation of about 1.78 Å. The
near-side guide reduced the initial maximum gap from 1.07 to 0.71 Å and
found a product-side minimum at image 4. The climbing step then stretched
the band again. Globally doubling the resolution on recovery used the
remaining budget. The matched run ended at 0.118 eV/Å.

For the [alternative initial paths](guide.py), `approach_variant` starts
from the saved near-side guide. The bends displaced H laterally by up to
0.60 or 0.85 Å. The precursor tests put H 2.3 or 3.9 Å along the projected
O–O axis from the lower O, keeping its original height. They use the
Pd example's atom ordering. The 3.9 Å guide exposed two new minima.
Relaxing and fixing both cost 46 calls including the parent band. The
selected 5–9 interval reached 0.0658 eV/Å by call 280. The closest
approach with a restart from `settle_ooh_other` was **0.0607 eV/Å**
at combined call 258. This was transient. A failed search supplies no
accepted barrier.

The [template experiment](template.py) shifts a clean OO–H path by the
surface lattice vector that best matches both H sites. The first 100
Pd atoms are matched by minimum-image displacement and the spectator is
interpolated separately. Directly correcting the clean product coordinates
compressed O–H to 0.46 Å and produced a spurious peak at image 8. The
rejected control is retained in `transfer_ooh_other`. Its current
replacement rotates the OOH frame and interpolates its two internal
vectors. The final five intervals keep O–H between 0.984 and 0.986 Å.

With two or four entry intervals, the highest initial image was on the
reactant side. The two searches selected 0–2 and 0–4 respectively.
The selected endpoint still has separated O₂ and H. Both trials
stopped above tolerance, after 221 and 183 calls. Even a converged result
on that branch would describe reactant motion. The O–H addition would remain unresolved. This is a limitation of selection by the highest
sampled energy on an unrelaxed path. More than one path can connect the
same original endpoints, and the ordering of peaks may change on relaxation.

## Reproducing the experiments

The [ten-case manifest](fast.json) maps each case to its original entry in
[peak.json](peak.json). The first four coupling cases, OOH motion and the
five transfers retain the original mapped endpoints. The guided clean and
crowded inputs include prior geometry work, and the OOH motion is a restart.
Only the far-side case changes its initial path. The ten are development
cases, including the one historically named `heldout`. They are not ten
independent new reactions.

The CPU runs used UMA-S-1p2 with OC20, ASE 3.29.0, NumPy 2.4.6,
PyTorch 2.8.0 and fairchem-core 2.21.0. Each job has a settings file,
a JSONL trace and compressed extended XYZ snapshots of completed bands
and accepted minima. The results include evaluations for endpoints,
minimum searches, retries and probes, including failed attempts. Model
loading, preparation of archived inputs and IDPP initialization are
outside the count. CPU concurrency varied. Use the evaluation counts
instead of comparing elapsed times.

Run the audit from the repository root with the OGKMC dependencies.
The audit requires no UMA weights. It verifies that the preset reproduces
the starting geometries and effective settings, reconstructs forces
with ASE and checks the selected brackets against the stored minima.

```sh
export PYTHONPATH="$PWD"
study=example/pd111_ooh_neb
python "$study/audit.py" "$study/speed_results"
python "$study/compare_speed.py"
python "$study/plot_speed.py"
python -m pytest -q tests/test_anchored_neb.py
```

For fresh calculations use a new output directory and a Python environment
with access to the UMA checkpoint. Each manifest is separate so the ten
matched reruns can be repeated without rerunning the entire search.

```sh
export PYTHONPATH="$PWD"
study=example/pd111_ooh_neb
out=runs/pd111_replay
python "$study/study.py" --grid "$study/fast.json" --output "$out" all
python "$study/audit.py" "$out"
```

To repeat the remaining trial groups and the EMT screens in the same
output directory, continue with the following commands. Recovery trials
start from the distributed, recorded intermediate bands. Their budgets
are reduced by the parent cost. The strict comparison expects those
exact parent bands and may reject a replay that took a different path.

```sh
for group in speed unseen hold recovery
do
    python "$study/study.py" --grid "$study/$group.json" --output "$out" all
done
python "$study/speed_emt.py" "$out/emt.csv"
python "$study/stress_emt.py" "$out/stress.csv"
python "$study/stress_emt.py" --grid "$out/stress_grid.csv"
python "$study/stress_emt.py" --validate "$out/validation.csv"
python "$study/audit.py" "$out"
python "$study/compare_speed.py" "$out"
```
