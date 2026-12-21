# Highest-segment NEB on Pd(111)

The target is the local saddle on the part of the band containing the highest
sampled interior image. On ten matched UMA runs, solving just that part saved
**610 of 1,685 model evaluations (36.2%)**. All seven previously converged
target segments still passed. Restricting the search by itself did not rescue
a failed target.

**A force pass can still be the wrong saddle.** Retaining the peak on
the 0–4 OOH motion brought the force below threshold in 75 evaluations.
Independent finite differences found two negative curvatures. Keep its
0.24405 eV estimate out of the rate network.

![Pd(111) peak selection, cost and climbing-image convergence](peak_results/peak.png)

## What changed

1. Start from two relaxed, atom-mapped minima or a guided path. Re-evaluate
   the endpoint forces with the same model. Check the initial energy profile,
   every five optimizer steps and before accepting a stage.
2. Find the highest interior image. Look outwards to the nearest valley on
   each side with at least 0.025 eV prominence. Relax a copy without springs.
   A new endpoint must converge to 0.04 eV/Å, differ from existing anchors by
   more than 0.25 Å in the largest minimum-image atomic displacement, and
   increase in energy by at most 0.001 eV. If a candidate is rejected, check
   farther out. Stop checking that side once a minimum is accepted.
3. Fix the relaxed minima, using an original endpoint on a side with no new
   minimum. Resample along the retained path and discard the old optimizer
   history. Repeat if another minimum is found. Each `P` in a label denotes
   one selection. For O + O, a midpoint check exposed the first valley.
   The search retained 0–6 and then 0–3 on the new band. Its leaf is `APP`.
   Indices always refer to the current parent, including inserted midpoints.
4. Run ordinary NEB before climbing on a new segment. The switch uses the
   largest atomic NEB force. `climb_hold` requires consecutive qualifying
   evaluations with the same highest image. A peak change or force excursion
   resets the count. A CI restart on a previously prepared seed is explicit.
5. With `refine_peak=True`, insert one minimum-image midpoint on each side of
   the selected peak after the first ordinary stage. Keep the existing
   calculations and double the spring constants on the four half intervals
   to maintain the same initial tension. Rebuild the optimizer and require
   the ordinary switch criterion again. Insertion is limited to once per
   segment. A guarded retry on a changed mesh must also pass ordinary NEB.
6. Require the CI residual, the actual constrained force on the peak and the
   endpoint forces to pass 0.05 eV/Å. Reject a remaining prominent valley, a
   gap over 1.15 Å or a peak less than or equal to 0.001 eV above the higher
   endpoint. An optional final midpoint probe can reveal a new minimum or a
   missed higher peak. This diagnostic is cheaper than optimizing every
   midpoint. It does not establish convergence with image density.

### Matched comparison

Each row uses the same initial geometry and inherited settings as its
[original trial](README.md). The comparison includes repeated evaluations,
independent minimum relaxations, midpoint checks, retries and failed jobs.
The new 280-call cap was reached only on the alternative O₂ + H pair, which
had the same cap originally. Concurrency varied between CPU jobs, so these
counts measure work. Seed construction, model loading and subsequent
saddle validation are separate.

| Initial geometry | All segments | Highest only | Forward barrier or outcome |
|---|---:|---:|---|
| Guided clean O₂ + H | 221 | 47 | 0.6554 eV |
| Guided O₂ + H with O₂ and H neighbors | 368 | 107 | 0.7544 eV |
| OOH motion, panel B of the original study | 264 | 161 | Step limit |
| O + O | 256 | 184 | 1.8155 eV |
| Alternative O₂ + H pair | 280 | 280 | Evaluation limit |
| Clean O₂ + H, local IDPP | 85 | 85 | 0.6577 eV |
| O₂ + H with H neighbor, local IDPP | 66 | 66 | 0.6424 eV |
| O₂ hop with H neighbor | 33 | 33 | 0.0243 eV |
| Clean O₂ hop | 70 | 70 | 0.5760 eV |
| H hop with H neighbor | 42 | 42 | No positive peak |
| **Total** | **1,685** | **1,075** | **7 of 10 local targets passed** |

The five splitting paths used **779 versus 1,389 evaluations** (43.9% less).
The five unsplit paths used 296 in either mode. In the original searches,
five complete paths passed and seven local targets passed. After selecting
one segment, seven local targets passed. The other branches remain untested
on the new runs. The maximum absolute change between matched passing
barriers was 0.0000054 eV. This is numerical repeatability on the same model.

In the original Figure 2b case the parent peak was **image 2**. Relaxing
image 4 took 23 calls. Treating this geometry as the right endpoint removed
the need to relax image 6 (25 calls) or optimize the other two motions (78
calls). The 0–4 optimization still consumed 129 calls after the 32-call
initial selection. This is why reducing scope alone did not improve its
convergence.

### Reaching force tolerance on 0–4

The initial image 2 had a physical force of 0.04934 eV/Å. Uniform
re-spacing after fixing image 4 moved the nearest child image 0.187 Å
away from this pose. Its physical force was then 0.940 eV/Å. With
`keep_stationary_peak=True`, the algorithm can restore a parent peak
within the physical force tolerance if the nearest slot is interior
and within 0.5 Å. It re-evaluates this
geometry. If another image becomes higher or the physical force exceeds
the final tolerance, the special treatment ends.

During ordinary relaxation the restored image is held. Anderson mixing
excludes its spring residual from the fit. In CI the image is free to move
if its reflected force exceeds tolerance. No force limit is relaxed. The
two exploratory `keep_*` runs in the archive predate this correction. They
restored coordinates after each move while leaving the artificial spring
force in the fit. They are preserved as development records and excluded
from the current grid.

The [retained-peak run](peak_results/retain_soft_dense_motion/trace.jsonl)
used three interior images, Anderson α = 40, maximum step 0.04 Å, two
checks at 0.20 eV/Å and a final midpoint probe. It used the supplied
dense parent as a CI restart, then started the selected child in ordinary
NEB. It used **75 calls** including 32 to find the bracket, 19 through
the switch, 20 in CI and four final probes. The final NEB, physical peak
and largest endpoint forces were 0.04661, 0.04934 and 0.02955 eV/Å.
The largest gap was 0.644 Å. The midpoint probe found no new valley.
The [five-frame band](peak_results/retain_soft_dense_motion/AP.extxyz.gz)
has forward and reverse barriers of **0.24405 and 0.24033 eV**.

The earlier [separately reseeded calculation](results/motion_peak/A.extxyz.gz)
had identical local endpoints. Its peak was 0.081 Å away at most across
all atoms, with a forward barrier 0.00394 eV lower. The 75-call run
starts from an already prepared dense OOH band. This measures a local
repair, excluding the cost of obtaining the original guided path.

### Curvature and connectivity

See the [force-convergence follow-up](FORCES.md) for mass-weighted
frequencies and tighter local searches. The negative curvatures below
describe the saved geometries. The saddle order at a fully stationary
point remains unresolved.

The nine OOH Cartesian coordinates were displaced one at a time, with
the slab held fixed for the force differences. At ±0.01 Å the symmetrized
force-derivative calculation gave −2.385 and −0.200 eV/Å². At
[±0.02 Å](peak_results/checks/transverse/curvature.json) it gave −2.390
and −0.198 eV/Å². The absolute overlaps with the chord across the peak
in this subspace were 0.802 and 0.010. The second instability is almost
perpendicular to that chord. Two negative directions already in this
subspace are strong evidence against accepting a first-order saddle.
Finding only one would still leave possible instabilities involving Pd.
The [original 0.2401 eV motion peak](peak_results/checks/previous_motion/curvature.json)
also had two negative curvatures at ±0.01 Å (−2.338 and −0.176 eV/Å²).
The small difference between the two barrier estimates does not resolve
this failure.

Moving ±0.20 Å in Cartesian coordinates along the second eigenvector
increased the energy by 0.017 and 0.026 eV. These finite displacements
stretch bonds. For the two follow-up CI trials, we displaced the peak
±0.30 Å and restored both bond lengths in the initial pose only. All mobile
coordinates then relaxed. This OOH-specific diagnostic applies to an
intact adsorbate undergoing reorientation. It would suppress the desired
initial deformation if applied blindly to an O–H formation step.

The [two restarts](mode_results/segments.csv) used the same 0–4 endpoints.
The trial along the projected force failed after 97 calls. The opposite
trial passed the NEB checks in 95 calls at 0.24186 eV. Its [curvature
check](mode_results/checks/against/curvature.json) still gave two negative
directions (−1.979 and −0.319 eV/Å²). Neither result validates 0–4.

With a 0.18 Å displacement along the most negative mode of the 75-call
candidate, [damped downhill FIRE](peak_results/checks/retain_soft_dense_motion_AP/check.json)
landed within 0.212 Å of the starting minimum. On the other side the
relaxation stopped 0.960 Å from the intended product and 0.039 eV above
it. It was only 0.213 Å from the intermediate image immediately following
the peak on the final band. These tests used a 0.25 Å matching tolerance.

Independent tighter relaxations of the intended product and the downhill
pose changed the interpretation. After [reaching 0.01 eV/Å](peak_results/checks/right_continue/check.json)
the maximum displacement was 0.493 Å and the energies differed by only
0.000131 eV. At [0.003 eV/Å](peak_results/checks/right_final/check.json)
the displacement was **0.082 Å** and the difference was 0.000062 eV.
Both forces passed. The two poses match under these tighter checks.
The original descent mismatch stays in the raw record. The extra negative
curvature still rules out accepting that saddle estimate.
As a separate endpoint test, [a fresh IDPP band](mode_results/motion_downhill/trace.jsonl)
from the original OOH reactant to the 0.01 eV/Å downhill pose exhausted
140 evaluations. This run did not yield a replacement barrier.

The optional `tighten_nearby=True` check now repeats relaxation at
0.003 eV/Å for candidates that remain between one and two pose tolerances
apart and within 0.001 eV after the initial close-pose check. Both checks
operate on copies. An unconverged check cannot produce an accepted pin.
The full 0.960 Å discrepancy above required separate downhill validation
because it started outside the close-pose window. This optional change
was regression-tested after the grid and was off in the ten matched runs.

## CI timing and image placement

The ordinary NEB residual excludes the physical force along the tangent.
For clean local coupling the final ordinary force was 0.321 eV/Å and the
first CI force was 1.731 eV/Å on the same geometry. Requiring the same peak
twice at 0.20 eV/Å lowered that first CI force to 1.430 eV/Å. The next
step reached 1.851 eV/Å. The cost rose from 85 to 120 model calls.

Across four O₂ + H cases, the original switch used 305 evaluations and
the delayed switch used 358. Both passed all four. Earlier climbing took
more work in just one case, the local H-neighbor pair. For OOH motion the
largest climbing force dropped from 1.402 to 0.446 eV/Å on delaying CI,
but both three-image calculations exhausted their step allowance.

| Trial | Original switch | Delayed CI | Delayed CI plus two images |
|---|---:|---:|---:|
| Guided clean O₂ + H | 47 | 63 | 106 |
| Guided O₂ + H with neighbors | 107 | 113 | 210 |
| Local clean O₂ + H | 85 | 120 | 176 |
| Local O₂ + H with H neighbor | 66 | 62 | 101 |
| **Four coupling searches** | **305** | **358** | **593** |
| OOH motion, 0–4, all unresolved | 161 | 182 | 280 |

The original switch was 0.40 eV/Å on guided couplings, 0.35 on local
couplings and 0.50 on the OOH motion child. The two delayed columns use
0.20 eV/Å and two consecutive checks. All twelve coupling searches passed.
These trials combine the switch threshold and hold length. The separate
EMT sweep below varies them independently. Extra images shortened the
clean local climbing stage from 26 to 13 moves, but the ordinary stages
took 27 moves instead of 15 and the larger band cost more per move.
Starting the alternative O₂ + H case with five IDPP images and two checks
at 0.35 eV/Å also exhausted its 280-call allowance.

For a new short segment, start with **three interior images, Anderson
α = 20, a 0.10 Å step cap, k = 3 eV/Å², a single 0.35 eV/Å switch check
and a final midpoint probe**. If the peak moves between images or the
first climbing steps destabilize the band, retry with a stricter switch
and smaller steps. Reserve two extra images for a resolution problem.
Use the actual peak force and both downhill destinations when deciding
whether to accept a saddle. A repeatedly failing band calls for checking
the endpoints and starting geometry before spending a larger budget.

## Independent numerical check

The [EMT grid](peak_results/emt.csv) tests 24 adatom hops across Pd, Pt,
Ni, Cu, Ag and Au with (111) and (100) facets. At each surface a metal
adatom and H move between relaxed sites. All **192 runs** passed the force
and midpoint checks, with no pins. The result tests the numerical machinery
on smooth paths. EMT hopping results cannot validate UMA reaction chemistry.

| Switch (eV/Å) | Consecutive checks | Three interior images | Add two around peak |
|---:|---:|---:|---:|
| 0.35 | 1 | 600 | 880 |
| 0.35 | 2 | 606 | 916 |
| 0.20 | 1 | 623 | 930 |
| 0.20 | 2 | 595 | 856 |

Numbers are total evaluations across 24 cases. The five-call improvement
from 600 to 595 is too small to support a universal switch setting.

## Using the solver

```python
from ase.io import read
from ogkmc.sites.stability import BandSettings, run_anchored_neb

path = read("example/pd111_ooh_neb/inputs/bare_seed.extxyz", ":")
settings = BandSettings(
    scope="highest", images=3, spring=3.0, optimizer="anderson",
    switch_force=0.35, climb_hold=1, fmax=0.05,
    verify_mesh=True, retry=True, steps=35,
)
trace = []
[leaf] = run_anchored_neb(path, calculator, settings, record=trace.append)
if leaf.status == "converged":
    local_barrier = leaf.energies[leaf.peak] - leaf.energies[0]
    print(leaf.label, local_barrier)
```

Use the actual relaxed endpoints in `leaf.path` to identify the reaction.
The snippet is a starting policy for a new case. Reproduce individual
experiments with the named settings below. The opt-in solver leaves the
production KMC rate calculation separate.

A high-energy strained image on an early band can move below a discarded
peak. A coarse mesh can miss a narrower feature. The trace records the
largest omitted interior energy at each split. `coarse_margin_eV` in the
comparison is the final absolute saddle energy minus the largest of those
omitted samples. A small or negative margin warrants a closer look, and a
positive value cannot certify the ordering of unrefined saddles. Use
`scope="all"` to resolve every connection needed for a kinetic network.
A low residual alone does not prove a first-order saddle or its downhill
connectivity. The [earlier clean coupling check](README.md#connectivity-check-on-the-clean-coupling)
covers only the indicated local case. The values here are potential-energy
barriers from UMA-S-1p2 with OC20, without a DFT or free-energy correction.

## Reproduction and audit

The [grid](peak.json) points to the supplied geometries. Each completed
job retains the settings, force history, bracket choices, accepted pins
and final or failed bands. The [comparison](peak_results/comparison.csv)
uses the [original calculations](results/jobs.csv) as its baseline.
The [audit](audit.py) rebuilds CI forces offline from the saved energies,
forces and spring constants, checks atom order and fixed Pd atoms, and
reconstructs the endpoints from each selected parent and its relaxed pins.
An evaluation-limit stop gives no accepted energy.

From the repository root, with the environment described in the
[original study](README.md#reproduce-or-extend), run the following commands.
Use a new output directory for fresh calculations. Only the last command
requires the UMA model.

```bash
export PYTHONPATH="$PWD"
d=example/pd111_ooh_neb
python "$d/audit.py" "$d/peak_results"
python "$d/compare_peak.py" "$d/peak_results"
MPLBACKEND=Agg python "$d/plot_peak.py"
python "$d/transfer_emt.py" runs/peak_emt.csv --peak-grid
python "$d/study.py" --grid "$d/peak.json" --list
python "$d/study.py" --grid "$d/peak.json" --output runs/peak_repeat all
```

To reproduce the extra OOH diagnostics with the same model, start from
the archived local band. The displaced inputs for `release.py` are already
saved. The script's `--prepare` option can regenerate them from the archived
0.02 Å eigenvector in a copy with the corresponding input removed.

```bash
export PYTHONPATH="$PWD"
d=example/pd111_ooh_neb
out=runs/peak_validation
band="$d/peak_results/retain_soft_dense_motion/AP.extxyz.gz"
python "$d/check_peak.py" "$band" --output "$out" --optimizer fire
python "$d/transverse.py" "$band" "$out/transverse"
python "$d/transverse.py" "$d/results/motion_peak/A.extxyz.gz" "$out/previous_motion" --step .01
python "$d/compare_minima.py" "$band" "$out/retain_soft_dense_motion_AP/right.extxyz" "$out/right_tight"
python "$d/compare_minima.py" "$out/right_tight/reference.extxyz" "$out/right_tight/probe.extxyz" "$out/right_continue"
python "$d/compare_minima.py" "$out/right_continue/reference.extxyz" "$out/right_continue/probe.extxyz" "$out/right_strict" --fmax 0.003
python "$d/compare_minima.py" "$out/right_strict/reference.extxyz" "$out/right_strict/probe.extxyz" "$out/right_final" --fmax 0.003
python "$d/release.py" along --output "$out/restarts"
python "$d/release.py" against --output "$out/restarts"
python "$d/study.py" --grid "$d/downhill.json" --output "$out/restarts" motion_downhill
python "$d/audit.py" "$out/restarts"
```

The rechecks are additional work. Across the 26 archived peak trials,
including failures and the two developmental runs, the solver used
3,524 UMA evaluations. This is the cost of the parameter study before
the independent validation and alternative endpoint trials. The 36.2%
saving at the top uses only the ten matched reruns.
