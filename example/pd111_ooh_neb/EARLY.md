# Detecting new minima earlier on Pd(111)

Use `BandSettings.adaptive()` with mapped, relaxed endpoints and the same
calculator throughout. It refines one local segment containing the highest
sampled interior image. The [comparison](early_results/comparison.csv)
includes retries, relaxed minima, midpoint probes and downhill checks. The
[saved bands](early_results/segments.csv) report forces in eV/Å and heights
relative to the **final local minima**.

**The far-side OO–H search fell from 446 to 351 evaluations, a 21.3% saving.**
All 12 Pd(111) runs met the 0.05 eV/Å force target and 11 passed the
separate barrier screen. The H-hop control still has no qualifying
interior maximum. The other eleven searches used exactly the same
evaluation counts. The total fell from 1,409 to 1,314 (6.7%).
The O + O searches took 118 and 139 calls.

![When the lower basin appears and how the cost changes](early_results/timing.png)

The first 116 calls located a useful region for two downhill releases.
Those cost 47 calls, fixing both new minima at 163. The fresh band and
mesh check took 92 more calls. The next pair of releases took 33 and
both displaced the candidate endpoints beyond tolerance. Reusing the
peak and spring profile cost 15 calls to regain CI convergence plus
four midpoint probes. The final releases took 44. They returned to
within 0.024 Å and 0.126 Å of the selected left and right endpoints.

| Verified [OO–H band](candidates/OO-H-adaptive.extxyz) | Result |
|---|---:|
| Rebuilt CI-NEB residual from single points | 0.04349 eV/Å |
| Physical force on peak | 0.04847 eV/Å |
| Largest endpoint force | 0.03644 eV/Å |
| O–H distance at peak | 1.842 Å |
| Local forward / reverse height | 0.50475 / 1.02959 eV |

The forward height is 0.75 meV lower than the [previous verified
route](flank_results/verified.csv). The reactant shifted by 0.129 Å and
the product by 0.278 Å relative to those earlier fixed poses. The latter
exceeds the 0.25 Å matching tolerance. The new peak differs by 0.125 Å.
All three [pose differences](early_trials/poses.csv) are within 0.25 Å
of the earlier 534-call alternative. A distance threshold is only a
geometric screen, especially for soft OOH rotations.

A separate paired diagnostic tightened each product to 0.01 eV/Å.
It took 65 extra calls for the old product (56 plus a 9-call restart)
and 46 for the new one. The [tightened products](early_trials/products/continued/comparison.json)
differ by 0.110 Å and 0.80 meV. Their forces were 0.00934 and 0.00907
eV/Å. This supports a common soft product basin. The diagnostic used
111 calls in addition to the matched comparison. It did not change
either saved band or any reported barrier.

The earlier 229-call force search needed three external pairs of releases
and two additional NEB runs to reach 446 calls. Here all those checks are
inside the same procedure. The paired totals apply this extra verification
to the difficult OO–H route only. The separate optional O + O endpoint
study is excluded on both sides. The 11 unchanged runs finished below their
original 280-call ceiling. The complete OO–H search was allowed 446 total,
so a hard cap of 280 would still stop it during endpoint verification.
The [rerun grid](early.json) gives every case the same 446-call ceiling.
The [audit](compare_early.py) checks the archived limits, trigger conditions
and identical settings. The directional check and uphill retry were added
during these runs. The Pd traces exclude those branches by their entry
spacing and downhill energies. The synthetic runs exercised them directly.

## Selection and stopping rules

```python
from ogkmc.sites.stability import BandSettings, run_anchored_neb

events = []
[leaf] = run_anchored_neb(
    [reactant, product], calculator, BandSettings.adaptive(), record=events.append
)
if leaf.status == "converged":
    local_reactant, local_product = leaf.path[0], leaf.path[-1]
    peak = leaf.path[leaf.peak]
    forward = leaf.energies[leaf.peak] - leaf.energies[0]
```

1. Start with the [robust controls](RESCUE.md). Use three interior IDPP
   images for a new pair or supply a mapped guide. Inspect sampled valleys
   first, every five steps and at stage changes. Quench copies of the nearest
   candidates on each side. Keep only the segment enclosing the highest image.
   Enter CI below 0.50 eV/Å with a fresh optimizer. The one supplied CI restart
   in this set retains its restart flag.
2. A sparse band can miss an entire basin. If the peak has interior neighbors
   on both sides, lies at least 25 meV above them and clears both endpoints,
   allow **one** exploratory pair of relaxations per search. Two conditions
   can trigger this check.
   * At the ordinary-to-climbing handoff, check for a wide interval beside
     the peak (at least the 1.15 Å spacing limit minus the 0.25 Å pose
     tolerance). On **each** uphill chord compute the dot product of the
     neighbor's physical force with the minimum-image displacement to the
     peak. A value over 25 meV means energy initially decreases in that
     direction despite the higher sampled peak. The sign test uses the
     existing forces. Only a subsequent relaxation can establish a new anchor.
   * At later regular inspections, check a stretched interval within two
     nominal steps of the spacing limit (0.95 Å by default). Use the original
     spacing scale on retries. Require a physical peak force still above
     tolerance and a band maximum of at most three times tolerance. This
     avoids probing a rapidly moving crest. The spacing metric is the
     largest atomic displacement across either adjacent interval.
3. Release both neighbors independently to 0.04 eV/Å with L-BFGS.
   If a stationary result is uphill by more than 1 meV, restart from its
   seed with FIRE using only the remaining steps of the 60-step allowance.
   Check the full set of fixed atoms, periodic poses and energy. A distinct
   anchor must clear all previous anchors by more than 0.25 Å. Accept a
   single change only if the other side matches. Avoid duplicate pins and
   partial changes when a limit is hit. A rejected proposal leaves the
   live band unchanged.
4. Rebuild from the new minima, go back through ordinary NEB and then CI.
   Require the full band residual, physical peak force and both endpoint
   forces to be at most 0.05 eV/Å. Screen a midpoint in every interval for
   missed peaks and valleys. The [recovery rules](RESCUE.md) still apply.
5. For a band changed by an exploratory check, independently relax both
   neighbors again after convergence. Use the checked midpoint if a neighbor
   is an endpoint. If an interior neighbor leads to a different confirmed
   basin, allow one correction retaining the evaluated interior images and
   spring profile. Recompute all CI residuals, recheck the mesh and repeat
   the two releases. Missing verification returns `unresolved_flanks`.
   The original search is limited to 16 minimum checks and six new pins.
   Ordinary paths without this change retain their original screening.

## Timing experiments

The first valley was already fixed by call 19. That cut the original path
to images **0–4**. There was no visible second valley on this shortened
coarse band. The [seven checkpoints](early_trials/timing.csv) show what
happened when each neighbor was independently relaxed at different times.
These are separate development trials, never a sequence of seven checks
in a production run.

| Calls before test | Extra calls for both sides | Reactant shift (Å) | Reactant energy change (meV) |
|---:|---:|---:|---:|
| 9 | 33 | 0.080 | +0.1 |
| 48 | 32 | 0.081 | +0.7 |
| 86 | 28 | 0.195 | +3.0 |
| 101 | 25 | 0.401 | +15.8 |
| 116 | 47 | 1.295 | −140.4 |
| 128 | 35 | 1.288 | −142.6 |
| 169 | 31 | 1.288 | −144.6 |

Reactant and product refer to their own endpoints at that checkpoint.
The 48 and 169 samples are the best saved retry poses available at those
costs. Early trials at 9 and 48 each exhausted 165 additional band calls.
The 101 trial exhausted 120. A [staged test](early_trials/staged.csv) at
116 reached a verified barrier of 0.50475 eV in 347 calls. It wrote and
reloaded structures between stages. Finite precision can change the
iteration count. The uninterrupted run is the headline comparison.

[Alternative runs](early_trials/runs/jobs.csv) preserve the original traces.
These used a narrower trigger based on the retry step and a band bound of
four times target. Each settings file describes the base configuration.
The experimental overrides are listed here.

* `retry_width` first tested at 128 and pinned by 163. It exhausted 280
  calls on the next climb.
* `faster_ci` restored 0.10 Å steps with stretch preconditioning and α = 10
  on the first reduced-step retry's climb. It pinned by 147 and also
  exhausted 280. Faster detection alone did not give a faster verified barrier.
* `damped_rebuild` used stretch preconditioning, α = 9 and 0.085 Å steps
  for the new IDPP band's first attempt. It needed an ordinary retry.
  It reached the force target but failed the final product check at 0.308 Å
  after 386 calls. No barrier was accepted.

## Transfer and limits

The [240 EMT surface hops](early_results/emt_summary.csv) reached 240 force
passes and 224 accepted peaks using 8,883 calls in both workflows. No
extra releases triggered. This tests the cost on simpler paths.

The [analytic test](hidden.py) deliberately conceals two minima with three
interior images. It varies barrier height, repeat spacing, trough curvature
and initial noise. Half the paths have a uniquely highest central barrier.
The others have three equal barriers and allow any correct adjacent pair.
Acceptance requires convergence, both local endpoints within 0.03 Å of
the expected positions along the channel and height error below 5 meV.
The two seeds include one used during development. The other exposed
an uphill stationary relaxation, so both now count as development data.
The [paired results](early_results/hidden_summary.csv) improved from
145 to 192 correct paths out of 192, using 12,123 calls versus 15,561.
Reducing the L-BFGS step failed on the last path. The bounded FIRE retry
fixed it. These artificial landscapes test the optimizer, not surface chemistry.

The highest sampled peak can change with relaxation or mesh resolution.
A near-stationary image and successful releases are local checks. They do
not prove saddle order, global connectivity or a globally highest barrier.
Soft adsorbates can yield different poses at nearly equal energy. The
[chemistry screen](audit.py) is specific to these archived reactions.
No chemistry labels or case identifiers enter the solver. No KMC rates
are installed. These tests use UMA-S-1p2 on OC20, with the [same inputs
and model versions](RESCUE.md). Costs exclude guide generation and separate
development experiments.

## Reproduce

From the project root, rebuild the offline tables from the saved single
points and traces. The scripts run with ASE, SciPy and the project installed.

```sh
d=example/pd111_ooh_neb
python "$d/audit.py" "$d/early_results"
python "$d/audit.py" "$d/early_trials/runs"
python "$d/audit_timing.py"
python "$d/compare_early.py"
python "$d/plot_early.py"  # optional, requires matplotlib
```

For fresh runs use a new directory. Only the first command after directory
creation requires FAIR-Chem and the UMA checkpoint. The separate
`tighten_products.py` diagnostic also requires UMA and takes a fresh output
directory as its sole argument. Run `resume_products.py` on the same
diagnostic directory to continue unfinished product relaxations.

```sh
out=runs/early-repeat
mkdir "$out"
python "$d/study.py" --grid "$d/early.json" --output "$out" all
python "$d/stress_emt.py" --adaptive "$out/stress.csv"
python "$d/stress_emt.py" --adaptive --validate "$out/validation.csv"
python "$d/stress_emt.py" --adaptive --validate --seed 20261219 "$out/fresh.csv"
python "$d/hidden.py" "$out/hidden.csv"
python "$d/audit.py" "$out"
python "$d/compare_early.py" "$out"
```
