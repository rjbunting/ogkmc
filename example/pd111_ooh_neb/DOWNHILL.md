# Reducing the cost of downhill checks on Pd(111)

**Recommended opt-in setting for this test set**

```python
from ogkmc.sites.stability import BandSettings, run_anchored_neb

settings = BandSettings.efficient(reuse_curvature=True)
[segment] = run_anchored_neb(mapped_path, calculator, settings)
if segment.status != "converged":
    raise RuntimeError(segment.status)
barrier_eV = segment.energies[segment.peak] - segment.energies[0]
```

Use mapped, relaxed endpoints and a consistent calculator. This preset
retains the [adaptive CI handoff and highest-segment selection](EARLY.md).
Only a prepared CI restart should use `start_climbing=True`. The barrier is
local to the two **selected** minima, which can differ from the input pair.

The [far-side OO–H band](candidates/OO-H-reuse.extxyz) used **62 downhill
evaluations instead of 124**. The complete search used **268 instead of
351** (23.6% fewer). The local forward barrier was 0.50493 eV, within
0.18 meV of the previous 0.50475 eV. The peak moved at most 0.016 Å.
[Rebuilt from the saved single points](reuse_results/segments.csv), the
maximum CI residual, physical peak force and endpoint force were 0.04364,
0.04762 and 0.03839 eV/Å respectively.

![Check costs and local energy profiles. Integers mark band images and smaller dots mark probes.](reuse_results/downhill.png)

## Where the 83 calls went

| Work on the far-side start | Adaptive | Curvature reuse |
|---|---:|---:|
| Initial band, sampled valley, retry and first climb | 116 | 115 |
| Release the two neighbors of the highest image | 47 | 36 |
| Rebuild, climb and probe the new segment | 92 | 91 |
| Release both neighbors to verify the anchors | 33 | 26 |
| Correct the bracket, climb and probe again | 19 | 0 |
| Verify the corrected endpoints | 44 | 0 |
| **Total** | **351** | **268** |

The original 124 counts only the three pairs of relaxations, excluding
the initial sampled valley. The largest saving came from avoiding a
second change of endpoints. The first two releases fixed the new minima
by call 151. The fresh, three-interior-image band met the CI and midpoint
criteria by call 242. From those new neighboring images, the relaxations
returned within 0.237 and 0.171 Å of the fixed ends at call 268. That
passed the existing 0.25 Å rule on both sides, so no further correction
was needed. If either side changes, the same bounded rebracketing and
reconfirmation rules apply. A missing or failed check cannot certify a
new bracket.

## What changed in the solver

* Use the energy and unconstrained forces already computed at each starting
  geometry. Disable the optimizer's redundant request for a force-consistent
  energy during logging. Keep the original L-BFGS controls for visible valleys.
* For hidden minima, start an independent physical-force relaxation on a
  copy of each current neighbor, with no NEB springs. Use an initial
  curvature of 8 eV/Å², a 0.16 Å maximum atomic step and damping along
  short light-atom bonds. The existing minimum-image and fixed-atom rules
  apply. The small linear solve only spans those bonds.
* Keep at most 16 positive-curvature L-BFGS displacement and gradient-change
  pairs per side within a search. Each verification starts at the new
  neighboring image. It inherits no previous coordinates, forces or
  convergence flag. Discard curvature after an uphill failure. The original
  limited FIRE retry remains available.
* Stop releases at 0.04 eV/Å with at most 60 steps each. Require the same
  energy, distinctness, layout and pose checks. The whole band must meet
  0.05 eV/Å. CI timing, midpoint probes, spring settings and the 446-call
  ceiling are shared across the grid. No reaction identifiers enter the
  optimizer.

## How the alternatives compared

The [fixed-image screen](release_trials/screen.csv) relaxes exactly the
same six stored geometries in every row. The [complete paths](release_trials/runs/comparison.csv)
allow later bands and seeds to change. The latter determine which solver
is useful in a search.

| Downhill method | Fixed six | Actual pairs in the search | Total calls | Barrier (eV) |
|---|---:|---|---:|---:|
| Adaptive baseline | 124 | 47 + 33 + 44 | 351 | 0.50475 |
| Skip logging, 20 eV/Å² and 0.12 Å | 118 | 45 + 34 + 35 | 340 | 0.50477 |
| Skip logging, 10 eV/Å² and 0.18 Å | 110 | 37 + 31 + 31 | 310 | 0.50627 |
| Bond damping, 8 eV/Å² and 0.16 Å | 100 | 36 + 28 + 29 | 307 | 0.50572 |
| Same damping with separate histories | 92 | 36 + 26 | **268** | 0.50494 |
| Fresh histories, separate light and heavy curvature | **89** | 26 + 32 + 26 | 308 | 0.50588 |

All six searches passed the checks on their own final bands. On the
fixed old band the last three alternatives missed the previous product
by 0.370, 0.557 and 0.433 Å, respectively. A faster relaxation alone
cannot establish endpoint agreement. The last row uses 6 eV/Å² for
atomic numbers up to 18 and 15 eV/Å² above that, with a 0.18 Å cap.
This independent alternative is available as `BandSettings.efficient()`.
Its separate [uncached Pd grid](efficient_results/comparison.csv) took
304 calls on OO–H, including 82 downhill, and 1,266 across the 12 cases.
One O₂ hop required three extra calls, with no minimum checks triggered.

## Verification and transfer

The [12 paired Pd starts](reuse_results/comparison.csv) used **1,224 calls
versus 1,314** (6.8% fewer). All 12 met the 0.05 eV/Å force targets and the
same 11 passed the barrier screen. The H-hop negative control still had
no qualifying interior peak. O + O took 117 and 139 calls. The other
eleven cases saved seven calls in aggregate, including six fewer for the
H-hop control and three more on one O₂ hop. Neither hop triggered a minimum
check. Small run-to-run force differences near tolerance can affect cost.

A [fresh direct run](release_trials/runs/direct/trace.jsonl) with the
same side-specific settings and no replay also took 268 calls, including
36 for discovery and 26 for confirmation. It gave 0.50494 eV and passed
both releases with distances of 0.235 and 0.171 Å. The two full OO–H
runs agree to better than 0.02 meV in barrier height.

The 0.25 Å test compares each **new** release to its own anchor. Between
the adaptive and reuse runs the left and right anchors moved by 0.297
and 0.288 Å. The left confirmation was only 0.013 Å inside tolerance.
In a separate [tightening diagnostic](release_trials/poses/comparison.csv)
both pairs reached 0.01 eV/Å. The separations fell to 0.146 and 0.127 Å,
with absolute energy differences below 0.8 meV. This supports a common
local assignment without proving basin identity. The diagnostic reused
the previous tightened product and used 101 new relaxation calls plus
three logging calls. It is excluded from the workflow totals.

The [analytic tests](reuse_results/hidden_summary.csv) require the correct
adjacent wells and a local barrier within 5 meV of the known answer.
Both settings passed all 384. Curvature reuse took 9,926 versus 12,123
calls on the original 192 and 9,823 versus 12,144 on 192 fresh starts.
The [five-way screen](release_trials/grid_summary.csv) used only the
original set. The [240 EMT surface hops](reuse_results/emt_summary.csv)
cover six metals and two facets. Both settings reached 240 force passes
and 224 accepted peaks at a cost of 8,883 and 8,853 calls respectively. These paths never triggered hidden-minimum
checks, so a separate set of displaced EMT release trials tests that part.

These are numerical convergence checks on specific inputs. Several starts
share a reaction. Only one Pd path activated the new downhill method. The
tests cannot guarantee success on a new reaction, establish saddle order,
or rule out an unsampled pathway. No KMC rates were installed.

## Does computing the next step cost more than a force call?

**On this CPU the model dominated.** In the [timed release experiment](release_trials/timing/summary.csv)
the curvature method spent a median 0.92 ms between actual model calls
(95th percentile 3.94 ms). All work outside the model totaled 0.216 s
out of 320.27 s, or 0.068%. The measurement includes copying the seed,
assembling the step and checking convergence. The six archived images
exercise three release pairs even though the successful search required
only two. The two sides ran in separate CPU processes, rotating method
order with other jobs active. These times sum each relaxation's wall
time and depend on machine load.

After other calculations finished, I [replayed the full solver](release_trials/timing/solver_summary.csv)
nine times per setting in rotating order. Exact SHA-256 input checks are
included. Model inference, model loading and output files are excluded.
Median time fell from **0.428 s to 0.336 s for the whole path**. The
median request interval was 0.354 ms for reuse, with a 2.99 ms 95th
percentile and a longest interval around 101 ms. Some intervals include
band construction or interpolation. These timings include the full
ASE and CI machinery.

A quiet single-thread [CPU calibration](release_trials/timing/cpu.csv) took
a median 1.469 s per real UMA calculation across ten distinct requests
after warmup. At that latency the [time estimate](release_trials/timing/cost.csv)
for the matched replays falls from 510 to 394 s, saving about 116 s.
The estimate multiplies calls by the same median latency and adds measured
solver time. The matched replays used 347 and 268 calls. Small changes
in the forces at repeated geometries alter the adaptive trajectory from
the direct 351-call reference. The uncached full searches took 1,002
and 800 s under varying CPU load and different logging overhead. Those
observed durations do not give a controlled speed ratio.

With a much cheaper [EMT calculator](release_trials/timing/emt_summary.csv),
144 paired single releases took **5.44 s with adaptive and 3.44 s with
the reuse preset**, including the optimizer. A force evaluation averaged
2.52 ms versus 0.24 ms of other work per call in the latter run. Each
trial started from an independent perturbation with empty history, so
this measures the first descent. All reached the force cutoff. Of the
144 releases, 105 matched the intended anchor with adaptive, 106 with
the reuse preset and 115 with fresh, element-dependent curvature. A small
force does not guarantee a particular basin. For especially fast or
batched calculators, repeat the timing on the target hardware.

## Accounting and reproducibility

The Pd calculations use UMA-S-1p2, OC20, one PyTorch thread per process,
ASE 3.29.0, NumPy 2.4.6 and FAIR-Chem 2.21.0. Costs count calculator
requests after guide construction. They include failed attempts, sampled
valley relaxations, new brackets, probes and verification. Separate
method screens, tighter diagnostic relaxations and timing tests are
excluded. The historical comparison uses the actual stopping cap in
each baseline trace. Eleven historical controls completed below the
earlier 280-call cap.

The five experimental paths share the same first 115 geometry digests.
The [trial runner](release_runs.py) changes only the downhill routine
on top of the efficient grid. See each trial's `method.json` for the
override and `charges.txt` for the geometry digest and cumulative count
of reused single points. The archival calculator reused exact matches
across experiments with the same system and model. Every match was
charged as a full call. The 268-call production-setting OO–H trace used
242 such matches. The other eleven grid jobs ran directly. Cross-job
replay is absent from the solver and fresh run commands. The benchmark
uses the CPU timer measurements above in place of elapsed times from
the replayed searches.

### Rebuild the tables offline

```sh
d=example/pd111_ooh_neb
for folder in efficient_results reuse_results release_trials/runs
do
    python "$d/audit.py" "$d/$folder"
done
python "$d/compare_efficient.py"
python "$d/compare_efficient.py" --reuse
for script in release_screen release_runs release_grid verify_endpoints time_releases time_solver time_model time_emt plot_downhill
do
    python "$d/$script.py"
done
```

### Run new calculations

Start in the project root with the package installed. Use a new output
directory. The first search command requires an available UMA checkpoint.
The EMT and synthetic suites use ASE. Omit `--reuse` from every
benchmark command and substitute `efficient.json` to repeat the fresh
history variant.

```sh
d=example/pd111_ooh_neb
out=runs/reuse-repeat
mkdir -p "$out"
python "$d/study.py" --grid "$d/reuse.json" --output "$out" all
python "$d/stress_emt.py" --efficient --reuse "$out/stress.csv"
python "$d/stress_emt.py" --efficient --reuse --validate "$out/validation.csv"
python "$d/stress_emt.py" --efficient --reuse --validate --seed 20261219 "$out/fresh.csv"
python "$d/hidden.py" --efficient --reuse "$out/hidden.csv"
python "$d/hidden.py" --compare --reuse "$out/paired.csv"
python "$d/audit.py" "$out"
python "$d/compare_efficient.py" --reuse "$out"
```

For timing, run the commands serially on a quiet CPU. Use the same
versions for exact replay. The archived timings used Python 3.11 on an
Arm Mac. A geometry mismatch stops the replay.
`study.py` also records cumulative `model_seconds` and `outside_seconds`
for new runs. The latter includes ASE, optimizer and prior file output.

```sh
t=runs/timing-repeat
python "$d/time_solver.py" --run "$t"
python "$d/time_model.py" "$t" --run
python "$d/time_emt.py" "$t" --run
python "$d/time_releases.py" "$t" --run-side 1
python "$d/time_releases.py" "$t" --run-side 3
python "$d/time_releases.py" "$t"
```
