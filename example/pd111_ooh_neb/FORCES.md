# How sensitive is the second negative mode to the force cutoff?

The extra instability appears in the **OOH reorientation** on Pd(111).
The earlier clean O₂ + H [coupling peak](results/checks/fire/mix_bare_AL/check.json)
has one negative curvature in the same nine-coordinate test (−5.523 eV/Å²).
Its next curvature is positive (+0.787 eV/Å²).

## Saved geometries

| OOH motion candidate | Largest force (eV/Å) | Two lowest Cartesian curvatures (eV/Å²) | Imaginary wavenumbers (cm⁻¹) | H contribution to weaker mode |
|---|---:|---:|---:|---:|
| [Retained peak, 0.2440 eV](force_results/retained/check.json) | 0.04934 | −2.385, −0.200 | 209.5i, 146.5i | 76.1% |
| [Earlier peak, 0.2401 eV](force_results/previous/check.json) | 0.04990 | −2.338, −0.176 | 205.8i, 139.4i | 76.9% |

The numbers describe local curvature at the recorded geometry. A stationary
point is needed for a normal-mode interpretation. The calculations use
central differences of the OOH forces at ±0.01 Å with Pd fixed during
the displacements. The imaginary wavenumbers use eigenvalues of the
mass-weighted symmetric Hessian with ASE atomic masses. H participation
is the sum of the three squared H components of a normalized mass-weighted
eigenvector. The Cartesian eigenvalues and the mass-weighted eigenvalues
come from separate diagonalizations.

The weaker Cartesian curvature is about 8% of the magnitude of the stronger
one. Its mass-weighted frequency is about 70% of the larger frequency.
At [±0.02 Å](peak_results/checks/transverse/curvature.json) the second
retained-peak curvature is −0.198 eV/Å². Changing the difference step has
little effect on its sign. Force convergence is a separate issue.

H has the largest residual force in both structures. The absolute projections
of the OOH forces along the second **Cartesian** eigenvector are 0.030 and
0.040 eV/Å, respectively. A local quadratic estimate of the displacement
to zero projected force, |F₂/λ₂|, gives about 0.15 and 0.23 Å. These are
sensitivity estimates. The curvature and eigenvectors can change over
such displacements.

## Local refinement checks

The [summary](force_results/summary.csv) gives the best saved force,
peak displacement, curvature and frequencies for each trial. Each folder
contains the trace, selected structure and a fresh finite-difference
calculation. These are local diagnostics using UMA-S-1p2/OC20. There was
no reoptimization of the other reaction segments. The original two lower
Pd layers remained fixed.

- `retained` and `previous` tried BFGS on a single climbing image with its
  immediate neighbors fixed. Both moved over 1.2 Å without beating the
  input maximum force. Both summary entries therefore refer to the input
  geometry. The stopping target was 0.004 eV/Å on both physical and CI forces.
- `retained_order1` and `retained_order2` used a Bofill Hessian update with
  the lowest one or two eigenvectors followed uphill. The initial
  approximation uses the response to OOH displacements and a diagonal Pd
  block. `rotation1` and `rotation2` use OOH translation, rotation, bond
  lengths and bending coordinates. Following a chosen number of directions
  is a search strategy. All reported mode counts are independently measured.
- `retained_mobile` and `retained_fixed` directly seek a zero of the force
  vector without choosing a saddle order. Only the latter holds the whole
  slab fixed. Its reported OOH force must be read alongside the Pd force.
  The target for these and the Hessian-update trials was 0.003 eV/Å.

## Result

None of the eight tests reached the tighter target. The lowest maximum
force with mobile Pd was **0.03345 eV/Å** in the [rotation2 trial](force_results/rotation2/check.json).
The O, O, H shifts from the retained peak were 0.250, 0.481 and 0.765 Å.
The new OOH spectrum still contains two imaginary frequencies, 226i and
168i cm⁻¹. The H-dominated mode is now the higher-frequency one. Sorting
the frequencies alone would misidentify that change. A smaller displacement
of 0.188 Å in the Cartesian two-direction trial gave 0.03855 eV/Å and
205i and 176i cm⁻¹. The fixed-slab trial reached 0.02482 eV/Å on OOH
while forces on mobile Pd sites would have reached 0.1204 eV/Å.

These results support withholding the motion barrier. They cannot
establish the index of a fully converged saddle or prove that the second
mode would survive a tighter optimization. The force tolerance could
still be part of the problem.

## Reproduction

With the model environment from [the main study](README.md), use a fresh
copy with no existing force_results directory to repeat the trials.
For an offline audit of the provided data, run only the last command.

```bash
export PYTHONPATH="$PWD"
d=example/pd111_ooh_neb
python "$d/tighten_peak.py" retained
python "$d/tighten_peak.py" previous
python "$d/local_modes.py" retained 1
python "$d/local_modes.py" retained 2
python "$d/rotation_modes.py" 1
python "$d/rotation_modes.py" 2
python "$d/force_root.py" retained
python "$d/force_root.py" retained --mobile
python "$d/mode_summary.py"
```
