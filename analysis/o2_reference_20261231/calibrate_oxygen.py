"""Recalculate the O2 offset for a Pd/UMA example in an OGKMC environment.

Run from the repository root with OGKMC and FAIR-Chem installed.
python analysis/o2_reference_20261231/calibrate_oxygen.py example/h2_oxidation_pd100_uma.yaml --device cpu

Source for H2(g) + 1/2 O2(g) -> H2O(g) at 300 K, 1 bar
https://janaf.nist.gov/tables/H-064.html
"""
import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from ogkmc.io.calculators import build_calculator
from ogkmc.io.config import ReactantCfg, load_config
from ogkmc.workflow.models import RunIdentity
from ogkmc.workflow.runtime import resolve_thermo_runtime
from ogkmc.workflow.stages import prepare_reactants

TARGET_EV = -228.500 / 96.48533212331002


def calibrate(cfg, resource):
    if cfg.kmc.temperature_k != 300 or not cfg.free_energy.enabled:
        raise ValueError("The JANAF target requires 300 K and ideal-gas thermochemistry.")
    feed = {r.smiles: r for r in cfg.reactants}
    h, o = feed["[H][H]"], feed["O=O"]
    if o.spin != 1 or (h.spin if h.spin is not None else cfg.free_energy.default_spin) != 0:
        raise ValueError("This reference requires triplet O2 and singlet H2.")
    water = ReactantCfg(smiles="[H]O[H]", add_hydrogens=False, spin=0.0, partial_pressure_bar=0.0)
    # Hold the H2 reference fixed. Always compute the absolute O2 offset from zero.
    cfg = replace(
        cfg, reactants=[h, replace(o, energy_correction_ev=0.0), water],
        free_energy=replace(cfg.free_energy, cache_dir=None),
        output=replace(cfg.output, calculation_cache_enabled=False),
    )
    with TemporaryDirectory() as work:
        identity = RunIdentity(Path(work), Path(work) / "run_manifest.json", "calibration")
        runtime = resolve_thermo_runtime(cfg, identity)
        h2, o2, h2o = prepare_reactants(cfg, identity, resource, runtime)
    for mol in (h2, o2, h2o):
        print(f"{mol.smiles:10s} E = {mol.energy:12.7f} eV   G = {mol.gibbs_energy:12.7f} eV")
    formation = h2o.gibbs_energy - h2.gibbs_energy - 0.5 * o2.gibbs_energy
    correction = 2 * (formation - TARGET_EV)
    print(f"Starting formation G   {formation:.7f} eV/H2O")
    print(f"JANAF target           {TARGET_EV:.7f} eV/H2O")
    print(f"Configured formation G {formation - 0.5 * o.energy_correction_ev:.7f} eV/H2O")
    print(f"energy_correction_ev: {correction:.5f}  # eV per O2")
    return correction


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("yaml", type=Path)
    p.add_argument("--device", default="cpu", help="cpu, cuda or cuda:0")
    args = p.parse_args()
    cfg = load_config(args.yaml)
    if cfg.calculator.factory != "fairchem.core.FAIRChemCalculator":
        p.error("Choose a Pd UMA example.")
    single = replace(cfg.calculator, copies=1, gpu_devices=[args.device], max_workers=1)
    calibrate(cfg, build_calculator(single))


if __name__ == "__main__":
    main()
