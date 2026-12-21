"""Prepare a fresh anchored run of the unseeded Pd(111) example."""

import argparse
from pathlib import Path

import yaml
from ogkmc.core.constants import BOND_TOLERANCE
from ogkmc.io.config import load_config


def configure(folder, cpu=False, *, connect=False, steps=None):
    reference = Path(__file__).resolve().parents[1] / "h2_oxidation_pd111_uma.yaml"
    data = yaml.safe_load(reference.read_text())
    # Pin the resolved setting in the run file so future defaults cannot
    # change its interpretation.
    data.setdefault("constants", {}).setdefault("adsorbate_bond_tolerance", BOND_TOLERANCE)
    # The initial screening run uses bare reaction environments.
    data["kmc"]["lateral_interactions"] = False
    if steps is not None:
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        data["kmc"].update(n_steps=steps, log_every=min(10, steps))
        data["checkpoint"]["every_n_steps"] = min(10, max(1, steps // 10))
    output = folder / "anchored"
    data["output"]["dir"] = str(output)
    data["checkpoint"]["path"] = str(output / "checkpoint.pkl")
    if cpu:
        calculator = data["calculator"]
        calculator.pop("gpu_devices")
        calculator.pop("gpu_device_arg")
        calculator["factory_kwargs"]["predict_unit"]["factory_kwargs"]["device"] = "cpu"
    # Inherit the stock highest-segment settings, including its image grid.
    if connect:
        data["optimization"]["neb_optimizer_kwargs"] = {"workflow": "connect"}
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--connect", action="store_true", help="Use the two-way connection workflow")
    p.add_argument("--steps", type=int, help="Limit this debugging run to this many KMC events")
    p.add_argument(
        "--cpu", action="store_true", help="Use CPU instead of the reference four CUDA devices"
    )
    opts = p.parse_args()
    config = configure(opts.folder, opts.cpu, connect=opts.connect, steps=opts.steps)
    opts.folder.mkdir(parents=True, exist_ok=False)
    file = opts.folder / "anchored.yaml"
    file.write_text(yaml.safe_dump(config, sort_keys=False))
    load_config(file)
    print(file)


if __name__ == "__main__":
    main()
