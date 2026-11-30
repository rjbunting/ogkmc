"""Old scientific results must not bypass corrected physical validation."""

from types import SimpleNamespace

import networkx as nx
import pytest

import ogkmc.io.resume_contract as resume_contract_module
from ogkmc.io.checkpoint import make_checkpoint_state, save_checkpoint
from ogkmc.io.config import (
    BondCfg,
    CheckpointCfg,
    FreeEnergyCfg,
    OutputCfg,
    RunConfig,
)
from ogkmc.io.resume_contract import make_resume_contract
from ogkmc.workflow.runtime import resolve_run_identity


def _write_checkpoint(tmp_path, cfg, *, contract=None, bond_sites=None):
    metadata = {"run_id": "scientific-resume-validation"}
    if contract is not None:
        metadata["resume_contract"] = contract
    state = make_checkpoint_state(
        step=0,
        time_s=0.0,
        graph=nx.Graph(),
        adsorbate_sites=[],
        bond_sites=bond_sites,
        committed_event_count=0,
        committed_event_offset=0,
        metadata=metadata,
    )
    checkpoint = save_checkpoint(tmp_path / "checkpoint.pkl", state)
    cfg.checkpoint = CheckpointCfg(resume_from=str(checkpoint))
    output = tmp_path / "run"
    output.mkdir(exist_ok=True)
    events = output / "events.jsonl"
    events.write_text('{"step": 1, "run_id": "scientific-resume-validation"}\n')
    return events


@pytest.mark.parametrize("unsafe_state", ["bond_config", "bond_snapshot"])
def test_legacy_scientific_checkpoint_is_rejected_before_event_reconciliation(
    tmp_path, unsafe_state,
):
    cfg = RunConfig(
        output=OutputCfg(dir=str(tmp_path / "run")),
        free_energy=FreeEnergyCfg(enabled=False),
        bond=BondCfg(enabled=unsafe_state == "bond_config"),
    )
    # The snapshot check applies even if the resumed config disables bonds:
    # network preparation would still restore these persisted templates.
    bond_sites = (
        [SimpleNamespace(lateral_classes=[])]
        if unsafe_state == "bond_snapshot" else []
    )
    events = _write_checkpoint(tmp_path, cfg, bond_sites=bond_sites)
    original = events.read_bytes()
    with pytest.raises(
        ValueError,
        match=r"no scientific resume fingerprint.*Start a fresh run.*new output directory",
    ):
        resolve_run_identity(cfg)
    assert events.read_bytes() == original


def test_modern_checkpoint_resumes_after_ogkmc_source_change(tmp_path, monkeypatch, caplog):
    # Exercise the real installed-source hashing routine without editing the
    # actual checkout or relying on a package version bump.
    package = tmp_path / "package"
    package.mkdir()
    init = package / "__init__.py"
    init.write_text("")
    site_source = package / "adsorbate.py"
    site_source.write_text("INDEPENDENT_POSE_REFINEMENT = False\n")
    monkeypatch.setattr(resume_contract_module.ogkmc_package, "__file__", str(init))
    cfg = RunConfig(
        output=OutputCfg(dir=str(tmp_path / "run")),
        bond=BondCfg(enabled=True),
        free_energy=FreeEnergyCfg(enabled=False),
    )
    events = _write_checkpoint(tmp_path, cfg, contract=make_resume_contract(cfg))
    site_source.write_text("INDEPENDENT_POSE_REFINEMENT = True\n")

    identity = resolve_run_identity(cfg)

    assert identity.resume_state is not None
    assert identity.run_id == "scientific-resume-validation"
    assert not events.read_bytes()
    assert "Checkpoint was written by a different OGKMC build" in caplog.text


def test_resume_after_ogkmc_version_change_checks_external_calculator_version(monkeypatch):
    cfg = RunConfig()
    monkeypatch.setattr(resume_contract_module.ogkmc_package, "__version__", "0.1")
    versions = {"ogkmc": "0.1", "fairchem-core": "2.21.0"}
    monkeypatch.setattr(
        resume_contract_module, "_calculator_package_versions", lambda _cfg: dict(versions),
    )
    contract = make_resume_contract(cfg)
    monkeypatch.setattr(resume_contract_module.ogkmc_package, "__version__", "0.2")
    versions["ogkmc"] = "0.2"
    assert "different OGKMC build" in resume_contract_module.verify_resume_contract(cfg, contract)
    assert contract["scientific_config"]["_software"]["calculator_distributions"]["ogkmc"] == "0.1"

    versions["fairchem-core"] = "2.22.0"
    with pytest.raises(ValueError, match=r"_software\.calculator_distributions\.fairchem-core"):
        resume_contract_module.verify_resume_contract(cfg, contract)


def test_matching_modern_free_energy_and_bond_contract_can_resume(tmp_path):
    cfg = RunConfig(
        output=OutputCfg(dir=str(tmp_path / "run")),
        free_energy=FreeEnergyCfg(enabled=True),
        bond=BondCfg(enabled=True),
    )
    _write_checkpoint(tmp_path, cfg, contract=make_resume_contract(cfg))
    identity = resolve_run_identity(cfg)
    assert identity.resume_state is not None
    assert identity.run_id == "scientific-resume-validation"



def test_legacy_free_energy_checkpoint_can_resume_without_bond_templates(tmp_path):
    cfg = RunConfig(
        output=OutputCfg(dir=str(tmp_path / 'run')),
        free_energy=FreeEnergyCfg(enabled=True),
        bond=BondCfg(enabled=False),
    )
    _write_checkpoint(tmp_path, cfg, bond_sites=[])
    identity = resolve_run_identity(cfg)
    assert identity.resume_state is not None
    assert identity.run_id == 'scientific-resume-validation'
