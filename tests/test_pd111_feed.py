"""Check the feed-only example and its read-only event observer."""

import json
from pathlib import Path

import pytest

from ogkmc.io.config import load_config
from ogkmc.workflow.runtime import resolve_channel_runtime
from ogkmc.workflow.stages import configured_adsorbate_site_kwargs

yaml = pytest.importorskip("yaml")
pytest.importorskip("rdkit")

from example.pd111_feed.follow import Lines, Products, Watch
from example.pd111_feed.inventory import discover, inventory
from example.pd111_feed.prepare import configure


def test_anchored_feed_cfg_is_unseeded_and_routes_both_channels(tmp_path):
    cfg = configure(tmp_path, cpu=True)
    source = Path(__file__).resolve().parents[1] / "example/h2_oxidation_pd111_uma.yaml"
    reference = yaml.safe_load(source.read_text())
    for field in ("structure", "reactants", "adsorption", "free_energy"):
        assert cfg[field] == reference[field]
    assert cfg["kmc"] == {**reference["kmc"], "lateral_interactions": False}
    path = tmp_path / "anchored.yaml"
    path.write_text(yaml.safe_dump(cfg))
    loaded = load_config(path)
    assert loaded.kmc.lateral_interactions is False
    runtime = resolve_channel_runtime(loaded, [])
    assert load_config(source).constants.adsorbate_bond_tolerance == 1.6
    assert configured_adsorbate_site_kwargs(loaded)["bond_tolerance"] == 1.6
    assert runtime.bond_growth.adsorbate_bond_tolerance == 1.6
    for options in (runtime.diffusion, runtime.bond):
        assert options.neb_optimizer == "anchored"
        assert options.neb_optimizer_kwargs == {}
        assert options.neb_band_eval == "images"
        assert options.image_spacing == 0.575 and options.min_images == 3
        assert options.spring_k == 3.0
        assert options.neb_intermediate_check_interval == 5
        assert options.neb_intermediate_minimum_prominence == 0.025
        assert options.climb and options.fmax == 0.05
        assert options.max_steps == 1000
    feed, paths = discover(loaded)
    assert set(feed) == {"[H][H]", "O=O"}
    assert all(inventory(state) == inventory(feed) for state in paths)
    assert ("[H]OO[H]",) in paths
    assert ("[H]O[H]", "[O]") in paths


def test_connection_feed_passes_settings_and_tracks_local_links(tmp_path):
    cfg = configure(tmp_path, cpu=True, connect=True, steps=3)
    path = tmp_path / "anchored.yaml"
    path.write_text(yaml.safe_dump(cfg))
    loaded = load_config(path)
    assert loaded.kmc.n_steps == 3
    assert loaded.checkpoint.every_n_steps == 1
    assert not loaded.kmc.lateral_interactions
    runtime = resolve_channel_runtime(loaded, [])
    for channel in (runtime.diffusion, runtime.bond):
        assert channel.neb_optimizer_kwargs == {"workflow": "connect"}
    watch = Watch(path)
    watch.out.mkdir()
    (watch.out / "run_manifest.json").write_text('{"lifecycle": {}}')
    directory = watch.archive / "connection_0001"
    directory.mkdir(parents=True)
    (directory / "verified_pair_1.extxyz").touch()
    (directory / "result.json").write_text('{')
    assert watch.update()["connection_outcomes"] == {"pending": 1}
    (directory / "result.json").write_text('{"status":"incomplete"}')
    state = watch.update()
    assert state["bands"] == state["verified_links"] == 1
    assert state["connection_outcomes"] == {"incomplete": 1}
    assert state["events"] == 0


def test_feed_monitor_distinguishes_surface_mobility_and_gas_products():
    counts = Products({"[H][H]", "O=O"})
    water = dict(phase="surface", species="[H]O[H]")
    oxygen = dict(phase="surface", species="O=O")

    def record(kind, inputs, outputs):
        counts.record(dict(step=1, time_s=0.2, kind=kind, inputs=inputs, outputs=outputs))

    record(
        "bond",
        [dict(phase="surface", species="[H][O]"), dict(phase="surface", species="[H]")],
        [water],
    )
    record("diffusion", [water], [water])
    record("desorption", [oxygen], [dict(oxygen, phase="gas")])
    assert counts.bonds == {"[H]O[H]": 1}
    assert not counts.released
    record("desorption", [water], [dict(water, phase="gas")])
    record("bond", [], [dict(phase="gas", species="[H]OO[H]")])
    assert counts.released == {"[H]O[H]": 1}
    assert counts.direct == {"[H]OO[H]": 1}


def test_feed_observer_does_not_consume_partial_rows(tmp_path):
    path = tmp_path / "events.jsonl"
    stream = Lines(path)
    assert list(stream.read()) == []
    event = dict(step=1, kind="bond")
    path.write_text(json.dumps(event) + '\n{"step"')
    assert list(stream.read()) == [event]
    assert list(stream.read()) == []
    with path.open("a") as f:
        f.write(":2}\n")
    assert list(stream.read()) == [{"step": 2}]
    path.write_text("")
    with pytest.raises(ValueError, match="restarted"):
        list(stream.read())


def test_initial_screening_is_opt_in_ordered_and_does_not_nest():
    from threading import Barrier
    from ogkmc.io.calculators import (
        CalculatorPool,
        acquire_calculator,
        calculator_batch_active,
        parallel_screening_enabled,
        screen_independent,
    )

    pool = CalculatorPool([object(), object()], max_workers=2)
    ready = Barrier(2, timeout=5)

    def evaluate(candidate):
        assert calculator_batch_active()
        assert not parallel_screening_enabled(pool)
        with acquire_calculator(pool) as calc:
            ready.wait()
            return candidate, id(calc)

    try:
        assert not parallel_screening_enabled(pool)
        assert list(screen_independent(pool, lambda x: x * 2, [1, 2])) == [2, 4]
        pool.parallel_screening = True
        first, second = screen_independent(pool, evaluate, [2, 1])
        assert (first[0], second[0]) == (2, 1)
        assert first[1] != second[1]
        assert not calculator_batch_active()
    finally:
        pool.shutdown()
