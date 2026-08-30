import json

import pytest

from energy_bench import MeasureConfig, SweepPoint, SweepReport, sweep
from energy_bench.backends.base import BackendError
from energy_bench.meter import EnergyMeter
from tests.conftest import FakeBackend, FakeNvml, VClock
from tests.test_report import echo_task


# --- SweepPoint ------------------------------------------------------

def test_sweep_point_label_is_derived():
    assert SweepPoint("int4").label == "int4"
    assert SweepPoint("int4", max_new_tokens=8).label == "int4+cap8"
    assert SweepPoint("int4", extra={"kv": "int4"}).label == "int4+kv=int4"
    assert SweepPoint("bf16", label="custom").label == "custom"


# --- end-to-end sweep ---------------------------------------------

def _sim_env():
    vclock = VClock()
    nvml = FakeNvml(clock=vclock, power_w=50.0)
    meter = EnergyMeter(
        nvml=nvml, clock=vclock, sleep=vclock.sleep, sample_interval=0.0
    )
    return vclock, nvml, meter


def test_sweep_measures_every_point():
    vclock, nvml, meter = _sim_env()
    specs = {
        "bf16": dict(gen_seconds=4.0, busy_w=200.0, default_reply="B"),
        "int4": dict(gen_seconds=2.0, busy_w=150.0, default_reply="B"),
    }

    def make_backend(point):
        return FakeBackend(
            clock=vclock, nvml=nvml, idle_w_after=50.0, **specs[point.label]
        )

    report = sweep(
        make_backend,
        echo_task(3),
        [SweepPoint("bf16"), SweepPoint("int4")],
        MeasureConfig(reps=2, warmup=0, idle_seconds=4.0),
        meter=meter,
    )

    assert isinstance(report, SweepReport)
    assert set(report.cells) == {"bf16", "int4"}
    assert not report.failures
    # bf16: 200 W * 4 s gross, minus 50 W idle -> 600 J net
    assert report["bf16"].energy_j_net_mean == pytest.approx(600.0)
    # int4: 150 W * 2 s gross, minus 50 W idle -> 200 J net
    assert report["int4"].energy_j_net_mean == pytest.approx(200.0)


def test_matrix_and_deltas():
    vclock, nvml, meter = _sim_env()
    specs = {
        "bf16": dict(gen_seconds=4.0, busy_w=200.0, default_reply="B"),
        "int4": dict(gen_seconds=2.0, busy_w=150.0, default_reply="B"),
        "int4-bad": dict(gen_seconds=2.0, busy_w=150.0, default_reply="A"),
    }

    def make_backend(point):
        return FakeBackend(
            clock=vclock, nvml=nvml, idle_w_after=50.0, **specs[point.label]
        )

    report = sweep(
        make_backend,
        echo_task(3),
        [SweepPoint("bf16"), SweepPoint("int4"), SweepPoint("int4", label="int4-bad")],
        MeasureConfig(reps=2, warmup=0, idle_seconds=4.0),
        meter=meter,
    )

    rows = {r["label"]: r for r in report.matrix()}
    assert set(rows) == {"bf16", "int4", "int4-bad"}
    assert rows["bf16"]["accuracy"] == pytest.approx(1.0)
    assert rows["int4-bad"]["accuracy"] == pytest.approx(0.0)

    deltas = {d["label"]: d for d in report.deltas("bf16")}
    assert deltas["bf16"]["energy_saving"] == pytest.approx(0.0)
    assert deltas["int4"]["energy_saving"] == pytest.approx(2 / 3, abs=1e-3)
    assert deltas["int4"]["quality_delta"] == pytest.approx(0.0)
    assert deltas["int4-bad"]["quality_delta"] == pytest.approx(-1.0)


def test_deltas_unknown_baseline():
    report = SweepReport(task="t", metric="accuracy", cells={}, failures={})
    with pytest.raises(KeyError, match="no cell"):
        report.deltas("nope")


# --- error handling --------------------------------------------

def test_duplicate_label_is_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        sweep(
            lambda p: FakeBackend(),
            echo_task(1),
            [SweepPoint("bf16", label="x"), SweepPoint("int4", label="x")],
            MeasureConfig(reps=1, warmup=0, idle_seconds=0.0),
            meter=EnergyMeter(nvml=FakeNvml(), sample_interval=0.0),
        )


def test_on_error_raise_propagates():
    def make_backend(point):
        raise BackendError("no such model")

    with pytest.raises(BackendError):
        sweep(
            make_backend, echo_task(1), [SweepPoint("int4")],
            MeasureConfig(reps=1, warmup=0, idle_seconds=0.0),
            meter=EnergyMeter(nvml=FakeNvml(), sample_interval=0.0),
        )


def test_on_error_skip_records_and_continues():
    def make_backend(point):
        if point.label == "broken":
            raise BackendError("boom")
        return FakeBackend(default_reply="B")

    report = sweep(
        make_backend,
        echo_task(2),
        [SweepPoint("bf16"), SweepPoint("int4", label="broken"), SweepPoint("int8")],
        MeasureConfig(reps=1, warmup=0, idle_seconds=0.0),
        meter=EnergyMeter(nvml=FakeNvml(), sample_interval=0.0),
        on_error="skip",
    )
    assert set(report.cells) == {"bf16", "int8"}
    assert "broken" in report.failures and "boom" in report.failures["broken"]


def test_bad_on_error_value():
    with pytest.raises(ValueError, match="on_error"):
        sweep(lambda p: FakeBackend(), echo_task(1), [SweepPoint("bf16")],
              on_error="whatever")


# --- serialization -------------------------------------------

def test_to_dict_and_save(tmp_path):
    report = sweep(
        lambda p: FakeBackend(default_reply="B"),
        echo_task(2),
        [SweepPoint("bf16"), SweepPoint("int4")],
        MeasureConfig(reps=1, warmup=0, idle_seconds=0.0),
        meter=EnergyMeter(nvml=FakeNvml(), sample_interval=0.0),
    )
    d = report.to_dict()
    assert d["task"] == "echo"
    assert len(d["matrix"]) == 2
    assert set(d["cells"]) == {"bf16", "int4"}
    assert "generations" not in d["cells"]["bf16"]  # off by default for sweeps

    path = tmp_path / "sweep.json"
    report.save(path)
    assert json.loads(path.read_text())["task"] == "echo"
