import json

import pytest

from energy_bench import CellReport, MeasureConfig, RepResult, Task, measure
from energy_bench.backends.base import BackendError
from energy_bench.meter import EnergyMeter
from tests.conftest import FakeBackend, FakeNvml, VClock


def echo_task(n: int = 3, *, scored: bool = True) -> Task:
    examples = [{"id": f"e{i}", "q": f"question number {i}"} for i in range(n)]
    return Task(
        name="echo",
        examples=examples,
        render=lambda ex: ex["q"],
        score=(lambda ex, out: 1.0 if "B" in out else 0.0)
        if scored
        else (lambda ex, out: None),
        metric="accuracy",
        max_new_tokens=16,
        source="synthetic:echo",
        seed=7,
    )


def quiet_meter() -> EnergyMeter:
    return EnergyMeter(nvml=FakeNvml(), sample_interval=0.0)


# --- end-to-end energy math (virtual clock) ---------------------------

def test_measure_end_to_end_energy_and_aggregates():
    vclock = VClock()
    nvml = FakeNvml(clock=vclock, power_w=50.0)  # 50 W idle
    meter = EnergyMeter(
        nvml=nvml, clock=vclock, sleep=vclock.sleep, sample_interval=0.0
    )
    backend = FakeBackend(
        default_reply="B", clock=vclock, nvml=nvml, gen_seconds=3.0, busy_w=200.0
    )
    config = MeasureConfig(reps=2, warmup=1, idle_seconds=4.0)

    report = measure(backend, echo_task(3), config, meter=meter)

    assert isinstance(report, CellReport)
    assert report.idle_w == pytest.approx(50.0)
    assert report.method == "energy_counter"
    assert len(report.reps) == 2
    for rep in report.reps:
        assert rep.reading.energy_j == pytest.approx(600.0)       # 200 W * 3 s
        assert rep.reading.energy_j_net == pytest.approx(450.0)   # minus 50 W * 3 s
        assert rep.reading.duration_s == pytest.approx(3.0)
    assert report.energy_j_net_mean == pytest.approx(450.0)
    assert report.energy_j_net_std == pytest.approx(0.0)
    assert report.energy_cv == pytest.approx(0.0)
    assert report.tokens_out == 3                                  # 1 token each
    assert report.energy_per_out_tok_mj == pytest.approx(150_000.0)
    assert report.accuracy == pytest.approx(1.0)                   # every reply has "B"


def test_energy_cv_reflects_rep_spread():
    # two reps with different power -> non-zero CV
    vclock = VClock()
    nvml = FakeNvml(clock=vclock, power_w=0.0)
    meter = EnergyMeter(
        nvml=nvml, clock=vclock, sleep=vclock.sleep, sample_interval=0.0
    )

    class Drift(FakeBackend):
        _n = 0

        def generate(self, prompts, *, max_new_tokens):
            Drift._n += 1
            self._nvml.set_power(100.0 if Drift._n == 1 else 120.0)
            self._clock.sleep(1.0)
            return FakeBackend.generate(self, prompts, max_new_tokens=max_new_tokens)

    backend = Drift(default_reply="B", clock=vclock, nvml=nvml)
    report = measure(
        backend, echo_task(1), MeasureConfig(reps=2, warmup=0, idle_seconds=0.0),
        meter=meter,
    )
    assert report.energy_j_net_std > 0
    assert report.energy_cv > 0


# --- protocol wiring -----------------------------------------------

def test_limit_truncates_examples():
    backend = FakeBackend(default_reply="B")
    report = measure(
        backend, echo_task(10),
        MeasureConfig(reps=1, warmup=0, idle_seconds=0.0, limit=4),
        meter=quiet_meter(),
    )
    assert report.n_examples == 4
    assert len(backend.calls[-1][0]) == 4


def test_config_max_new_tokens_overrides_task_default():
    backend = FakeBackend(default_reply="B")
    measure(
        backend, echo_task(2),
        MeasureConfig(reps=1, warmup=0, idle_seconds=0.0, max_new_tokens=5),
        meter=quiet_meter(),
    )
    assert backend.calls[-1][1] == 5  # not the task's 16


def test_warmup_calls_are_short_and_few():
    backend = FakeBackend(default_reply="B")
    measure(
        backend, echo_task(5),
        MeasureConfig(reps=1, warmup=2, idle_seconds=0.0),
        meter=quiet_meter(),
    )
    warm1, warm2, real = backend.calls
    assert len(warm1[0]) == 2 and warm1[1] == 8   # <=2 prompts, capped tokens
    assert warm2 == warm1
    assert len(real[0]) == 5 and real[1] == 16


def test_progress_callback_receives_lines():
    lines: list[str] = []
    measure(
        FakeBackend(default_reply="B"), echo_task(2),
        MeasureConfig(reps=1, warmup=1, idle_seconds=0.0),
        meter=quiet_meter(), progress=lines.append,
    )
    assert any("warmup" in ln for ln in lines)
    assert any("rep 1/1" in ln for ln in lines)


def test_injected_meter_is_not_closed():
    meter = quiet_meter()
    measure(
        FakeBackend(default_reply="B"), echo_task(1),
        MeasureConfig(reps=1, warmup=0, idle_seconds=0.0), meter=meter,
    )
    assert meter._closed is False


# --- error paths -------------------------------------------------

def test_no_examples_raises():
    empty = Task("echo", [], lambda e: "", lambda e, o: None, "accuracy", 8)
    with pytest.raises(ValueError, match="no examples"):
        measure(FakeBackend(), empty, meter=quiet_meter())


def test_wrong_generation_count_is_a_backend_error():
    class Short(FakeBackend):
        def generate(self, prompts, *, max_new_tokens):
            return FakeBackend.generate(self, prompts, max_new_tokens=max_new_tokens)[:-1]

    with pytest.raises(BackendError, match="generations for"):
        measure(
            Short(default_reply="B"), echo_task(3),
            MeasureConfig(reps=1, warmup=0, idle_seconds=0.0), meter=quiet_meter(),
        )


# --- scoring & serialization ----------------------------------

def test_unscored_task_has_no_accuracy():
    report = measure(
        FakeBackend(default_reply="x"), echo_task(4, scored=False),
        MeasureConfig(reps=1, warmup=0, idle_seconds=0.0), meter=quiet_meter(),
    )
    assert report.accuracy is None
    assert report.reps[0].n_scored == 0


def test_generations_captured_with_ids_and_scores():
    report = measure(
        FakeBackend(default_reply="B"), echo_task(3),
        MeasureConfig(reps=1, warmup=0, idle_seconds=0.0), meter=quiet_meter(),
    )
    assert [g["id"] for g in report.generations] == ["e0", "e1", "e2"]
    assert all(g["text"] == "B" for g in report.generations)
    assert all(g["score"] == 1.0 for g in report.generations)


def test_to_dict_and_save_round_trip(tmp_path):
    report = measure(
        FakeBackend(default_reply="B"), echo_task(2),
        MeasureConfig(reps=2, warmup=0, idle_seconds=0.0), meter=quiet_meter(),
    )
    d = report.to_dict()
    assert d["task"] == "echo"
    assert d["task_source"] == "synthetic:echo"
    assert d["task_seed"] == 7
    assert d["reps"] == 2
    assert "energy_cv" in d and "energy_j_net_mean" in d
    assert len(d["reps_detail"]) == 2
    assert "method" in d["reps_detail"][0]  # Reading fields flattened in

    path = tmp_path / "cell.json"
    report.save(path)
    reloaded = json.loads(path.read_text())
    assert reloaded["task"] == "echo"

    slim = report.to_dict(include_generations=False)
    assert "generations" not in slim


def test_represult_to_dict_flattens_the_reading():
    report = measure(
        FakeBackend(default_reply="B"), echo_task(1),
        MeasureConfig(reps=1, warmup=0, idle_seconds=0.0), meter=quiet_meter(),
    )
    rd = report.reps[0].to_dict()
    assert rd["rep"] == 0
    assert {"energy_j", "energy_j_net", "duration_s", "method"} <= rd.keys()
    assert "tokens_out" in rd
