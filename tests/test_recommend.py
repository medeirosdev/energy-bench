import pytest

from energy_bench import Recommendation, compare_strategies, recommend
from energy_bench.report import CellReport, RepResult
from energy_bench.meter import Reading
from energy_bench.sweep import SweepReport


def cell(energy_net: float, accuracy: float | None, *, precision: str = "x") -> CellReport:
    reading = Reading(
        energy_j=energy_net,
        energy_j_net=energy_net,
        duration_s=1.0,
        idle_w=0.0,
        power_mean_w=None,
        power_max_w=None,
        power_min_w=None,
        power_samples=0,
        gpu_temp_c=None,
        sm_clock_mhz=None,
        method="energy_counter",
    )
    rep = RepResult(
        rep=0,
        reading=reading,
        tokens_in=100,
        tokens_out=100,
        energy_per_out_tok_mj=energy_net * 10,
        accuracy=accuracy,
        n_scored=100 if accuracy is not None else 0,
    )
    return CellReport(
        task="t",
        metric="accuracy",
        n_examples=100,
        backend={"precision": precision},
        device={},
        config={},
        vram_bytes=None,
        idle_w=0.0,
        method="energy_counter",
        reps=[rep],
        generations=[],
    )


def sweep_report(cells: dict[str, CellReport]) -> SweepReport:
    return SweepReport(task="t", metric="accuracy", cells=cells, failures={})


# --- recommend -----------------------------------------------------

def test_picks_cheapest_within_quality_budget():
    report = sweep_report(
        {
            "bf16": cell(100.0, 0.650),
            "int4": cell(60.0, 0.630),      # -0.02, within budget
            "int4-bad": cell(55.0, 0.400),  # -0.25, too far
        }
    )
    rec = recommend(report, baseline="bf16", max_quality_drop=0.05)
    assert isinstance(rec, Recommendation)
    assert rec.chosen == "int4"
    assert rec.energy_saving == pytest.approx(0.4)
    assert rec.quality_delta == pytest.approx(-0.02)
    assert "saves 40" in rec.reason


def test_tight_budget_keeps_baseline():
    report = sweep_report({"bf16": cell(100.0, 0.65), "int4": cell(60.0, 0.63)})
    rec = recommend(report, baseline="bf16", max_quality_drop=0.01)
    assert rec.chosen == "bf16"
    assert "int4" in rec.reason and "quality bound" in rec.reason


def test_baseline_is_already_cheapest():
    report = sweep_report({"bf16": cell(50.0, 0.65), "int4": cell(60.0, 0.65)})
    rec = recommend(report, baseline="bf16")
    assert rec.chosen == "bf16"
    assert "already the lowest-energy" in rec.reason


def test_min_energy_saving_filters_marginal_wins():
    report = sweep_report({"bf16": cell(100.0, 0.65), "int4": cell(97.0, 0.65)})
    rec = recommend(report, baseline="bf16", min_energy_saving=0.05)
    assert rec.chosen == "bf16"  # 3% saving is below the 5% floor


def test_no_metric_optimizes_energy_only():
    # summarization-style: accuracy is None everywhere
    report = sweep_report(
        {"bf16": cell(100.0, None), "int4": cell(60.0, None), "int4x": cell(40.0, None)}
    )
    rec = recommend(report, baseline="bf16")
    assert rec.chosen == "int4x"
    assert rec.quality_delta is None
    assert "no quality metric" in rec.reason


def test_considered_lists_every_cell_with_eligibility():
    report = sweep_report(
        {"bf16": cell(100.0, 0.65), "int4": cell(60.0, 0.40)}
    )
    rec = recommend(report, baseline="bf16", max_quality_drop=0.02)
    by_label = {c["label"]: c for c in rec.considered}
    assert by_label["bf16"]["eligible"] is True
    assert by_label["int4"]["eligible"] is False
    assert by_label["int4"]["energy_saving"] == pytest.approx(0.4)


def test_unknown_baseline():
    with pytest.raises(KeyError, match="no cell"):
        recommend(sweep_report({"int4": cell(60.0, 0.6)}), baseline="bf16")


def test_to_dict_is_serializable():
    rec = recommend(
        sweep_report({"bf16": cell(100.0, 0.65), "int4": cell(60.0, 0.65)}),
        baseline="bf16",
    )
    d = rec.to_dict()
    assert d["chosen"] == "int4"
    assert isinstance(d["considered"], list)


# --- compare_strategies ------------------------------------------

def test_compare_strategies_contrasts_policy_with_fixed():
    # mmlu: int4 degrades -> policy keeps bf16; gsm8k: int4 is a win
    reports = {
        "mmlu": sweep_report(
            {"bf16": cell(120.0, 0.65), "int4": cell(80.0, 0.50)}
        ),
        "gsm8k": sweep_report(
            {"bf16": cell(400.0, 0.63), "int4": cell(180.0, 0.65)}
        ),
    }
    out = compare_strategies(reports, baseline="bf16", max_quality_drop=0.02)

    assert out["baseline"]["energy_j"] == pytest.approx(520.0)
    # always-cheapest takes int4 everywhere: 80 + 180 = 260
    assert out["always_cheapest"]["energy_j"] == pytest.approx(260.0)
    # policy: bf16 for mmlu, int4 for gsm8k: 120 + 180 = 300
    assert out["policy"]["energy_j"] == pytest.approx(300.0)
    assert out["choices"] == {"mmlu": "bf16", "gsm8k": "int4"}
    # policy saves less energy than cheapest but keeps accuracy up
    assert out["policy"]["accuracy"] > out["always_cheapest"]["accuracy"]
