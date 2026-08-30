"""Sweep bf16 / int4 / int4+cap and let the policy pick.

    pip install "energy-bench[transformers,bnb,datasets]"
    python examples/sweep_and_recommend.py
"""

from energy_bench import MeasureConfig, SweepPoint, prepare_task, recommend, sweep
from energy_bench.backends.transformers import TransformersBackend

MODEL = "Qwen/Qwen3-8B"
task = prepare_task("mmlu", n=50)


def make_backend(point: SweepPoint) -> TransformersBackend:
    return TransformersBackend(MODEL, precision=point.precision)


report = sweep(
    make_backend,
    task,
    [
        SweepPoint("bf16"),
        SweepPoint("int4"),
        SweepPoint("int4", max_new_tokens=8, label="int4+cap8"),
    ],
    MeasureConfig(reps=3),
    on_error="skip",
    progress=print,
)

print()
for row in report.matrix():
    print(
        f"{row['label']:<12} {row['energy_j_net_mean']:8.1f} J  "
        f"acc {row['accuracy']}  cv {row['energy_cv']:.2%}"
    )
if report.failures:
    print("failed:", report.failures)

rec = recommend(report, baseline="bf16", max_quality_drop=0.02)
print(f"\nrecommended: {rec.chosen} -- {rec.reason}")
