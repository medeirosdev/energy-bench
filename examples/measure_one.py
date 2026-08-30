"""Measure the energy of one model on one task.

    pip install "energy-bench[transformers,bnb,datasets]"
    python examples/measure_one.py
"""

from energy_bench import MeasureConfig, measure, prepare_task
from energy_bench.backends.transformers import TransformersBackend

task = prepare_task("mmlu", n=50)

with TransformersBackend("Qwen/Qwen3-4B", precision="int4") as backend:
    report = measure(backend, task, MeasureConfig(reps=3), progress=print)

print()
print(f"net energy      {report.energy_j_net_mean:8.1f} J   (CV {report.energy_cv:.2%})")
print(f"per output tok  {report.energy_per_out_tok_mj:8.1f} mJ")
print(f"accuracy        {report.accuracy:8.3f}")
print(f"idle power      {report.idle_w:8.1f} W")

report.save("mmlu_qwen3-4b_int4.json")
