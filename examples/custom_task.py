"""Define your own task: a Task is a name, examples, and two pure functions.

    pip install "energy-bench[transformers]"
    python examples/custom_task.py
"""

from energy_bench import MeasureConfig, Task, measure
from energy_bench.backends.transformers import TransformersBackend

examples = [
    {"id": "1", "text": "the movie was a joyless slog", "label": "negative"},
    {"id": "2", "text": "an absolute delight from start to finish", "label": "positive"},
    {"id": "3", "text": "competent but forgettable", "label": "negative"},
]

sentiment = Task(
    name="sentiment",
    examples=examples,
    render=lambda ex: (
        f"Is this review positive or negative? Answer with one word.\n\n{ex['text']}"
    ),
    score=lambda ex, out: float(ex["label"] in out.strip().lower()),
    metric="accuracy",
    max_new_tokens=4,
)

with TransformersBackend("Qwen/Qwen3-4B", precision="bf16") as backend:
    report = measure(backend, sentiment, MeasureConfig(reps=3), progress=print)

print(f"\naccuracy {report.accuracy:.3f}  |  {report.energy_j_net_mean:.1f} J net")
