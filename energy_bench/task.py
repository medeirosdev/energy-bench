"""Task abstraction: the evaluation data plus how to prompt and score it.

A :class:`Task` is a plain value object -- a name, a list of example dicts,
and two pure functions (``render`` and ``score``). It touches no GPU.

Three built-in tasks cover contrasting generation profiles:

===============  ==================  ============  ===============
task             what it tests       output        metric
===============  ==================  ============  ===============
``mmlu``         factual recall      one letter    accuracy
``gsm8k``        multi-step reason   short chain   exact match
``summarization``  long-form decode  a paragraph   ROUGE-L (later)
===============  ==================  ============  ===============

A custom task is just ``Task(name=..., examples=[...], render=fn, score=fn,
metric=..., max_new_tokens=...)`` with your own callables.

The on-disk format (see :meth:`Task.save` / :func:`load_task`) is the frozen
JSON produced by the study's ``03_prepare_tasks`` step, so task files from
that project load unchanged.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

Example = dict[str, Any]
"""One task example. The dict shape depends on the task (see the builders)."""


@dataclass
class Task:
    """An evaluation task: its data and how to turn it into prompts / scores.

    Attributes:
        name: Task identifier (e.g. ``"mmlu"``).
        examples: The frozen list of examples.
        render: ``example -> prompt string``. Pure, no side effects. The
            string is the user-turn content; the backend wraps it in its own
            chat template.
        score: ``(example, model_output) -> float | None``. ``model_output``
            is the newly generated text only, never the prompt echo. ``None``
            means the task has no per-example score here (summarization is
            graded later, over all generations at once).
        metric: Name of the aggregate metric (``"accuracy"``, ``"exact_match"``,
            ``"rougeL"``).
        max_new_tokens: The task's natural generation cap, used when
            :class:`~energy_bench.config.MeasureConfig` does not override it.
        source: Where the examples came from, for provenance (optional).
        seed: Seed used to sample the subset, for provenance (optional).
    """

    name: str
    examples: list[Example]
    render: Callable[[Example], str]
    score: Callable[[Example, str], float | None]
    metric: str
    max_new_tokens: int
    source: str | None = None
    seed: int | None = None

    def __len__(self) -> int:
        return len(self.examples)

    def head(self, n: int | None) -> Task:
        """Return a copy with only the first ``n`` examples.

        ``n`` of ``None`` or <= 0 leaves the task unchanged (and returns it
        as-is, not a copy).
        """
        if n is None or n <= 0:
            return self
        return replace(self, examples=self.examples[:n])

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the frozen-task JSON shape."""
        return {
            "task": self.name,
            "source": self.source,
            "seed": self.seed,
            "n": len(self.examples),
            "examples": list(self.examples),
        }

    def save(self, path: str | Path) -> None:
        """Write :meth:`to_dict` as indented UTF-8 JSON."""
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=1),
            encoding="utf-8",
        )


# --------------------------------------------------------------------------
# built-in render / score
# --------------------------------------------------------------------------

_MMLU_LETTERS = ("A", "B", "C", "D")


def _mmlu_render(ex: Example) -> str:
    opts = "\n".join(f"{ltr}. {c}" for ltr, c in zip(_MMLU_LETTERS, ex["choices"]))
    return (
        f"{ex['question']}\n{opts}\n"
        "Answer with the letter of the correct option only."
    )


def _mmlu_score(ex: Example, output: str) -> float:
    # First standalone A/B/C/D in the generated text. Fragile if the model
    # writes prose before the letter; the prompt asks for the letter alone.
    m = re.search(r"\b([ABCD])\b", output.strip().upper())
    picked = _MMLU_LETTERS.index(m.group(1)) if m else -1
    return float(picked == ex["answer_idx"])


def _gsm8k_render(ex: Example) -> str:
    return (
        f"{ex['question']}\n"
        "Solve step by step and end with 'The answer is <number>'."
    )


def _gsm8k_score(ex: Example, output: str) -> float:
    # Last number in the generated text, matched against the gold answer.
    # Relies on the model ending with the answer, as the prompt instructs.
    nums = re.findall(r"-?\d[\d.]*", output.replace(",", ""))
    if not nums:
        return 0.0
    try:
        got = float(nums[-1].rstrip("."))
        want = float(str(ex["answer_final"]).replace(",", ""))
    except ValueError:
        return 0.0
    return float(abs(got - want) < 1e-6)


def _summarization_render(ex: Example) -> str:
    return (
        "Summarize the following news article in 2-3 sentences:\n\n"
        + ex["document"]
    )


def _summarization_score(ex: Example, output: str) -> None:
    # ROUGE-L is computed downstream over the full set of generations, not
    # per example -- there is nothing to score here.
    return None


@dataclass(frozen=True)
class _BuiltinSpec:
    render: Callable[[Example], str]
    score: Callable[[Example, str], float | None]
    metric: str
    max_new_tokens: int


_BUILTINS: dict[str, _BuiltinSpec] = {
    "mmlu": _BuiltinSpec(_mmlu_render, _mmlu_score, "accuracy", 32),
    "gsm8k": _BuiltinSpec(_gsm8k_render, _gsm8k_score, "exact_match", 256),
    "summarization": _BuiltinSpec(
        _summarization_render, _summarization_score, "rougeL", 256
    ),
}

BUILTIN_TASKS: tuple[str, ...] = tuple(_BUILTINS)


def task_from_examples(
    name: str,
    examples: Sequence[Example],
    *,
    source: str | None = None,
    seed: int | None = None,
) -> Task:
    """Wrap a list of examples in the built-in :class:`Task` named ``name``.

    Raises:
        KeyError: if ``name`` is not a built-in task. Construct :class:`Task`
            directly for a custom one.
    """
    try:
        spec = _BUILTINS[name]
    except KeyError:
        raise KeyError(
            f"unknown built-in task {name!r}; known: {list(BUILTIN_TASKS)}. "
            "For a custom task, construct Task(...) directly."
        ) from None
    return Task(
        name=name,
        examples=list(examples),
        render=spec.render,
        score=spec.score,
        metric=spec.metric,
        max_new_tokens=spec.max_new_tokens,
        source=source,
        seed=seed,
    )


def load_task(path: str | Path, *, limit: int | None = None) -> Task:
    """Load a frozen task JSON file into a :class:`Task`.

    The file's ``task`` field must name a built-in task, whose ``render`` /
    ``score`` are re-attached. ``limit`` keeps only the first N examples.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    task = task_from_examples(
        data["task"],
        data["examples"],
        source=data.get("source"),
        seed=data.get("seed"),
    )
    return task.head(limit)


# --------------------------------------------------------------------------
# building a task from its source dataset (optional 'datasets' dependency)
# --------------------------------------------------------------------------

_SOURCES: dict[str, tuple[str, str, str]] = {
    "mmlu": ("cais/mmlu", "all", "test"),
    "gsm8k": ("openai/gsm8k", "main", "test"),
    "summarization": ("abisee/cnn_dailymail", "3.0.0", "test"),
}


def _subset_indices(n_total: int, k: int, seed: int) -> list[int]:
    """Deterministic sorted subset of ``range(n_total)`` of size ``k``.

    ``k`` <= 0 (or >= ``n_total``) selects everything.
    """
    if k <= 0 or k >= n_total:
        return list(range(n_total))
    idx = list(range(n_total))
    random.Random(seed).shuffle(idx)
    return sorted(idx[:k])


def _build_examples(name: str, ds: Any, indices: Sequence[int]) -> list[Example]:
    out: list[Example] = []
    for i in indices:
        r = ds[i]
        if name == "mmlu":
            out.append(
                {
                    "id": f"mmlu-{i}",
                    "question": r["question"],
                    "choices": list(r["choices"]),
                    "answer_idx": int(r["answer"]),
                }
            )
        elif name == "gsm8k":
            ans = r["answer"]
            final = ans.split("####")[-1].strip() if "####" in ans else ans.strip()
            out.append(
                {
                    "id": f"gsm8k-{i}",
                    "question": r["question"],
                    "answer_full": ans,
                    "answer_final": final,
                }
            )
        elif name == "summarization":
            out.append(
                {
                    "id": f"cnndm-{i}",
                    "document": r["article"],
                    "reference": r["highlights"],
                }
            )
        else:  # pragma: no cover - guarded by prepare_task
            raise KeyError(name)
    return out


def prepare_task(name: str, *, n: int = 150, seed: int = 42) -> Task:
    """Download the source dataset for a built-in task and freeze a subset.

    Requires the optional ``datasets`` dependency::

        pip install energy-bench[datasets]

    Args:
        name: A built-in task name.
        n: Subset size; <= 0 keeps the whole split.
        seed: Seed for the subset draw. The draw matches the study's
            ``03_prepare_tasks`` for the same seed and split.
    """
    if name not in _SOURCES:
        raise KeyError(
            f"unknown built-in task {name!r}; known: {list(BUILTIN_TASKS)}"
        )
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "prepare_task needs the 'datasets' package: "
            "pip install energy-bench[datasets]"
        ) from e

    repo, config, split = _SOURCES[name]
    ds = load_dataset(repo, config, split=split)
    indices = _subset_indices(len(ds), n, seed)
    return task_from_examples(
        name,
        _build_examples(name, ds, indices),
        source=f"{repo}:{config}:{split}",
        seed=seed,
    )
