"""Result objects and the top-level :func:`measure` call.

``measure(backend, task, config)`` runs the protocol once for one
``(backend, task)`` pair and returns a :class:`CellReport`::

    synchronize -> idle baseline -> warm-up -> N timed reps

Each rep is a full pass over the task. Energy is measured *around*
``backend.generate``; scoring happens outside the measured block.

Under greedy decoding the generations -- and therefore the token counts and
scores -- are the same every rep. Only energy, power, duration and
temperature vary, and their spread across reps is the measurement's own
error bar (:attr:`CellReport.energy_cv`).
"""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from energy_bench.backends.base import Backend, BackendError
from energy_bench.config import MeasureConfig
from energy_bench.meter import EnergyMeter, Reading
from energy_bench.task import Task

Progress = Callable[[str], None]

_WARMUP_TOKEN_CAP = 8
_WARMUP_PROMPTS = 2


@dataclass(frozen=True)
class RepResult:
    """One timed repetition: the energy :class:`Reading` plus the task outcome."""

    rep: int
    reading: Reading
    tokens_in: int
    tokens_out: int
    energy_per_out_tok_mj: float | None
    accuracy: float | None
    n_scored: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "rep": self.rep,
            **asdict(self.reading),
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "energy_per_out_tok_mj": self.energy_per_out_tok_mj,
            "accuracy": self.accuracy,
            "n_scored": self.n_scored,
        }


@dataclass(frozen=True)
class CellReport:
    """The result of one ``(backend, task)`` measurement, aggregated over reps.

    The ``*_mean`` / ``*_std`` figures use the population standard deviation,
    matching the study's analysis. ``energy_cv`` (std / mean of net energy) is
    the reproducibility check -- the study kept it near 1%.
    """

    task: str
    metric: str
    n_examples: int
    backend: dict[str, Any]
    device: dict[str, Any]
    config: dict[str, Any]
    vram_bytes: int | None
    idle_w: float
    method: str
    reps: list[RepResult]
    generations: list[dict[str, Any]]
    task_source: str | None = None
    task_seed: int | None = None

    # -- aggregates ------------------------------------------------------

    def _net_energy(self) -> list[float]:
        return [r.reading.energy_j_net for r in self.reps]

    @property
    def energy_j_mean(self) -> float:
        return statistics.fmean(r.reading.energy_j for r in self.reps)

    @property
    def energy_j_net_mean(self) -> float:
        return statistics.fmean(self._net_energy())

    @property
    def energy_j_net_std(self) -> float:
        vals = self._net_energy()
        return statistics.pstdev(vals) if len(vals) > 1 else 0.0

    @property
    def energy_cv(self) -> float:
        mean = self.energy_j_net_mean
        return self.energy_j_net_std / mean if mean else 0.0

    @property
    def duration_s_mean(self) -> float:
        return statistics.fmean(r.reading.duration_s for r in self.reps)

    @property
    def tokens_in(self) -> int:
        return round(statistics.fmean(r.tokens_in for r in self.reps))

    @property
    def tokens_out(self) -> int:
        return round(statistics.fmean(r.tokens_out for r in self.reps))

    @property
    def energy_per_out_tok_mj(self) -> float | None:
        vals = [
            r.energy_per_out_tok_mj
            for r in self.reps
            if r.energy_per_out_tok_mj is not None
        ]
        return round(statistics.fmean(vals), 3) if vals else None

    @property
    def accuracy(self) -> float | None:
        vals = [r.accuracy for r in self.reps if r.accuracy is not None]
        return statistics.fmean(vals) if vals else None

    @property
    def power_mean_w(self) -> float | None:
        vals = [
            r.reading.power_mean_w
            for r in self.reps
            if r.reading.power_mean_w is not None
        ]
        return round(statistics.fmean(vals), 2) if vals else None

    @property
    def power_max_w(self) -> float | None:
        vals = [
            r.reading.power_max_w
            for r in self.reps
            if r.reading.power_max_w is not None
        ]
        return round(max(vals), 2) if vals else None

    # -- serialization -------------------------------------------------

    def to_dict(self, *, include_generations: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "task": self.task,
            "task_source": self.task_source,
            "task_seed": self.task_seed,
            "metric": self.metric,
            "n_examples": self.n_examples,
            "reps": len(self.reps),
            "energy_j_mean": round(self.energy_j_mean, 3),
            "energy_j_net_mean": round(self.energy_j_net_mean, 3),
            "energy_j_net_std": round(self.energy_j_net_std, 3),
            "energy_cv": round(self.energy_cv, 4),
            "duration_s_mean": round(self.duration_s_mean, 3),
            "idle_w": self.idle_w,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "energy_per_out_tok_mj": self.energy_per_out_tok_mj,
            "power_mean_w": self.power_mean_w,
            "power_max_w": self.power_max_w,
            "accuracy": self.accuracy,
            "n_scored": self.reps[0].n_scored if self.reps else 0,
            "vram_bytes": self.vram_bytes,
            "method": self.method,
            "backend": self.backend,
            "device": self.device,
            "config": self.config,
            "reps_detail": [r.to_dict() for r in self.reps],
        }
        if include_generations:
            out["generations"] = self.generations
        return out

    def save(self, path: str | Path, *, include_generations: bool = True) -> None:
        Path(path).write_text(
            json.dumps(
                self.to_dict(include_generations=include_generations),
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )


def measure(
    backend: Backend,
    task: Task,
    config: MeasureConfig | None = None,
    *,
    meter: EnergyMeter | None = None,
    progress: Progress | None = None,
) -> CellReport:
    """Measure one ``(backend, task)`` pair under ``config``.

    Args:
        backend: A loaded :class:`~energy_bench.backends.base.Backend`.
        task: The :class:`~energy_bench.task.Task` to run.
        config: Protocol parameters; defaults to :class:`MeasureConfig`.
        meter: An :class:`~energy_bench.meter.EnergyMeter`. If omitted, one is
            built for ``backend.device_uuid()`` and closed on return.
        progress: Optional callback given short human-readable status lines.

    Raises:
        ValueError: the task has no examples.
        BackendError: the backend returned the wrong number of generations.
    """
    config = config or MeasureConfig()
    task = task.head(config.limit)
    examples = task.examples
    if not examples:
        raise ValueError("task has no examples to measure")

    max_new = config.max_new_tokens or task.max_new_tokens
    prompts = [task.render(ex) for ex in examples]

    def emit(message: str) -> None:
        if progress is not None:
            progress(message)

    owns_meter = meter is None
    if meter is None:
        meter = EnergyMeter(device_uuid=backend.device_uuid())
    try:
        backend.synchronize()
        idle_w = meter.idle_baseline(config.idle_seconds)
        emit(f"idle baseline {idle_w:.1f} W")

        warm_prompts = prompts[: min(_WARMUP_PROMPTS, len(prompts))]
        warm_cap = min(_WARMUP_TOKEN_CAP, max_new)
        for i in range(config.warmup):
            backend.generate(warm_prompts, max_new_tokens=warm_cap)
            emit(f"warmup {i + 1}/{config.warmup}")

        reps: list[RepResult] = []
        generations: list[dict[str, Any]] = []
        for rep in range(config.reps):
            backend.synchronize()
            with meter.session(idle_w=idle_w) as session:
                gens = backend.generate(prompts, max_new_tokens=max_new)
            reading = session.reading
            assert reading is not None  # set when the session block exits

            if len(gens) != len(examples):
                raise BackendError(
                    f"backend returned {len(gens)} generations for "
                    f"{len(examples)} prompts"
                )

            scores = [task.score(ex, g.text) for ex, g in zip(examples, gens)]
            scored = [s for s in scores if s is not None]
            tokens_in = sum(g.prompt_tokens for g in gens)
            tokens_out = sum(g.output_tokens for g in gens)
            reps.append(
                RepResult(
                    rep=rep,
                    reading=reading,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    energy_per_out_tok_mj=(
                        round(reading.energy_j_net / tokens_out * 1000.0, 3)
                        if tokens_out
                        else None
                    ),
                    accuracy=statistics.fmean(scored) if scored else None,
                    n_scored=len(scored),
                )
            )
            generations = [
                {
                    "id": ex.get("id", idx),
                    "text": g.text,
                    "output_tokens": g.output_tokens,
                    "score": score,
                }
                for idx, (ex, g, score) in enumerate(
                    zip(examples, gens, scores)
                )
            ]
            emit(
                f"rep {rep + 1}/{config.reps}: "
                f"{reading.energy_j_net:.1f} J net over {reading.duration_s:.1f} s"
            )

        return CellReport(
            task=task.name,
            task_source=task.source,
            task_seed=task.seed,
            metric=task.metric,
            n_examples=len(examples),
            backend=backend.info(),
            device=meter.snapshot(),
            config=asdict(config),
            vram_bytes=backend.vram_bytes(),
            idle_w=round(idle_w, 2),
            method=reps[0].reading.method,
            reps=reps,
            generations=generations,
        )
    finally:
        if owns_meter:
            meter.close()
