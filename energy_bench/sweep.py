"""Run :func:`~energy_bench.report.measure` across a grid of configurations.

A sweep takes one task and a list of :class:`SweepPoint` s -- each a
precision, an optional generation cap, and arbitrary backend-specific knobs
-- builds a fresh backend for each (via a caller-supplied factory, so the
sweep stays backend-agnostic), measures it, and closes it before the next.

The result is a :class:`SweepReport`: one :class:`~energy_bench.report.CellReport`
per point, plus :meth:`SweepReport.matrix` and :meth:`SweepReport.deltas` for
the energy-vs-quality view the study built by hand in ``06`` / ``12``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Sequence

from energy_bench.backends.base import Backend, BackendError
from energy_bench.config import MeasureConfig
from energy_bench.meter import EnergyMeter, MeasurementError
from energy_bench.report import CellReport, Progress, measure
from energy_bench.task import Task

BackendFactory = Callable[["SweepPoint"], Backend]


@dataclass(frozen=True)
class SweepPoint:
    """One cell of a sweep.

    Attributes:
        precision: passed to the backend factory (``"bf16"``, ``"int4"``, ...).
        max_new_tokens: generation cap for this cell; ``None`` uses the task /
            config default. This is the study's "generation control" knob.
        extra: backend-specific options (e.g. ``{"kv_cache": "int4"}``), passed
            through to the factory and recorded in the label.
        label: cell name; derived from the fields above when left blank.
    """

    precision: str = "bf16"
    max_new_tokens: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    label: str = ""

    def __post_init__(self) -> None:
        if not self.label:
            parts = [self.precision]
            if self.max_new_tokens:
                parts.append(f"cap{self.max_new_tokens}")
            parts += [f"{k}={v}" for k, v in self.extra.items()]
            object.__setattr__(self, "label", "+".join(parts))


@dataclass(frozen=True)
class SweepReport:
    """Every cell of one sweep, keyed by point label."""

    task: str
    metric: str
    cells: dict[str, CellReport]
    failures: dict[str, str]

    def __getitem__(self, label: str) -> CellReport:
        return self.cells[label]

    def __iter__(self):
        return iter(self.cells)

    def __len__(self) -> int:
        return len(self.cells)

    def matrix(self) -> list[dict[str, Any]]:
        """One flat row per cell: the energy / quality numbers side by side."""
        rows: list[dict[str, Any]] = []
        for label, cell in self.cells.items():
            rows.append(
                {
                    "label": label,
                    "precision": cell.backend.get("precision"),
                    "energy_j_net_mean": round(cell.energy_j_net_mean, 3),
                    "energy_j_net_std": round(cell.energy_j_net_std, 3),
                    "energy_cv": round(cell.energy_cv, 4),
                    "energy_per_out_tok_mj": cell.energy_per_out_tok_mj,
                    "duration_s_mean": round(cell.duration_s_mean, 2),
                    "tokens_out": cell.tokens_out,
                    "accuracy": cell.accuracy,
                    "power_mean_w": cell.power_mean_w,
                    "vram_bytes": cell.vram_bytes,
                }
            )
        return rows

    def deltas(self, baseline: str) -> list[dict[str, Any]]:
        """Energy saving and quality change of every cell against ``baseline``.

        ``energy_saving`` is ``1 - E/E_baseline`` (positive = cheaper).
        ``quality_delta`` is ``accuracy - accuracy_baseline`` (``None`` when
        either cell has no metric).
        """
        base = self._require(baseline)
        base_e = base.energy_j_net_mean
        base_q = base.accuracy
        out: list[dict[str, Any]] = []
        for label, cell in self.cells.items():
            saving = 1 - cell.energy_j_net_mean / base_e if base_e else 0.0
            dq = (
                cell.accuracy - base_q
                if cell.accuracy is not None and base_q is not None
                else None
            )
            out.append(
                {
                    "label": label,
                    "energy_saving": round(saving, 4),
                    "quality_delta": round(dq, 4) if dq is not None else None,
                }
            )
        return out

    def _require(self, label: str) -> CellReport:
        try:
            return self.cells[label]
        except KeyError:
            raise KeyError(
                f"no cell {label!r}; have {list(self.cells)}"
            ) from None

    def to_dict(self, *, include_generations: bool = False) -> dict[str, Any]:
        return {
            "task": self.task,
            "metric": self.metric,
            "matrix": self.matrix(),
            "cells": {
                label: cell.to_dict(include_generations=include_generations)
                for label, cell in self.cells.items()
            },
            "failures": self.failures,
        }

    def save(self, path: str | Path, *, include_generations: bool = False) -> None:
        Path(path).write_text(
            json.dumps(
                self.to_dict(include_generations=include_generations),
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )


def sweep(
    make_backend: BackendFactory,
    task: Task,
    points: Sequence[SweepPoint],
    config: MeasureConfig | None = None,
    *,
    meter: EnergyMeter | None = None,
    progress: Progress | None = None,
    on_error: str = "raise",
) -> SweepReport:
    """Measure ``task`` once per point in ``points``.

    Args:
        make_backend: ``SweepPoint -> Backend``. Called once per point; the
            returned backend is closed before the next point.
        task: the task to run at every point.
        points: the grid. Labels must be unique.
        config: base protocol config; each point's ``max_new_tokens`` overrides
            it for that cell.
        meter: shared :class:`EnergyMeter`; one is built per point if omitted.
        progress: forwarded to :func:`measure`, prefixed with the point label.
        on_error: ``"raise"`` (default) or ``"skip"`` -- on ``"skip"`` a failing
            point is recorded in :attr:`SweepReport.failures` and the sweep
            goes on (the study's "graceful degradation").

    Raises:
        ValueError: duplicate point labels, or an unknown ``on_error``.
    """
    if on_error not in ("raise", "skip"):
        raise ValueError(f"on_error must be 'raise' or 'skip', got {on_error!r}")
    config = config or MeasureConfig()

    cells: dict[str, CellReport] = {}
    failures: dict[str, str] = {}
    seen: set[str] = set()

    for point in points:
        if point.label in seen:
            raise ValueError(f"duplicate sweep point label {point.label!r}")
        seen.add(point.label)

        point_config = replace(
            config,
            max_new_tokens=(
                point.max_new_tokens
                if point.max_new_tokens is not None
                else config.max_new_tokens
            ),
        )
        cell_progress: Progress | None = (
            (lambda msg, _label=point.label: progress(f"[{_label}] {msg}"))
            if progress is not None
            else None
        )

        try:
            backend = make_backend(point)
        except Exception as e:
            if on_error == "raise":
                raise
            failures[point.label] = f"backend build failed: {e}"
            continue

        try:
            cells[point.label] = measure(
                backend, task, point_config, meter=meter, progress=cell_progress
            )
        except (BackendError, MeasurementError) as e:
            # a config that breaks on this model (the study's C2/C3); a
            # ValueError from measure() is structural and still propagates
            if on_error == "raise":
                raise
            failures[point.label] = str(e)
        finally:
            backend.close()

    return SweepReport(
        task=task.name, metric=task.metric, cells=cells, failures=failures
    )
