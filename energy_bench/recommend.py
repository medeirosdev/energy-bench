"""Pick the most efficient configuration that preserves quality.

:func:`recommend` formalizes the study's selective-precision policy (``07``):
given a :class:`~energy_bench.sweep.SweepReport` and a baseline cell, choose
the lowest-energy cell whose accuracy stays within ``max_quality_drop`` of the
baseline. If nothing qualifies, keep the baseline.

:func:`compare_strategies` runs that choice across several tasks and contrasts
it with the fixed strategies "always baseline" and "always cheapest" -- the
study's headline that case-by-case selection beats both.
"""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass
from typing import Any, Mapping

from energy_bench.sweep import SweepReport


@dataclass(frozen=True)
class Recommendation:
    """The chosen cell for one task, with the reasoning kept."""

    task: str
    baseline: str
    chosen: str
    reason: str
    energy_saving: float
    quality_delta: float | None
    max_quality_drop: float
    min_energy_saving: float
    considered: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def recommend(
    report: SweepReport,
    *,
    baseline: str,
    max_quality_drop: float = 0.02,
    min_energy_saving: float = 0.0,
) -> Recommendation:
    """Choose a cell from ``report``.

    Args:
        report: a completed sweep over one task.
        baseline: label of the reference cell (usually the full-precision one).
        max_quality_drop: how much accuracy may fall below the baseline for a
            cell to be eligible. Ignored for cells (or tasks) with no metric.
        min_energy_saving: a non-baseline cell must save at least this fraction
            of energy to be eligible.

    Raises:
        KeyError: ``baseline`` is not a cell in ``report``.
    """
    if baseline not in report.cells:
        raise KeyError(
            f"no cell {baseline!r} in sweep; have {list(report.cells)}"
        )
    base = report.cells[baseline]
    base_e = base.energy_j_net_mean
    base_q = base.accuracy

    considered: list[dict[str, Any]] = []
    for label, cell in report.cells.items():
        saving = 1 - cell.energy_j_net_mean / base_e if base_e else 0.0
        dq = (
            cell.accuracy - base_q
            if cell.accuracy is not None and base_q is not None
            else None
        )
        quality_ok = dq is None or dq >= -max_quality_drop
        saving_ok = label == baseline or saving >= min_energy_saving
        considered.append(
            {
                "label": label,
                "energy_j_net_mean": round(cell.energy_j_net_mean, 3),
                "energy_saving": round(saving, 4),
                "quality_delta": round(dq, 4) if dq is not None else None,
                "eligible": quality_ok and saving_ok,
            }
        )

    eligible = [c for c in considered if c["eligible"]]
    if eligible:
        chosen = min(eligible, key=lambda c: c["energy_j_net_mean"])
    else:
        chosen = next(c for c in considered if c["label"] == baseline)

    if chosen["label"] == baseline:
        cheaper = [
            c["label"]
            for c in considered
            if c["label"] != baseline and c["energy_j_net_mean"] < base_e
        ]
        if not cheaper:
            reason = f"{baseline} is already the lowest-energy cell"
        else:
            reason = (
                f"no cheaper cell ({', '.join(cheaper)}) clears both the "
                f"{max_quality_drop:.1%} quality bound and the "
                f"{min_energy_saving:.1%} saving floor; keeping {baseline}"
            )
    else:
        quality = (
            "no quality metric"
            if chosen["quality_delta"] is None
            else f"quality {chosen['quality_delta']:+.3f}"
        )
        reason = (
            f"{chosen['label']} saves {chosen['energy_saving']:.1%} energy, "
            f"{quality}, vs {baseline}"
        )

    return Recommendation(
        task=report.task,
        baseline=baseline,
        chosen=chosen["label"],
        reason=reason,
        energy_saving=chosen["energy_saving"],
        quality_delta=chosen["quality_delta"],
        max_quality_drop=max_quality_drop,
        min_energy_saving=min_energy_saving,
        considered=considered,
    )


def compare_strategies(
    reports: Mapping[str, SweepReport],
    *,
    baseline: str,
    max_quality_drop: float = 0.02,
    min_energy_saving: float = 0.0,
) -> dict[str, Any]:
    """Contrast the per-task policy with the two fixed strategies.

    ``reports`` maps a task name to its sweep. Every sweep must contain the
    ``baseline`` cell. Returns total net energy and mean accuracy for
    "always baseline", "always cheapest" (min energy, quality ignored) and
    "policy" (:func:`recommend` per task), each relative to the baseline.
    """
    recs = {
        name: recommend(
            report,
            baseline=baseline,
            max_quality_drop=max_quality_drop,
            min_energy_saving=min_energy_saving,
        )
        for name, report in reports.items()
    }

    def cheapest(report: SweepReport) -> str:
        return min(
            report.cells,
            key=lambda label: report.cells[label].energy_j_net_mean,
        )

    def totals(select) -> tuple[float, float | None]:
        energy = 0.0
        accs: list[float] = []
        for name, report in reports.items():
            cell = report.cells[select(name, report)]
            energy += cell.energy_j_net_mean
            if cell.accuracy is not None:
                accs.append(cell.accuracy)
        return energy, (statistics.fmean(accs) if accs else None)

    e_base, q_base = totals(lambda name, report: baseline)
    e_cheap, q_cheap = totals(lambda name, report: cheapest(report))
    e_policy, q_policy = totals(lambda name, report: recs[name].chosen)

    def vs_base(energy: float) -> float | None:
        return round(1 - energy / e_base, 4) if e_base else None

    return {
        "baseline": {
            "label": baseline,
            "energy_j": round(e_base, 1),
            "accuracy": q_base,
        },
        "always_cheapest": {
            "energy_j": round(e_cheap, 1),
            "accuracy": q_cheap,
            "energy_saving_vs_baseline": vs_base(e_cheap),
        },
        "policy": {
            "energy_j": round(e_policy, 1),
            "accuracy": q_policy,
            "energy_saving_vs_baseline": vs_base(e_policy),
        },
        "choices": {name: rec.chosen for name, rec in recs.items()},
    }
