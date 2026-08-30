"""energy-bench: reproducible energy measurement for local LLM inference."""

from energy_bench.backends.base import (
    Backend,
    BackendError,
    BackendOOM,
    Generation,
)
from energy_bench.config import MeasureConfig
from energy_bench.meter import (
    EnergyMeter,
    MeasurementError,
    MeasurementWarning,
    Reading,
)
from energy_bench.recommend import Recommendation, compare_strategies, recommend
from energy_bench.report import CellReport, RepResult, measure
from energy_bench.sweep import SweepPoint, SweepReport, sweep
from energy_bench.task import (
    BUILTIN_TASKS,
    Task,
    load_task,
    prepare_task,
    task_from_examples,
)

__version__ = "0.1.0"

__all__ = [
    "measure",
    "sweep",
    "recommend",
    "compare_strategies",
    "MeasureConfig",
    "CellReport",
    "RepResult",
    "SweepPoint",
    "SweepReport",
    "Recommendation",
    "Task",
    "BUILTIN_TASKS",
    "load_task",
    "prepare_task",
    "task_from_examples",
    "Backend",
    "Generation",
    "BackendError",
    "BackendOOM",
    "EnergyMeter",
    "Reading",
    "MeasurementError",
    "MeasurementWarning",
    "__version__",
]
