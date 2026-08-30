"""Measurement configuration.

``MeasureConfig`` holds the knobs of the measurement protocol: how many
repetitions to time, how long to sample the idle baseline, the decoding
settings. It carries no GPU or model state -- it is a plain, validated value
object handed to ``measure()``.

The defaults reproduce the protocol validated in the BIOSPaper study
(3 reps, 3 warm-up generations, 5 s idle baseline, greedy decoding, seed 42),
which measured energy with a coefficient of variation of 0.83% on an L40S.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MeasureConfig:
    """Parameters of one energy measurement run.

    Attributes:
        reps: Number of timed repetitions per condition. The spread across
            reps is the measurement's own error bar, so keep it >= 3 for a
            usable coefficient of variation.
        warmup: Untimed generations run before the first rep, to load CUDA
            kernels and let the clock settle.
        idle_seconds: Duration of the idle-power baseline sampled before the
            timed section; the resulting watt figure is multiplied by the run
            duration and subtracted from the raw energy reading.
        max_new_tokens: Generation cap. ``None`` means "use the task's own
            default" (32 for mmlu, 256 for gsm8k / summarization).
        limit: Evaluate only the first N examples of the task. ``None`` or 0
            means all of them.
        seed: Seed fixed before generation, for reproducibility.
        greedy: Greedy decoding (``do_sample=False``). The only reproducible
            choice and the project default; sampling would add run-to-run
            noise that swamps the energy signal.
    """

    reps: int = 3
    warmup: int = 3
    idle_seconds: float = 5.0
    max_new_tokens: int | None = None
    limit: int | None = None
    seed: int = 42
    greedy: bool = True

    def __post_init__(self) -> None:
        if self.reps < 1:
            raise ValueError(f"reps must be >= 1, got {self.reps}")
        if self.warmup < 0:
            raise ValueError(f"warmup must be >= 0, got {self.warmup}")
        if self.idle_seconds < 0:
            raise ValueError(
                f"idle_seconds must be >= 0, got {self.idle_seconds}"
            )
        if self.max_new_tokens is not None and self.max_new_tokens < 1:
            raise ValueError(
                "max_new_tokens must be >= 1 or None, "
                f"got {self.max_new_tokens}"
            )
        if self.limit is not None and self.limit < 0:
            raise ValueError(f"limit must be >= 0 or None, got {self.limit}")
