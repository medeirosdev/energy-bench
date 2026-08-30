"""The ``Backend`` contract.

energy-bench measures energy *around* text generation. The split is strict:

* a **Backend** loads a model and generates text. It owns the GPU and the
  inference library. It does no energy bookkeeping.
* the **EnergyMeter** (see :mod:`energy_bench.measure`) wraps a backend's
  ``generate`` call with NVML counter reads and a power sampler. It does no
  model loading.

Third parties add support for a runtime (vLLM, TensorRT-LLM, ...) by
subclassing :class:`Backend`. The contract is deliberately small: the first
backend does not prove the abstraction; the second one does.

Failures surface eagerly as :class:`BackendError` (or :class:`BackendOOM`) --
never a silent wrong number.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar


class BackendError(RuntimeError):
    """A backend failed in a way the caller cannot recover from."""


class BackendOOM(BackendError):
    """The GPU ran out of memory loading or running the model."""


@dataclass(frozen=True)
class Generation:
    """One model response.

    Attributes:
        text: The decoded output, new tokens only -- never the prompt echo.
            :func:`Task.score <energy_bench.task.Task>` is applied to this
            string.
        prompt_tokens: Tokens fed to the model, after the chat template.
        output_tokens: Tokens generated. This is the length used for
            per-token energy, so it counts every generated token including
            any stopped early or trimmed from ``text``.
    """

    text: str
    prompt_tokens: int
    output_tokens: int


class Backend(ABC):
    """Loads one model and generates from it. Knows nothing about energy.

    Lifecycle: construct (which loads the model), use it -- as a context
    manager, or call :meth:`close` when done. An instance is single-model and
    must not be used after :meth:`close`.

    Decoding is greedy throughout the project; a backend is responsible for
    its own run-to-run determinism (seeding, deterministic kernels).
    """

    #: short identifier, e.g. ``"transformers"`` or ``"vllm"``
    name: ClassVar[str] = "backend"

    @abstractmethod
    def generate(
        self, prompts: list[str], *, max_new_tokens: int
    ) -> list[Generation]:
        """Generate one response per prompt, in order.

        Each prompt is the user-turn content; the backend applies its own
        chat template. Must return exactly ``len(prompts)`` items, and must
        not return until all GPU work for the batch is complete -- the meter
        reads the energy counter the instant this call returns.

        Raises:
            BackendOOM: on CUDA out-of-memory.
            BackendError: on any other unrecoverable failure.
        """

    @abstractmethod
    def vram_bytes(self) -> int | None:
        """GPU memory held by the model weights, in bytes; ``None`` if unknown."""

    @abstractmethod
    def device_uuid(self) -> str | None:
        """UUID of the GPU the model runs on, for NVML handle matching.

        Returned as the runtime reports it; the meter matches it as a
        substring against NVML device UUIDs. ``None`` when there is no single
        GPU to point at (CPU, multi-GPU shard, out-of-process runtime) -- the
        meter then falls back to device 0 and says so.
        """

    def info(self) -> dict[str, Any]:
        """Provenance metadata merged into the measurement record.

        Free-form. Subclasses should add at least ``model`` and ``precision``,
        plus the versions of the libraries that affect the numbers.
        """
        return {"backend": self.name}

    def synchronize(self) -> None:
        """Block until pending GPU work is done. Default: no-op.

        The meter calls this before reading the idle baseline, so the reading
        is not polluted by tail work from loading or warm-up. Override on a
        backend that can leave the GPU busy.
        """

    def close(self) -> None:
        """Release the model and GPU memory. Idempotent; safe to call twice."""

    def __enter__(self) -> Backend:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
