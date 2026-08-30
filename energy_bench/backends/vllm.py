"""The vLLM backend.

The second backend, and the one that tests whether the :class:`Backend`
contract actually holds for a runtime unlike ``transformers``:

* vLLM batches internally, so ``generate(prompts)`` hands the whole list to
  ``LLM.chat`` at once -- the contract's "the backend decides how to batch"
  pays off here.
* vLLM pre-allocates a KV-cache pool sized to ``gpu_memory_utilization``, so
  there is no clean weights-only figure to report; ``vram_bytes`` returns
  ``None``. The ``int | None`` in the contract is why that is fine.
* the vLLM v1 engine runs out of process, so ``device_uuid`` is best-effort
  (device 0 as this process sees it) and ``synchronize`` is a no-op -- ``chat``
  has already returned fully materialized results.

``import vllm`` / ``import torch`` below are the real packages.

Optional dependency group::

    pip install energy-bench[vllm]
"""

from __future__ import annotations

import contextlib
import gc
from typing import Any

from energy_bench.backends.base import (
    Backend,
    BackendError,
    BackendOOM,
    Generation,
)

_PRECISIONS = ("bf16", "fp16", "int4")
_DTYPE = {"bf16": "bfloat16", "fp16": "float16", "int4": "bfloat16"}


class VLLMBackend(Backend):
    """Load one model into a vLLM engine and generate from it.

    The model must ship a chat template (vLLM's ``chat`` needs one) -- an
    instruct model, as in the study.

    Args:
        model: HF repo id or a local path.
        precision: ``bf16`` / ``fp16`` / ``int4``. ``int4`` loads the weights
            with in-flight bitsandbytes 4-bit.
        quantization: an explicit vLLM quantization method (``"awq"``,
            ``"gptq"``, ``"fp8"``, ...) for a pre-quantized checkpoint;
            overrides the one implied by ``precision``.
        device: CUDA device ordinal, for UUID reporting.
        trust_remote_code: forwarded to the engine.
        enable_thinking: passed as ``chat_template_kwargs={"enable_thinking": ...}``.
            ``False`` (default) matches the study; ``None`` leaves it out.
        seed: engine seed.
        gpu_memory_utilization: fraction of the GPU vLLM may use.
        max_model_len: context length cap; ``None`` uses the model default.
        engine_kwargs: extra keyword arguments merged into ``vllm.LLM(...)``.
    """

    name = "vllm"

    def __init__(
        self,
        model: str,
        *,
        precision: str = "bf16",
        quantization: str | None = None,
        device: int = 0,
        trust_remote_code: bool = False,
        enable_thinking: bool | None = False,
        seed: int = 42,
        gpu_memory_utilization: float = 0.90,
        max_model_len: int | None = None,
        engine_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if precision not in _PRECISIONS:
            raise ValueError(
                f"precision must be one of {_PRECISIONS}, got {precision!r}"
            )

        try:
            import torch
            import vllm
            from vllm import LLM, SamplingParams
        except ModuleNotFoundError as e:
            raise BackendError(
                "the vllm backend needs extra dependencies: "
                "pip install energy-bench[vllm]"
            ) from e

        self._torch = torch
        self._sampling_cls = SamplingParams
        self._model_id = model
        self._precision = precision
        self._device = int(device)
        self._enable_thinking = enable_thinking
        self._llm: Any = None
        self._quantization = quantization or (
            "bitsandbytes" if precision == "int4" else None
        )
        self._versions = {"torch": torch.__version__, "vllm": vllm.__version__}

        llm_kwargs: dict[str, Any] = {
            "model": model,
            "dtype": _DTYPE[precision],
            "trust_remote_code": trust_remote_code,
            "seed": seed,
            "gpu_memory_utilization": gpu_memory_utilization,
        }
        if self._quantization:
            llm_kwargs["quantization"] = self._quantization
            if self._quantization == "bitsandbytes":
                llm_kwargs["load_format"] = "bitsandbytes"
        if max_model_len is not None:
            llm_kwargs["max_model_len"] = max_model_len
        if engine_kwargs:
            llm_kwargs.update(engine_kwargs)

        try:
            self._llm = LLM(**llm_kwargs)
        except torch.cuda.OutOfMemoryError as e:
            self.close()
            raise BackendOOM(f"OOM building vLLM engine for {model}: {e}") from e
        except Exception as e:
            self.close()
            if "memory" in str(e).lower():
                raise BackendOOM(
                    f"vLLM could not fit {model} ({precision}): {e}"
                ) from e
            raise BackendError(
                f"failed to build vLLM engine for {model} ({precision}): {e}"
            ) from e

    # -- Backend ----------------------------------------------------------

    def generate(
        self, prompts: list[str], *, max_new_tokens: int
    ) -> list[Generation]:
        if self._llm is None:
            raise BackendError("backend is closed")
        if not prompts:
            return []

        sampling = self._sampling_cls(
            temperature=0.0, max_tokens=max_new_tokens
        )
        conversations = [[{"role": "user", "content": p}] for p in prompts]
        chat_kwargs: dict[str, Any] = {}
        if self._enable_thinking is not None:
            chat_kwargs["chat_template_kwargs"] = {
                "enable_thinking": self._enable_thinking
            }

        try:
            try:
                outputs = self._llm.chat(conversations, sampling, **chat_kwargs)
            except TypeError as e:
                # older vLLM without chat_template_kwargs; anything else is real
                if not chat_kwargs or "chat_template_kwargs" not in str(e):
                    raise
                outputs = self._llm.chat(conversations, sampling)
            result: list[Generation] = []
            for out in outputs:
                completion = out.outputs[0]
                result.append(
                    Generation(
                        text=completion.text,
                        prompt_tokens=len(out.prompt_token_ids),
                        output_tokens=len(completion.token_ids),
                    )
                )
        except self._torch.cuda.OutOfMemoryError as e:
            raise BackendOOM(str(e)) from e
        except Exception as e:
            raise BackendError(f"vLLM generation failed: {e}") from e
        return result

    def vram_bytes(self) -> int | None:
        # vLLM pre-allocates a KV-cache pool; there is no clean weights figure.
        return None

    def device_uuid(self) -> str | None:
        torch = self._torch
        if not torch.cuda.is_available():
            return None
        try:
            uuid = getattr(
                torch.cuda.get_device_properties(self._device), "uuid", None
            )
        except Exception:
            return None
        return str(uuid) if uuid else None

    def info(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "model": self._model_id,
            "precision": self._precision,
            "quantization": self._quantization,
            **self._versions,
        }

    def close(self) -> None:
        self._llm = None
        with contextlib.suppress(Exception):
            from vllm.distributed import (
                destroy_distributed_environment,
                destroy_model_parallel,
            )

            destroy_model_parallel()
            destroy_distributed_environment()
        gc.collect()
        torch = getattr(self, "_torch", None)
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
