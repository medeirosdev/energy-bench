"""The transformers backend: Hugging Face ``transformers`` + ``bitsandbytes``.

The reference backend, and the one the BIOSPaper study ran. Greedy decoding,
one prompt at a time (batch size 1, as measured), the model's own chat
template, and thinking mode off by default so a bf16/int4 comparison is fair.

``import transformers`` / ``import torch`` below are the real Hugging Face and
PyTorch packages (absolute imports), not this module.

Optional dependency groups::

    pip install energy-bench[transformers]        # transformers, torch, accelerate
    pip install energy-bench[transformers,bnb]    # + bitsandbytes, for int4 / int8
"""

from __future__ import annotations

import gc
from typing import Any

from energy_bench.backends.base import (
    Backend,
    BackendError,
    BackendOOM,
    Generation,
)

#: precisions the backend understands. Only bf16 and int4 are BIOS-validated.
_PRECISIONS = ("bf16", "fp16", "int8", "int4")


class TransformersBackend(Backend):
    """Load one Hugging Face causal LM and generate from it.

    Args:
        model: HF repo id or a local path.
        precision: one of ``bf16``, ``fp16``, ``int8``, ``int4``. ``int8`` /
            ``int4`` are bitsandbytes and need the ``[bnb]`` extra.
        device: CUDA device ordinal.
        trust_remote_code: passed to ``from_pretrained`` (needed by some
            architectures, e.g. Gemma-E4B).
        enable_thinking: value for the chat template's ``enable_thinking``
            flag. ``False`` (default) matches the study; ``None`` leaves the
            template untouched.
        seed: passed to ``transformers.set_seed`` at construction.
    """

    name = "transformers"

    def __init__(
        self,
        model: str,
        *,
        precision: str = "bf16",
        device: int = 0,
        trust_remote_code: bool = False,
        enable_thinking: bool | None = False,
        seed: int = 42,
    ) -> None:
        if precision not in _PRECISIONS:
            raise ValueError(
                f"precision must be one of {_PRECISIONS}, got {precision!r}"
            )

        try:
            import torch
            import transformers
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                BitsAndBytesConfig,
            )
        except ModuleNotFoundError as e:
            raise BackendError(
                "the transformers backend needs extra dependencies: "
                "pip install energy-bench[transformers]  (add ,bnb for int4/int8)"
            ) from e

        self._torch = torch
        self._model_id = model
        self._precision = precision
        self._device = int(device)
        self._enable_thinking = enable_thinking
        self._model: Any = None
        self._tokenizer: Any = None
        self._vram_bytes: int | None = None
        self._versions = {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        }

        transformers.set_seed(seed)

        # device_map pins every precision straight onto the target GPU (no CPU
        # staging), exactly as the study loaded them.
        load_kwargs: dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
            "device_map": {"": self._device},
        }
        if precision == "int4":
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        elif precision == "int8":
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True
            )
        else:
            load_kwargs["dtype"] = (
                torch.bfloat16 if precision == "bf16" else torch.float16
            )

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                model, trust_remote_code=trust_remote_code
            )
            model_obj = AutoModelForCausalLM.from_pretrained(model, **load_kwargs)
            model_obj.eval()
            self._model = model_obj
            if torch.cuda.is_available():
                torch.cuda.synchronize(self._device)
                self._vram_bytes = int(torch.cuda.memory_allocated(self._device))
        except torch.cuda.OutOfMemoryError as e:
            self.close()
            raise BackendOOM(f"OOM loading {model} ({precision}): {e}") from e
        except Exception as e:
            self.close()
            hint = ""
            if precision in ("int4", "int8") and "bitsandbytes" in str(e).lower():
                hint = " -- int4/int8 need: pip install energy-bench[bnb]"
            raise BackendError(
                f"failed to load {model} ({precision}): {e}{hint}"
            ) from e

    # -- Backend ----------------------------------------------------------

    def generate(
        self, prompts: list[str], *, max_new_tokens: int
    ) -> list[Generation]:
        if self._model is None:
            raise BackendError("backend is closed")
        torch = self._torch
        out: list[Generation] = []
        try:
            for prompt in prompts:
                enc = self._encode(prompt)
                enc = {
                    k: v.to(self._device)
                    for k, v in enc.items()
                    if v is not None
                }
                in_len = int(enc["input_ids"].shape[-1])
                with torch.inference_mode():
                    generated = self._model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                    )
                new_ids = generated[0][in_len:]
                out.append(
                    Generation(
                        text=self._tokenizer.decode(
                            new_ids, skip_special_tokens=True
                        ),
                        prompt_tokens=in_len,
                        output_tokens=int(new_ids.shape[0]),
                    )
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize(self._device)
        except torch.cuda.OutOfMemoryError as e:
            raise BackendOOM(str(e)) from e
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                raise BackendOOM(str(e)) from e
            raise BackendError(str(e)) from e
        return out

    def vram_bytes(self) -> int | None:
        return self._vram_bytes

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
            "quantization": {"int4": "bnb-nf4", "int8": "bnb-int8"}.get(
                self._precision
            ),
            **self._versions,
        }

    def synchronize(self) -> None:
        if self._torch.cuda.is_available():
            self._torch.cuda.synchronize(self._device)

    def close(self) -> None:
        self._model = None
        self._tokenizer = None
        gc.collect()
        torch = getattr(self, "_torch", None)
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -- internals ------------------------------------------------------

    def _encode(self, prompt: str) -> dict[str, Any]:
        tok = self._tokenizer
        template_kwargs = dict(
            add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        if getattr(tok, "chat_template", None):
            messages = [{"role": "user", "content": prompt}]
            if self._enable_thinking is not None:
                try:
                    return tok.apply_chat_template(
                        messages,
                        enable_thinking=self._enable_thinking,
                        **template_kwargs,
                    )
                except TypeError:
                    pass
            return tok.apply_chat_template(messages, **template_kwargs)
        enc = tok(prompt, return_tensors="pt")
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc.get("attention_mask"),
        }
