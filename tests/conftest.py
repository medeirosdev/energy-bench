"""Shared test doubles."""

from __future__ import annotations

import pytest

from energy_bench.backends.base import Backend, BackendOOM, Generation


class FakeBackend(Backend):
    """In-memory backend for pipeline tests. No GPU, fully deterministic.

    ``replies`` maps a prompt to its canned answer; anything not listed gets
    ``default_reply``. Set ``oom_on`` to a prompt to make ``generate`` raise
    :class:`BackendOOM` when that prompt appears.
    """

    name = "fake"

    def __init__(
        self,
        replies: dict[str, str] | None = None,
        *,
        default_reply: str = "A",
        vram: int | None = 2_000_000_000,
        uuid: str | None = "GPU-fake-0000",
        oom_on: str | None = None,
    ) -> None:
        self.replies = replies or {}
        self.default_reply = default_reply
        self._vram = vram
        self._uuid = uuid
        self._oom_on = oom_on
        self.closed = False
        self.calls: list[tuple[list[str], int]] = []

    def generate(
        self, prompts: list[str], *, max_new_tokens: int
    ) -> list[Generation]:
        if self.closed:
            raise RuntimeError("generate() after close()")
        self.calls.append((list(prompts), max_new_tokens))
        out: list[Generation] = []
        for p in prompts:
            if self._oom_on is not None and self._oom_on in p:
                raise BackendOOM("fake OOM")
            text = self.replies.get(p, self.default_reply)
            out.append(
                Generation(
                    text=text,
                    prompt_tokens=max(1, len(p.split())),
                    output_tokens=min(max_new_tokens, max(1, len(text.split()))),
                )
            )
        return out

    def vram_bytes(self) -> int | None:
        return self._vram

    def device_uuid(self) -> str | None:
        return self._uuid

    def info(self) -> dict[str, object]:
        return {"backend": self.name, "model": "fake/echo", "precision": "none"}

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_backend() -> FakeBackend:
    return FakeBackend()
