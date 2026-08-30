"""Shared test doubles."""

from __future__ import annotations

import time

import pytest

from energy_bench.backends.base import (
    Backend,
    BackendError,
    BackendOOM,
    Generation,
)


class FakeBackend(Backend):
    """In-memory backend for pipeline tests. No GPU, fully deterministic.

    ``replies`` maps a prompt to its canned answer; anything not listed gets
    ``default_reply``. Set ``oom_on`` to a prompt to make ``generate`` raise
    :class:`BackendOOM` when that prompt appears.

    For end-to-end timing tests, pass a :class:`VClock` and a :class:`FakeNvml`
    plus ``gen_seconds`` / ``busy_w``: each ``generate`` call then advances the
    clock and drives the fake power meter, so ``measure()`` sees real energy.
    ``idle_w_after`` drops the power rate back down when generate returns, so a
    sweep's per-point idle baseline is not contaminated by the previous point.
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
        clock: "VClock | None" = None,
        nvml: "FakeNvml | None" = None,
        gen_seconds: float = 0.0,
        busy_w: float | None = None,
        idle_w_after: float | None = None,
    ) -> None:
        self.replies = replies or {}
        self.default_reply = default_reply
        self._vram = vram
        self._uuid = uuid
        self._oom_on = oom_on
        self._clock = clock
        self._nvml = nvml
        self._gen_seconds = gen_seconds
        self._busy_w = busy_w
        self._idle_w_after = idle_w_after
        self.closed = False
        self.calls: list[tuple[list[str], int]] = []

    def generate(
        self, prompts: list[str], *, max_new_tokens: int
    ) -> list[Generation]:
        if self.closed:
            raise BackendError("generate() after close()")
        self.calls.append((list(prompts), max_new_tokens))
        if self._nvml is not None and self._busy_w is not None:
            self._nvml.set_power(self._busy_w)
        if self._clock is not None and self._gen_seconds:
            self._clock.sleep(self._gen_seconds)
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
        if self._nvml is not None and self._idle_w_after is not None:
            self._nvml.set_power(self._idle_w_after)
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


class VClock:
    """Virtual clock. ``vc()`` reads the time; ``vc.sleep(s)`` advances it."""

    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += max(0.0, seconds)


class FakeNvml:
    """`Nvml` with a virtual energy integrator. No GPU, no real time.

    Energy accumulates as ``power_w * elapsed`` using whatever clock is
    passed in (a :class:`VClock` in time-sensitive tests). ``set_power``
    settles the accumulator and switches the rate, so a test can model
    "idle, then busy".
    """

    def __init__(
        self,
        *,
        devices: tuple[str, ...] = ("GPU-fake-0000-0000",),
        clock=time.perf_counter,
        has_energy: bool = True,
        power_w: float = 60.0,
        temp_c: int = 42,
        sm_clock_mhz: int = 1800,
    ) -> None:
        self._devices = list(devices)
        self._clock = clock
        self._has_energy = has_energy
        self._power_w = power_w
        self._temp_c = temp_c
        self._sm_clock_mhz = sm_clock_mhz
        self._acc_mj = 0.0
        self._last_t = clock()
        self.shutdown_calls = 0

    def _advance(self) -> None:
        now = self._clock()
        self._acc_mj += max(0.0, now - self._last_t) * self._power_w * 1000.0
        self._last_t = now

    def set_power(self, watts: float) -> None:
        self._advance()
        self._power_w = watts

    # --- Nvml protocol ---
    def count(self) -> int:
        return len(self._devices)

    def handle_by_index(self, index: int) -> int:
        if not 0 <= index < len(self._devices):
            raise IndexError(index)
        return index

    def uuid(self, handle: int) -> str:
        return self._devices[handle]

    def name(self, handle: int) -> str:
        return "FakeGPU L40S"

    def energy_mj(self, handle: int) -> int:
        if not self._has_energy:
            raise RuntimeError("no accumulated-energy counter on this device")
        self._advance()
        return int(self._acc_mj)

    def power_mw(self, handle: int) -> int:
        return int(self._power_w * 1000)

    def temperature_c(self, handle: int) -> int:
        return self._temp_c

    def sm_clock_mhz(self, handle: int) -> int:
        return self._sm_clock_mhz

    def shutdown(self) -> None:
        self.shutdown_calls += 1
