"""``EnergyMeter``: the energy of a block of GPU work.

This is the BIOSPaper measurement harness, generalized. The protocol,
validated at a coefficient of variation of 0.83% on an L40S:

1. match an NVML handle to the GPU the backend uses, *by UUID* -- so a
   neighbour's job on a shared node is never measured;
2. read the idle power with the model loaded but not running, and subtract
   ``idle_w * duration`` from every reading;
3. take the energy as the delta of NVML's accumulated-energy counter over the
   timed block (millijoule resolution). Where the GPU exposes no such counter
   (pre-Volta, some MIG), fall back to integrating sampled power and mark the
   reading so the caller knows;
4. sample instantaneous power throughout, for the power profile.

The meter never loads a model and never imports torch: the backend owns the
GPU, the meter measures it from outside.
"""

from __future__ import annotations

import threading
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Protocol


class MeasurementError(RuntimeError):
    """The meter cannot measure (no NVML, no devices, ...)."""


class MeasurementWarning(UserWarning):
    """The measurement is proceeding but degraded (wrong device, no counter)."""


@dataclass(frozen=True)
class Reading:
    """One timed repetition.

    Attributes:
        energy_j: Gross energy over the block, from the NVML counter (or
            integrated power in the fallback).
        energy_j_net: ``energy_j`` minus the idle baseline
            (``idle_w * duration_s``). Can be slightly negative if the idle
            estimate is high -- that is real measurement noise, not clamped.
        duration_s: Wall time of the measured block.
        idle_w: Idle power that was subtracted.
        power_mean_w / power_max_w / power_min_w: From the concurrent power
            sampler; ``None`` if no sample landed.
        power_samples: Number of power samples collected.
        gpu_temp_c / sm_clock_mhz: GPU state read at the end of the block.
        method: ``"energy_counter"`` or ``"power_integration"``.
    """

    energy_j: float
    energy_j_net: float
    duration_s: float
    idle_w: float
    power_mean_w: float | None
    power_max_w: float | None
    power_min_w: float | None
    power_samples: int
    gpu_temp_c: int | None
    sm_clock_mhz: int | None
    method: str


class Nvml(Protocol):
    """The slice of NVML the meter uses. Injectable so tests need no GPU."""

    def count(self) -> int: ...
    def handle_by_index(self, index: int) -> Any: ...
    def uuid(self, handle: Any) -> str: ...
    def name(self, handle: Any) -> str: ...
    def energy_mj(self, handle: Any) -> int: ...
    def power_mw(self, handle: Any) -> int: ...
    def temperature_c(self, handle: Any) -> int: ...
    def sm_clock_mhz(self, handle: Any) -> int: ...
    def shutdown(self) -> None: ...


class _RealNvml:
    """`Nvml` backed by nvidia-ml-py."""

    def __init__(self) -> None:
        try:
            import pynvml
        except ModuleNotFoundError as e:  # pragma: no cover - env-specific
            raise MeasurementError(
                "energy measurement needs nvidia-ml-py (pip install nvidia-ml-py)"
            ) from e
        self._p = pynvml
        try:
            pynvml.nvmlInit()
        except Exception as e:  # pragma: no cover - env-specific
            raise MeasurementError(f"nvmlInit failed: {e}") from e

    @staticmethod
    def _text(v: Any) -> str:
        return v.decode() if isinstance(v, bytes) else str(v)

    def count(self) -> int:
        return int(self._p.nvmlDeviceGetCount())

    def handle_by_index(self, index: int) -> Any:
        return self._p.nvmlDeviceGetHandleByIndex(index)

    def uuid(self, handle: Any) -> str:
        return self._text(self._p.nvmlDeviceGetUUID(handle))

    def name(self, handle: Any) -> str:
        return self._text(self._p.nvmlDeviceGetName(handle))

    def energy_mj(self, handle: Any) -> int:
        return int(self._p.nvmlDeviceGetTotalEnergyConsumption(handle))

    def power_mw(self, handle: Any) -> int:
        return int(self._p.nvmlDeviceGetPowerUsage(handle))

    def temperature_c(self, handle: Any) -> int:
        return int(
            self._p.nvmlDeviceGetTemperature(handle, self._p.NVML_TEMPERATURE_GPU)
        )

    def sm_clock_mhz(self, handle: Any) -> int:
        return int(self._p.nvmlDeviceGetClockInfo(handle, self._p.NVML_CLOCK_SM))

    def shutdown(self) -> None:
        try:
            self._p.nvmlShutdown()
        except Exception:  # pragma: no cover - best effort
            pass


def _stats(
    samples: list[tuple[float, float]],
) -> tuple[float | None, float | None, float | None]:
    if not samples:
        return None, None, None
    watts = [w for _, w in samples]
    return sum(watts) / len(watts), max(watts), min(watts)


def _integrate(samples: list[tuple[float, float]]) -> float:
    """Trapezoidal integral of power (W) over time (s) -> energy (J)."""
    total = 0.0
    for (t0, w0), (t1, w1) in zip(samples, samples[1:]):
        total += (w0 + w1) / 2.0 * (t1 - t0)
    return total


def _round(x: float | None, ndigits: int = 2) -> float | None:
    return round(x, ndigits) if x is not None else None


class _Sampler:
    """Polls instantaneous power in a background thread.

    An ``interval`` of 0 (or less) disables sampling entirely -- the thread is
    never started and ``samples`` stays empty.
    """

    def __init__(
        self,
        nvml: Nvml,
        handle: Any,
        interval: float,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._nvml = nvml
        self._handle = handle
        self._interval = interval
        self._clock = clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[tuple[float, float]] = []

    def start(self) -> None:
        if self._interval <= 0:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                watts = self._nvml.power_mw(self._handle) / 1000.0
                self.samples.append((self._clock(), watts))
            except Exception:
                pass
            self._stop.wait(self._interval)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


class _Session:
    """Handed to the ``with meter.session()`` body; ``reading`` is set on exit."""

    def __init__(self) -> None:
        self.reading: Reading | None = None


class EnergyMeter:
    """Measures energy around a block of GPU work.

    Args:
        device_uuid: UUID of the GPU to measure, from
            :meth:`Backend.device_uuid <energy_bench.backends.base.Backend>`.
            Matched as a substring against NVML UUIDs. ``None`` or no match
            falls back to device 0 with a :class:`MeasurementWarning`.
        nvml: An :class:`Nvml` implementation. Defaults to the real one; tests
            pass a fake.
        sample_interval: Seconds between power samples.
        clock / sleep: Time seams, injectable for tests.
    """

    def __init__(
        self,
        *,
        device_uuid: str | None = None,
        nvml: Nvml | None = None,
        sample_interval: float = 0.1,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._owns_nvml = nvml is None
        self._nvml: Nvml = nvml if nvml is not None else _RealNvml()
        self._clock = clock
        self._sleep = sleep
        self._interval = sample_interval
        self._closed = False

        count = self._nvml.count()
        if count < 1:
            raise MeasurementError("no NVML devices found")
        self._handle, self._matched = self._resolve(device_uuid, count)
        self._has_counter = self._probe_counter()
        if not self._has_counter:
            warnings.warn(
                "this GPU exposes no accumulated-energy counter; falling back "
                "to power integration, which is noisier",
                MeasurementWarning,
                stacklevel=2,
            )

    # -- setup ---------------------------------------------------------------

    def _resolve(self, device_uuid: str | None, count: int) -> tuple[Any, bool]:
        if device_uuid:
            want = device_uuid.lower()
            for i in range(count):
                handle = self._nvml.handle_by_index(i)
                try:
                    if want in self._nvml.uuid(handle).lower():
                        return handle, True
                except Exception:
                    continue
            warnings.warn(
                f"device_uuid {device_uuid!r} not found among {count} NVML "
                "device(s); measuring device 0 instead",
                MeasurementWarning,
                stacklevel=3,
            )
        return self._nvml.handle_by_index(0), False

    def _probe_counter(self) -> bool:
        try:
            self._nvml.energy_mj(self._handle)
            return True
        except Exception:
            return False

    # -- state -------------------------------------------------------------

    @property
    def device_matched(self) -> bool:
        """True if an NVML handle was matched to the requested UUID."""
        return self._matched

    @property
    def has_energy_counter(self) -> bool:
        return self._has_counter

    def _energy_j(self) -> float:
        return self._nvml.energy_mj(self._handle) / 1000.0

    def _thermals(self) -> tuple[int | None, int | None]:
        try:
            temp: int | None = int(self._nvml.temperature_c(self._handle))
        except Exception:
            temp = None
        try:
            clock: int | None = int(self._nvml.sm_clock_mhz(self._handle))
        except Exception:
            clock = None
        return temp, clock

    def snapshot(self) -> dict[str, Any]:
        """NVML metadata for the run record."""
        out: dict[str, Any] = {
            "device_matched": self._matched,
            "energy_counter": self._has_counter,
        }
        try:
            out["gpu"] = self._nvml.name(self._handle)
        except Exception:
            pass
        try:
            out["gpu_uuid"] = self._nvml.uuid(self._handle)
        except Exception:
            pass
        temp, clock = self._thermals()
        out["gpu_temp_c"] = temp
        out["sm_clock_mhz"] = clock
        return out

    # -- measurement ------------------------------------------------------

    def idle_baseline(self, seconds: float) -> float:
        """Idle power in watts. Call with the model loaded but not running."""
        if self._closed:
            raise MeasurementError("meter is closed")
        if seconds <= 0:
            return 0.0
        if self._has_counter:
            e0 = self._energy_j()
            t0 = self._clock()
            self._sleep(seconds)
            dt = self._clock() - t0
            return (self._energy_j() - e0) / dt if dt > 0 else 0.0
        sampler = _Sampler(self._nvml, self._handle, self._interval, self._clock)
        sampler.start()
        self._sleep(seconds)
        sampler.stop()
        mean, _, _ = _stats(sampler.samples)
        return mean or 0.0

    @contextmanager
    def session(self, idle_w: float = 0.0) -> Iterator[_Session]:
        """Measure the ``with`` body.

        The caller must ensure the GPU is quiescent on entry (sync the backend
        first) and that the measured work returns only once its GPU work is
        done. ``session.reading`` is populated when the block exits.
        """
        if self._closed:
            raise MeasurementError("meter is closed")
        state = _Session()
        sampler = _Sampler(self._nvml, self._handle, self._interval, self._clock)
        e0 = self._energy_j() if self._has_counter else None
        t0 = self._clock()
        sampler.start()
        try:
            yield state
        finally:
            sampler.stop()
            samples = list(sampler.samples)
            dt = max(0.0, self._clock() - t0)
            mean, mx, mn = _stats(samples)
            if self._has_counter and e0 is not None:
                gross = self._energy_j() - e0
                method = "energy_counter"
            else:
                gross = _integrate(samples)
                method = "power_integration"
            temp, clock = self._thermals()
            state.reading = Reading(
                energy_j=round(gross, 3),
                energy_j_net=round(gross - idle_w * dt, 3),
                duration_s=round(dt, 3),
                idle_w=round(idle_w, 2),
                power_mean_w=_round(mean),
                power_max_w=_round(mx),
                power_min_w=_round(mn),
                power_samples=len(samples),
                gpu_temp_c=temp,
                sm_clock_mhz=clock,
                method=method,
            )

    # -- lifecycle ------------------------------------------------------

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_nvml:
            self._nvml.shutdown()

    def __enter__(self) -> EnergyMeter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
