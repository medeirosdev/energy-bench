import time
import warnings

import pytest

from energy_bench import EnergyMeter, MeasurementError, MeasurementWarning, Reading
from energy_bench.measure import _Sampler, _integrate, _stats
from tests.conftest import FakeNvml, VClock


# --- pure helpers ------------------------------------------------------

def test_integrate_is_trapezoidal():
    # 100 W for 1 s, then ramp 100 -> 200 W over 1 s
    assert _integrate([(0.0, 100.0), (1.0, 100.0), (2.0, 200.0)]) == pytest.approx(250.0)


def test_integrate_needs_two_points():
    assert _integrate([]) == 0.0
    assert _integrate([(0.0, 100.0)]) == 0.0


def test_stats():
    assert _stats([(0, 10.0), (1, 30.0), (2, 20.0)]) == (20.0, 30.0, 10.0)
    assert _stats([]) == (None, None, None)


# --- device resolution ---------------------------------------------

def test_matches_device_by_uuid_substring():
    nvml = FakeNvml(devices=("GPU-aaaa-1111", "GPU-bbbb-2222"))
    meter = EnergyMeter(nvml=nvml, device_uuid="bbbb")
    assert meter.device_matched is True
    assert meter.snapshot()["gpu_uuid"] == "GPU-bbbb-2222"


def test_unmatched_uuid_warns_and_falls_back_to_zero():
    nvml = FakeNvml(devices=("GPU-aaaa-1111", "GPU-bbbb-2222"))
    with pytest.warns(MeasurementWarning, match="not found"):
        meter = EnergyMeter(nvml=nvml, device_uuid="zzzz")
    assert meter.device_matched is False
    assert meter.snapshot()["gpu_uuid"] == "GPU-aaaa-1111"


def test_no_uuid_uses_device_zero_without_warning():
    nvml = FakeNvml(devices=("GPU-aaaa-1111",))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        meter = EnergyMeter(nvml=nvml)
    assert meter.device_matched is False
    assert not [w for w in record if issubclass(w.category, MeasurementWarning)]


def test_no_devices_is_an_error():
    with pytest.raises(MeasurementError, match="no NVML devices"):
        EnergyMeter(nvml=FakeNvml(devices=()))


def test_missing_energy_counter_warns_once():
    with pytest.warns(MeasurementWarning, match="no accumulated-energy counter"):
        meter = EnergyMeter(nvml=FakeNvml(has_energy=False))
    assert meter.has_energy_counter is False


# --- idle baseline & session (virtual clock) ----------------------

def _meter_on(nvml, vclock):
    return EnergyMeter(nvml=nvml, clock=vclock, sleep=vclock.sleep, sample_interval=0.0)


def test_idle_baseline_from_energy_counter():
    vclock = VClock()
    nvml = FakeNvml(clock=vclock, power_w=55.0)
    meter = _meter_on(nvml, vclock)
    assert meter.idle_baseline(4.0) == pytest.approx(55.0)


def test_idle_baseline_zero_seconds_is_zero():
    vclock = VClock()
    meter = _meter_on(FakeNvml(clock=vclock), vclock)
    assert meter.idle_baseline(0) == 0.0


def test_session_reports_gross_and_net_energy():
    vclock = VClock()
    nvml = FakeNvml(clock=vclock, power_w=50.0)
    meter = _meter_on(nvml, vclock)

    idle_w = meter.idle_baseline(4.0)  # 50 W
    nvml.set_power(200.0)
    with meter.session(idle_w=idle_w) as s:
        assert s.reading is None
        vclock.sleep(10.0)  # simulate a 10 s generation at 200 W

    r = s.reading
    assert isinstance(r, Reading)
    assert r.method == "energy_counter"
    assert r.duration_s == pytest.approx(10.0)
    assert r.energy_j == pytest.approx(2000.0)          # 200 W * 10 s
    assert r.energy_j_net == pytest.approx(1500.0)      # minus 50 W * 10 s
    assert r.idle_w == pytest.approx(50.0)
    assert r.gpu_temp_c == 42
    assert r.sm_clock_mhz == 1800


def test_session_net_can_be_negative_when_idle_is_overestimated():
    vclock = VClock()
    nvml = FakeNvml(clock=vclock, power_w=100.0)
    meter = _meter_on(nvml, vclock)
    with meter.session(idle_w=150.0) as s:
        vclock.sleep(2.0)
    assert s.reading.energy_j_net == pytest.approx(200.0 - 300.0)


# --- power-integration fallback (real short sleeps) --------------

def test_power_integration_fallback_marks_method_and_uses_samples():
    nvml = FakeNvml(has_energy=False, power_w=100.0)
    with pytest.warns(MeasurementWarning):
        meter = EnergyMeter(nvml=nvml, sample_interval=0.005)
    with meter.session(idle_w=0.0) as s:
        time.sleep(0.05)
    r = s.reading
    assert r.method == "power_integration"
    assert r.power_samples >= 2
    assert 1.0 < r.energy_j < 10.0  # ~100 W * ~0.05 s, timing-dependent


# --- power sampler ------------------------------------------------

def test_sampler_collects_samples():
    nvml = FakeNvml(power_w=80.0)
    sampler = _Sampler(nvml, nvml.handle_by_index(0), interval=0.005)
    sampler.start()
    time.sleep(0.05)
    sampler.stop()
    assert len(sampler.samples) >= 2
    assert all(w == pytest.approx(80.0) for _, w in sampler.samples)


def test_sampler_stop_is_safe_without_start():
    sampler = _Sampler(FakeNvml(), 0, interval=0.01)
    sampler.stop()  # must not raise


def test_zero_interval_disables_sampling():
    vclock = VClock()
    nvml = FakeNvml(clock=vclock, power_w=50.0)
    meter = EnergyMeter(
        nvml=nvml, clock=vclock, sleep=vclock.sleep, sample_interval=0.0
    )
    with meter.session() as s:
        vclock.sleep(1.0)
    assert s.reading.power_samples == 0
    assert s.reading.power_mean_w is None


# --- lifecycle --------------------------------------------------

def test_injected_nvml_is_not_shut_down():
    nvml = FakeNvml()
    meter = EnergyMeter(nvml=nvml)
    meter.close()
    assert nvml.shutdown_calls == 0


def test_context_manager_closes():
    nvml = FakeNvml()
    with EnergyMeter(nvml=nvml):
        pass
    assert nvml.shutdown_calls == 0  # injected, still not owned


def test_use_after_close_is_an_error():
    meter = EnergyMeter(nvml=FakeNvml())
    meter.close()
    with pytest.raises(MeasurementError, match="closed"):
        meter.idle_baseline(1.0)
    with pytest.raises(MeasurementError, match="closed"):
        with meter.session():
            pass


def test_close_is_idempotent_for_an_owned_nvml():
    nvml = FakeNvml()
    meter = EnergyMeter(nvml=nvml)
    meter._owns_nvml = True  # pretend the meter created it
    meter.close()
    meter.close()
    assert nvml.shutdown_calls == 1


def test_snapshot_shape():
    snap = EnergyMeter(nvml=FakeNvml()).snapshot()
    assert snap["gpu"] == "FakeGPU L40S"
    assert snap["energy_counter"] is True
    assert snap["gpu_temp_c"] == 42
    assert snap["sm_clock_mhz"] == 1800
