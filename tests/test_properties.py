"""Property-based tests: invariants that must hold for any valid input."""

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ecg_analyzer import detect_r_peaks, evaluate_detection, rr_intervals, simulate_ecg, time_domain_hrv

fast = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@fast
@given(
    hr=st.floats(40, 170),
    noise=st.floats(0.0, 0.08),
    fs=st.sampled_from([250.0, 360.0, 500.0]),
    seed=st.integers(0, 10_000),
)
def test_detector_finds_every_simulated_beat(hr: float, noise: float, fs: float, seed: int) -> None:
    syn = simulate_ecg(duration=30, fs=fs, heart_rate=hr, noise_std=noise, seed=seed)
    score = evaluate_detection(detect_r_peaks(syn.signal, fs).r_peaks, syn.r_peaks, fs)
    assert score.f1 >= 0.98


@fast
@given(gain=st.floats(0.05, 50), offset=st.floats(-5, 5), seed=st.integers(0, 1000))
def test_detection_invariant_to_gain_and_offset(gain: float, offset: float, seed: int) -> None:
    syn = simulate_ecg(duration=20, seed=seed)
    base = detect_r_peaks(syn.signal, syn.fs).r_peaks
    scaled = detect_r_peaks(gain * syn.signal + offset, syn.fs).r_peaks
    assert evaluate_detection(scaled, base, syn.fs, tolerance=0.01).f1 >= 0.99


@fast
@given(st.floats(50, 2000), st.integers(0, 1000))
def test_detection_output_is_sorted_unique_and_in_range(fs: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=int(fs * 3))
    peaks = detect_r_peaks(x, fs).r_peaks
    assert np.all(np.diff(peaks) > 0)
    assert peaks.size == 0 or (peaks.min() >= 0 and peaks.max() < x.size)


@given(st.lists(st.floats(301, 1999), min_size=2, max_size=300))
def test_time_domain_hrv_is_well_defined(rr: list[float]) -> None:
    td = time_domain_hrv(rr)
    assert td["sdnn_ms"] >= 0 and td["rmssd_ms"] >= 0
    assert 0 <= td["pnn50_pct"] <= 100
    assert min(rr) - 1e-6 <= td["mean_nn_ms"] <= max(rr) + 1e-6


@given(st.lists(st.integers(0, 10**6), min_size=0, max_size=300, unique=True), st.floats(100, 1000))
def test_clean_rr_intervals_are_physiological(peaks: list[int], fs: float) -> None:
    rr = rr_intervals(sorted(peaks), fs)
    assert np.all((rr > 300) & (rr < 2000))


@given(
    st.lists(st.integers(0, 5000), max_size=60, unique=True),
    st.lists(st.integers(0, 5000), max_size=60, unique=True),
)
def test_score_bookkeeping(det: list[int], ref: list[int]) -> None:
    s = evaluate_detection(det, ref, fs=100)
    assert s.tp + s.fp == len(det)
    assert s.tp + s.fn == len(ref)
    assert 0 <= s.f1 <= 1
