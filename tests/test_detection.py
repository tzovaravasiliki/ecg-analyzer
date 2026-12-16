import numpy as np
import pytest

from ecg_analyzer import (
    DetectorConfig,
    InvalidParameterError,
    SignalTooShortError,
    analyze,
    detect_r_peaks,
    evaluate_detection,
    simulate_ecg,
)


@pytest.mark.parametrize("hr", [40, 72, 120, 180])
@pytest.mark.parametrize("noise", [0.02, 0.10])
def test_detects_all_beats_across_rates_and_noise(hr: float, noise: float) -> None:
    syn = simulate_ecg(duration=60, heart_rate=hr, noise_std=noise, powerline=0.05, seed=3)
    score = evaluate_detection(analyze(syn.signal, syn.fs).r_peaks, syn.r_peaks, syn.fs)
    assert score.sensitivity >= 0.99
    assert score.ppv >= 0.99


def test_peak_timing_is_accurate(ecg_60s) -> None:
    score = evaluate_detection(detect_r_peaks(ecg_60s.signal, ecg_60s.fs).r_peaks, ecg_60s.r_peaks, ecg_60s.fs)
    assert score.mean_abs_error_ms < 5


def test_robust_to_strong_baseline_wander() -> None:
    syn = simulate_ecg(duration=60, baseline_wander=0.8, seed=2)
    assert evaluate_detection(analyze(syn.signal, syn.fs).r_peaks, syn.r_peaks, syn.fs).f1 >= 0.99


@pytest.mark.parametrize("fs", [128, 250, 500, 1000])
def test_works_at_other_sampling_rates(fs: float) -> None:
    syn = simulate_ecg(duration=30, fs=fs, seed=1)
    assert evaluate_detection(analyze(syn.signal, syn.fs).r_peaks, syn.r_peaks, syn.fs).f1 >= 0.99


def test_inverted_polarity_lead() -> None:
    syn = simulate_ecg(duration=30, seed=4)
    score = evaluate_detection(detect_r_peaks(-syn.signal, syn.fs).r_peaks, syn.r_peaks, syn.fs)
    assert score.f1 >= 0.99


def test_searchback_recovers_a_weak_beat() -> None:
    syn = simulate_ecg(duration=30, heart_rate=60, noise_std=0.01, seed=5)
    x = syn.signal.copy()
    target = syn.r_peaks[15]
    x[target - 20 : target + 20] *= 0.35  # one beat with much lower amplitude
    peaks = detect_r_peaks(x, syn.fs).r_peaks
    assert np.min(np.abs(peaks - target)) < 0.05 * syn.fs


def test_flat_signal_has_no_beats() -> None:
    assert detect_r_peaks(np.zeros(3600), 360).r_peaks.size == 0


def test_rejects_too_short_signal() -> None:
    with pytest.raises(SignalTooShortError):
        detect_r_peaks(np.zeros(100), fs=360)


@pytest.mark.parametrize(
    "kwargs",
    [{"band": (15.0, 5.0)}, {"refractory": 0}, {"searchback_factor": 1.0}, {"integration_window": -1}],
)
def test_config_validation(kwargs: dict) -> None:
    with pytest.raises(InvalidParameterError):
        DetectorConfig(**kwargs)


def test_intermediate_signals_have_input_length(ecg_60s) -> None:
    res = detect_r_peaks(ecg_60s.signal, ecg_60s.fs)
    assert res.filtered.shape == res.integrated.shape == ecg_60s.signal.shape
    assert res.thresholds.size >= res.r_peaks.size - 1


def test_evaluate_detection_counts() -> None:
    s = evaluate_detection(np.array([100, 500, 900]), np.array([100, 505, 1300]), fs=100, tolerance=0.1)
    assert (s.tp, s.fp, s.fn) == (2, 1, 1)
    assert s.mean_abs_error_ms == pytest.approx(25.0)
    assert set(s.to_dict()) >= {"sensitivity", "ppv", "f1"}


def test_evaluate_detection_empty() -> None:
    s = evaluate_detection([], [], fs=100)
    assert s.f1 == 0.0
    assert np.isnan(s.mean_abs_error_ms)
