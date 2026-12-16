import numpy as np
import pytest

from ecg_analyzer import (
    InsufficientBeatsError,
    analyze,
    frequency_domain_hrv,
    heart_rate,
    nonlinear_hrv,
    rr_intervals,
    simulate_ecg,
    time_domain_hrv,
)


def test_time_domain_known_values() -> None:
    rr = np.array([800, 850, 800, 900, 800], dtype=float)
    td = time_domain_hrv(rr)
    assert td["mean_nn_ms"] == pytest.approx(830.0)
    assert td["sdnn_ms"] == pytest.approx(np.std(rr, ddof=1))
    assert td["rmssd_ms"] == pytest.approx(np.sqrt(np.mean(np.array([50, -50, 100, -100]) ** 2)))
    assert td["pnn50_pct"] == pytest.approx(50.0)


def test_nonlinear_known_values() -> None:
    rr = np.array([800, 830, 845, 880, 900, 930, 925], dtype=float)
    nl = nonlinear_hrv(rr)
    assert nl["sd1_ms"] == pytest.approx(np.std(np.diff(rr), ddof=1) / np.sqrt(2))
    assert nl["sd2_ms"] > 0
    assert nonlinear_hrv([800, 800, 800])["sd2_ms"] == 0


def test_rr_cleaning_removes_artefacts() -> None:
    peaks = np.cumsum([0, 800, 810, 790, 100, 800, 805, 3000, 795])
    rr = rr_intervals(peaks, 1000)
    assert rr.min() > 300 and rr.max() < 2000
    assert rr_intervals(peaks, 1000, clean=False).size == 8


def test_heart_rate_nan_without_beats() -> None:
    assert np.isnan(heart_rate([5], 360)["mean_bpm"])


def test_hf_dominates_with_respiratory_modulation() -> None:
    syn = simulate_ecg(duration=300, lf_amplitude=0.0, hf_amplitude=0.05, noise_std=0.02, seed=4)
    fd = analyze(syn.signal, syn.fs).frequency_domain
    assert fd is not None and fd["hf_ms2"] > fd["lf_ms2"]


def test_lf_dominates_with_mayer_waves() -> None:
    syn = simulate_ecg(duration=300, lf_amplitude=0.05, hf_amplitude=0.0, noise_std=0.02, seed=4)
    fd = analyze(syn.signal, syn.fs).frequency_domain
    assert fd is not None and fd["lf_hf_ratio"] > 1.0


@pytest.mark.parametrize(("fn", "n"), [(time_domain_hrv, 1), (nonlinear_hrv, 2), (frequency_domain_hrv, 5)])
def test_insufficient_beats(fn, n: int) -> None:
    with pytest.raises(InsufficientBeatsError):
        fn(np.full(n, 800.0))


def test_rhythm_flags() -> None:
    def flags(hr: float) -> list[str]:
        s = simulate_ecg(duration=60, heart_rate=hr, seed=0)
        return analyze(s.signal, s.fs).rhythm_flags

    assert any("brady" in f for f in flags(45))
    assert any("tachy" in f for f in flags(130))
    assert flags(75) == []


def test_irregular_rhythm_flag() -> None:
    syn = simulate_ecg(duration=60, heart_rate=80, lf_amplitude=0.12, hf_amplitude=0.12, seed=1)
    assert any("irregular" in f for f in analyze(syn.signal, syn.fs).rhythm_flags)


def test_short_recording_skips_spectral_hrv(caplog) -> None:
    syn = simulate_ecg(duration=6, seed=0)
    report = analyze(syn.signal, syn.fs)
    assert report.frequency_domain is None
    assert report.time_domain is not None
    assert "skipped" in caplog.text
