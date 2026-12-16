import numpy as np
import pytest

from ecg_analyzer import StreamingDetector, detect_r_peaks, detect_streaming, evaluate_detection, simulate_ecg


@pytest.mark.parametrize("hr", [45, 72, 150])
def test_streaming_matches_ground_truth(hr: float) -> None:
    syn = simulate_ecg(duration=90, heart_rate=hr, noise_std=0.05, baseline_wander=0.5, seed=8)
    score = evaluate_detection(detect_streaming(syn.signal, syn.fs), syn.r_peaks, syn.fs)
    assert score.sensitivity >= 0.99
    assert score.ppv >= 0.99
    assert score.mean_abs_error_ms < 15


@pytest.mark.parametrize("chunk_s", [0.01, 0.1, 1.0, 7.3])
def test_result_independent_of_chunk_size(ecg_60s, chunk_s: float) -> None:
    ref = detect_streaming(ecg_60s.signal, ecg_60s.fs, chunk_s=0.25)
    got = detect_streaming(ecg_60s.signal, ecg_60s.fs, chunk_s=chunk_s)
    np.testing.assert_array_equal(got, ref)


def test_streaming_agrees_with_offline(ecg_60s) -> None:
    offline = detect_r_peaks(ecg_60s.signal, ecg_60s.fs).r_peaks
    online = detect_streaming(ecg_60s.signal, ecg_60s.fs)
    assert evaluate_detection(online, offline, ecg_60s.fs, tolerance=0.05).f1 >= 0.99


def test_beats_are_emitted_within_latency(ecg_60s) -> None:
    det = StreamingDetector(ecg_60s.fs)
    step = int(0.05 * ecg_60s.fs)
    worst = 0.0
    for i in range(0, ecg_60s.signal.size, step):
        now = i + step
        for p in det.update(ecg_60s.signal[i:now]):
            if p > 3 * ecg_60s.fs:  # after the learning period
                worst = max(worst, (now - p) / ecg_60s.fs)
    assert 0 < worst <= det.latency + 0.06


def test_short_stream_is_flushed() -> None:
    syn = simulate_ecg(duration=1.8, heart_rate=90, seed=1)
    det = StreamingDetector(syn.fs)
    assert det.update(syn.signal) == []  # still learning
    assert len(det.flush()) >= 1
    assert det.flush() == []


def test_reset_and_empty_input(ecg_60s) -> None:
    det = StreamingDetector(ecg_60s.fs)
    assert det.update([]) == []
    first = [p for i in range(0, 7200, 360) for p in det.update(ecg_60s.signal[i : i + 360])]
    det.reset()
    second = [p for i in range(0, 7200, 360) for p in det.update(ecg_60s.signal[i : i + 360])]
    assert first == second and first


def test_memory_is_bounded() -> None:
    det = StreamingDetector(360)
    det.update(np.zeros(360 * 600))
    assert det._bp.buf.size < 2 * 360
    assert det._mwi_tail.size <= 2 * det._look + 1
