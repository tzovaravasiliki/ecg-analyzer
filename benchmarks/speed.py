"""Throughput of the offline and streaming detectors on synthetic data.

python benchmarks/speed.py
"""

from __future__ import annotations

import time

from ecg_analyzer import analyze, detect_r_peaks, detect_streaming, simulate_ecg


def bench(name: str, fn, seconds: float) -> None:  # type: ignore[no-untyped-def]
    best = min(_time(fn) for _ in range(3))
    print(f"{name:<28} {best * 1000:8.1f} ms   {seconds / best:8.0f}x real time")


def _time(fn) -> float:  # type: ignore[no-untyped-def]
    t = time.perf_counter()
    fn()
    return time.perf_counter() - t


if __name__ == "__main__":
    minutes = 30
    ecg = simulate_ecg(duration=minutes * 60, heart_rate=75, noise_std=0.04, seed=0)
    print(f"{minutes}-minute recording at {ecg.fs:.0f} Hz ({ecg.signal.size:,} samples)\n")
    bench("offline Pan-Tompkins", lambda: detect_r_peaks(ecg.signal, ecg.fs), minutes * 60)
    bench("streaming (0.1 s chunks)", lambda: detect_streaming(ecg.signal, ecg.fs, chunk_s=0.1), minutes * 60)
    bench("full analyze() pipeline", lambda: analyze(ecg.signal, ecg.fs), minutes * 60)
