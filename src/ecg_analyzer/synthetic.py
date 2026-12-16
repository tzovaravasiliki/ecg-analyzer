"""Synthetic ECG generator with ground-truth R peaks.

Each beat is a sum of five Gaussian waves (P, Q, R, S, T), in the spirit of
McSharry et al. (2003), *A dynamical model for generating synthetic electrocardiogram
signals*. RR intervals are modulated by respiratory sinus arrhythmia (HF, 0.25 Hz) and
Mayer waves (LF, 0.1 Hz), so the signal has a realistic HRV spectrum.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._types import FloatArray, IntArray
from .exceptions import InvalidParameterError

__all__ = ["SyntheticECG", "simulate_ecg"]

# (name, offset from R in s, amplitude in mV, width in s)
_WAVES: tuple[tuple[str, float, float, float], ...] = (
    ("P", -0.20, 0.15, 0.025),
    ("Q", -0.035, -0.12, 0.010),
    ("R", 0.0, 1.20, 0.012),
    ("S", 0.035, -0.25, 0.012),
    ("T", 0.28, 0.30, 0.045),
)


@dataclass(frozen=True)
class SyntheticECG:
    """A simulated recording and its true R-peak sample indices."""

    signal: FloatArray
    fs: float
    r_peaks: IntArray

    @property
    def time(self) -> FloatArray:
        """Time axis in seconds."""
        return np.arange(self.signal.size, dtype=np.float64) / self.fs


def _rr_series(n_beats: int, mean_hr: float, lf: float, hf: float, rng: np.random.Generator) -> FloatArray:
    mean_rr = 60.0 / mean_hr
    t = np.cumsum(np.full(n_beats, mean_rr))
    rr = (
        mean_rr
        + lf * np.sin(2 * np.pi * 0.10 * t + rng.uniform(0, 2 * np.pi))
        + hf * np.sin(2 * np.pi * 0.25 * t + rng.uniform(0, 2 * np.pi))
        + rng.normal(0, 0.01, n_beats)
    )
    return np.asarray(np.clip(rr, 0.3, 2.0), dtype=np.float64)


def simulate_ecg(
    duration: float = 60.0,
    fs: float = 360.0,
    heart_rate: float = 70.0,
    lf_amplitude: float = 0.03,
    hf_amplitude: float = 0.04,
    noise_std: float = 0.02,
    baseline_wander: float = 0.15,
    powerline: float = 0.0,
    powerline_freq: float = 50.0,
    seed: int | None = 0,
) -> SyntheticECG:
    """Generate a synthetic single-lead ECG.

    Args:
        duration: Length of the recording in seconds.
        fs: Sampling frequency in Hz (MIT-BIH uses 360 Hz).
        heart_rate: Mean heart rate in bpm.
        lf_amplitude: RR modulation (s) at 0.1 Hz (Mayer waves, LF band).
        hf_amplitude: RR modulation (s) at 0.25 Hz (respiration, HF band).
        noise_std: Standard deviation of white noise in mV.
        baseline_wander: Amplitude in mV of slow respiratory baseline drift.
        powerline: Amplitude in mV of mains interference.
        powerline_freq: Mains frequency in Hz.
        seed: RNG seed; ``None`` for a random recording.

    Returns:
        The simulated signal with ground-truth R-peak indices.

    Raises:
        InvalidParameterError: If ``duration``, ``fs`` or ``heart_rate`` is not positive.

    Example:
        >>> ecg = simulate_ecg(duration=10, heart_rate=60, seed=1)
        >>> ecg.signal.shape
        (3600,)
    """
    if duration <= 0 or fs <= 0 or heart_rate <= 0:
        raise InvalidParameterError("duration, fs and heart_rate must be positive")

    rng = np.random.default_rng(seed)
    n = round(duration * fs)
    t = np.arange(n) / fs

    n_beats = int(duration * heart_rate / 60.0 * 1.5) + 5
    rr = _rr_series(n_beats, heart_rate, lf_amplitude, hf_amplitude, rng)
    r_times = 0.5 + np.concatenate([[0.0], np.cumsum(rr)])
    r_times = r_times[r_times < duration - 0.5]

    ecg = np.zeros(n)
    for rt, rr_i in zip(r_times, np.append(rr, rr[-1])[: r_times.size], strict=True):
        scale = np.sqrt(rr_i / (60.0 / heart_rate))  # QT adapts to rate (Bazett-like)
        amp_jitter = 1.0 + rng.normal(0, 0.03)
        for name, off, amp, width in _WAVES:
            centre = rt + (off * scale if name == "T" else off)
            lo = max(0, int((centre - 5 * width) * fs))
            hi = min(n, int((centre + 5 * width) * fs) + 1)
            tt = t[lo:hi]
            ecg[lo:hi] += amp * amp_jitter * np.exp(-0.5 * ((tt - centre) / width) ** 2)

    ecg += baseline_wander * np.sin(2 * np.pi * 0.25 * t + rng.uniform(0, 2 * np.pi))
    ecg += powerline * np.sin(2 * np.pi * powerline_freq * t)
    ecg += rng.normal(0, noise_std, n)

    r_idx = np.round(r_times * fs).astype(np.int64)
    return SyntheticECG(signal=ecg.astype(np.float64), fs=float(fs), r_peaks=r_idx)
