"""Heart rate and heart-rate-variability (HRV) metrics.

Definitions follow the Task Force of the ESC and NASPE (1996), *Heart rate variability:
standards of measurement, physiological interpretation and clinical use*.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
from scipy import interpolate
from scipy import signal as sps

from ._types import ArrayLike, FloatArray
from .exceptions import InsufficientBeatsError

__all__ = [
    "FrequencyDomainHRV",
    "HeartRate",
    "NonlinearHRV",
    "TimeDomainHRV",
    "frequency_domain_hrv",
    "heart_rate",
    "nonlinear_hrv",
    "rr_intervals",
    "time_domain_hrv",
]

_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")  # noqa: B009  numpy 2.x / 1.x


class HeartRate(TypedDict):
    mean_bpm: float
    min_bpm: float
    max_bpm: float


class TimeDomainHRV(TypedDict):
    mean_nn_ms: float
    sdnn_ms: float
    rmssd_ms: float
    pnn50_pct: float


class FrequencyDomainHRV(TypedDict):
    lf_ms2: float
    hf_ms2: float
    lf_hf_ratio: float
    freqs: FloatArray
    psd: FloatArray


class NonlinearHRV(TypedDict):
    sd1_ms: float
    sd2_ms: float
    sd1_sd2_ratio: float


def rr_intervals(r_peaks: ArrayLike, fs: float, clean: bool = True) -> FloatArray:
    """RR intervals in milliseconds.

    With ``clean=True`` physiologically implausible intervals (<300 ms or >2000 ms) and
    ectopic-like jumps (>20 % from a 5-beat running median) are removed.
    """
    rr = np.diff(np.asarray(r_peaks, dtype=np.float64)) / fs * 1000.0
    if not clean or rr.size == 0:
        return rr
    rr = rr[(rr > 300) & (rr < 2000)]
    if rr.size >= 5:
        med = sps.medfilt(rr, 5)
        rr = rr[np.abs(rr - med) <= 0.2 * med]
    return rr


def heart_rate(r_peaks: ArrayLike, fs: float) -> HeartRate:
    """Mean, minimum and maximum instantaneous heart rate in bpm (NaN if no beats)."""
    rr = rr_intervals(r_peaks, fs)
    if rr.size == 0:
        nan = float("nan")
        return {"mean_bpm": nan, "min_bpm": nan, "max_bpm": nan}
    hr = 60000.0 / rr
    return {"mean_bpm": float(np.mean(hr)), "min_bpm": float(np.min(hr)), "max_bpm": float(np.max(hr))}


def time_domain_hrv(rr_ms: ArrayLike) -> TimeDomainHRV:
    """Mean NN, SDNN, RMSSD (ms) and pNN50 (%).

    Raises:
        InsufficientBeatsError: With fewer than two RR intervals.

    Example:
        >>> time_domain_hrv([800, 850, 800, 900, 800])["pnn50_pct"]
        50.0
    """
    rr = np.asarray(rr_ms, dtype=np.float64)
    if rr.size < 2:
        raise InsufficientBeatsError("need at least two RR intervals")
    diff = np.diff(rr)
    return {
        "mean_nn_ms": float(np.mean(rr)),
        "sdnn_ms": float(np.std(rr, ddof=1)),
        "rmssd_ms": float(np.sqrt(np.mean(diff**2))),
        "pnn50_pct": float(100.0 * np.mean(np.abs(diff) > 50.0)),
    }


def nonlinear_hrv(rr_ms: ArrayLike) -> NonlinearHRV:
    """Poincaré descriptors SD1 (short-term) and SD2 (long-term) in ms."""
    rr = np.asarray(rr_ms, dtype=np.float64)
    if rr.size < 3:
        raise InsufficientBeatsError("need at least three RR intervals")
    sd1 = float(np.std(np.diff(rr), ddof=1) / np.sqrt(2))
    sd2 = float(np.sqrt(max(2 * np.var(rr, ddof=1) - sd1**2, 0.0)))
    return {"sd1_ms": sd1, "sd2_ms": sd2, "sd1_sd2_ratio": sd1 / sd2 if sd2 > 0 else float("nan")}


def frequency_domain_hrv(rr_ms: ArrayLike, resample_hz: float = 4.0) -> FrequencyDomainHRV:
    """LF (0.04-0.15 Hz) and HF (0.15-0.4 Hz) power via Welch's method.

    The RR tachogram is cubic-spline resampled onto an even grid and detrended first.

    Raises:
        InsufficientBeatsError: With fewer than ten RR intervals.
    """
    rr = np.asarray(rr_ms, dtype=np.float64)
    if rr.size < 10:
        raise InsufficientBeatsError("need at least 10 RR intervals for spectral HRV")
    t = np.cumsum(rr) / 1000.0
    t -= t[0]
    grid = np.arange(0, t[-1], 1.0 / resample_hz)
    rr_even = sps.detrend(interpolate.CubicSpline(t, rr)(grid))

    nperseg = min(len(rr_even), int(64 * resample_hz))
    f, pxx = sps.welch(rr_even, fs=resample_hz, nperseg=nperseg)

    def band(lo: float, hi: float) -> float:
        m = (f >= lo) & (f < hi)
        return float(_trapz(pxx[m], f[m])) if m.any() else 0.0

    lf, hf = band(0.04, 0.15), band(0.15, 0.40)
    return {
        "lf_ms2": lf,
        "hf_ms2": hf,
        "lf_hf_ratio": lf / hf if hf > 0 else float("nan"),
        "freqs": np.asarray(f, dtype=np.float64),
        "psd": np.asarray(pxx, dtype=np.float64),
    }
