"""Offline R-peak detection with the Pan-Tompkins algorithm.

Pan, J. & Tompkins, W. J. (1985). *A real-time QRS detection algorithm.*
IEEE Transactions on Biomedical Engineering, 32(3), 230-236.

Stages: band-pass (5-15 Hz) -> derivative -> squaring -> moving-window integration
-> adaptive dual thresholds with search-back and T-wave discrimination.

For sample-by-sample (causal) detection see :mod:`ecg_analyzer.streaming`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from scipy import signal as sps

from ._types import ArrayLike, FloatArray, IntArray
from .exceptions import InvalidParameterError, SignalTooShortError

__all__ = ["DetectorConfig", "PanTompkinsResult", "ThresholdState", "detect_r_peaks"]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DetectorConfig:
    """Tunable parameters of the Pan-Tompkins detector (defaults follow the 1985 paper)."""

    band: tuple[float, float] = (5.0, 15.0)
    """QRS band-pass corner frequencies in Hz."""
    integration_window: float = 0.150
    """Moving-window integration length in seconds."""
    refractory: float = 0.200
    """Minimum time between two beats in seconds."""
    t_wave_window: float = 0.360
    """Candidates closer than this to the previous beat get the T-wave slope test."""
    searchback_factor: float = 1.66
    """Search back when no beat is found within this multiple of the average RR."""
    learning_period: float = 2.0
    """Seconds of signal used to initialise the thresholds."""

    def __post_init__(self) -> None:
        lo, hi = self.band
        if not 0 < lo < hi:
            raise InvalidParameterError(f"invalid band {self.band}")
        for name in ("integration_window", "refractory", "t_wave_window", "learning_period"):
            if getattr(self, name) <= 0:
                raise InvalidParameterError(f"{name} must be positive")
        if self.searchback_factor <= 1:
            raise InvalidParameterError("searchback_factor must be > 1")


@dataclass
class ThresholdState:
    """Running signal/noise peak estimates shared by the batch and streaming detectors."""

    spki: float
    npki: float
    rr_history: list[int] = field(default_factory=list)

    @property
    def threshold1(self) -> float:
        return self.npki + 0.25 * (self.spki - self.npki)

    @property
    def threshold2(self) -> float:
        return 0.5 * self.threshold1

    def rr_average(self, default: int) -> int:
        return int(np.mean(self.rr_history[-8:])) if self.rr_history else default

    def signal_peak(self, value: float, searchback: bool = False) -> None:
        self.spki = 0.25 * value + 0.75 * self.spki if searchback else 0.125 * value + 0.875 * self.spki

    def noise_peak(self, value: float) -> None:
        self.npki = 0.125 * value + 0.875 * self.npki


@dataclass(frozen=True)
class PanTompkinsResult:
    """Output of :func:`detect_r_peaks`, including intermediate signals for plotting."""

    r_peaks: IntArray
    filtered: FloatArray
    integrated: FloatArray
    thresholds: FloatArray


def _qrs_bandpass(x: FloatArray, fs: float, band: tuple[float, float]) -> FloatArray:
    nyq = fs / 2
    sos = sps.butter(2, [band[0] / nyq, min(band[1], 0.95 * nyq) / nyq], btype="band", output="sos")
    return np.asarray(sps.sosfiltfilt(sos, x), dtype=np.float64)


def _max_slope(deriv: FloatArray, idx: int, win: int) -> float:
    return float(np.max(np.abs(deriv[max(0, idx - win) : idx + 1])))


def detect_r_peaks(x: ArrayLike, fs: float, config: DetectorConfig | None = None) -> PanTompkinsResult:
    """Detect R peaks in a single-lead ECG (offline, zero-phase).

    Args:
        x: Raw or pre-filtered ECG samples.
        fs: Sampling frequency in Hz.
        config: Detector parameters; defaults to :class:`DetectorConfig`.

    Returns:
        R-peak sample indices plus the intermediate signals.

    Raises:
        SignalTooShortError: If the signal is shorter than one second.

    Example:
        >>> from ecg_analyzer import simulate_ecg
        >>> ecg = simulate_ecg(duration=10, heart_rate=60)
        >>> len(detect_r_peaks(ecg.signal, ecg.fs).r_peaks)
        9
    """
    cfg = config or DetectorConfig()
    sig = np.asarray(x, dtype=np.float64)
    if sig.size < fs:
        raise SignalTooShortError("signal shorter than one second")

    filt = _qrs_bandpass(sig, fs, cfg.band)
    deriv = np.gradient(filt) * fs
    win = max(1, int(cfg.integration_window * fs))
    integrated = np.convolve(deriv**2, np.ones(win) / win, mode="same")

    min_dist = int(cfg.refractory * fs)
    cand, _ = sps.find_peaks(integrated, distance=min_dist)

    init = integrated[: int(cfg.learning_period * fs)]
    state = ThresholdState(spki=0.25 * float(init.max()), npki=0.5 * float(init.mean()))

    qrs: list[int] = []
    thresholds: list[float] = []

    for i, p in enumerate(cand):
        val = float(integrated[p])
        is_qrs = False
        if val > state.threshold1:
            if qrs and p - qrs[-1] < int(cfg.t_wave_window * fs):
                is_qrs = _max_slope(deriv, p, win) > 0.5 * _max_slope(deriv, qrs[-1], win)
            else:
                is_qrs = True

        if is_qrs:
            if qrs:
                state.rr_history.append(int(p - qrs[-1]))
            qrs.append(int(p))
            thresholds.append(state.threshold1)
            state.signal_peak(val)
        else:
            state.noise_peak(val)

        # Search back for a missed beat with the lower threshold
        if qrs and i + 1 < cand.size and cand[i + 1] - qrs[-1] > cfg.searchback_factor * state.rr_average(int(fs)):
            window = cand[(cand > qrs[-1] + min_dist) & (cand < cand[i + 1])]
            if window.size:
                best = int(window[np.argmax(integrated[window])])
                if integrated[best] > state.threshold2:
                    log.debug("search-back recovered beat at sample %d", best)
                    state.rr_history.append(best - qrs[-1])
                    qrs.append(best)
                    thresholds.append(state.threshold2)
                    state.signal_peak(float(integrated[best]), searchback=True)

    r_peaks = _refine(qrs, filt, fs, min_dist)
    log.info("detected %d beats in %.1f s", r_peaks.size, sig.size / fs)
    return PanTompkinsResult(
        r_peaks=r_peaks,
        filtered=filt,
        integrated=integrated,
        thresholds=np.asarray(thresholds, dtype=np.float64),
    )


def _refine(qrs: list[int], filt: FloatArray, fs: float, min_dist: int) -> IntArray:
    """Move detections to the |filtered| maximum and enforce the refractory period."""
    half = int(0.075 * fs)
    found: set[int] = set()
    for p in qrs:
        lo, hi = max(0, p - 2 * half), min(filt.size, p + half)
        if hi > lo:
            found.add(lo + int(np.argmax(np.abs(filt[lo:hi]))))
    located = sorted(found)
    keep: list[int] = []
    for v in located:
        if not keep or v - keep[-1] >= min_dist:
            keep.append(v)
        elif abs(filt[v]) > abs(filt[keep[-1]]):
            keep[-1] = v
    return np.asarray(keep, dtype=np.int64)
