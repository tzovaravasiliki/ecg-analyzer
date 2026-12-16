"""End-to-end analysis: filter -> detect -> metrics, returned as one report object."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ._types import ArrayLike, FloatArray, IntArray
from .detection import DetectorConfig, detect_r_peaks
from .exceptions import InsufficientBeatsError
from .filters import bandpass, notch, remove_baseline
from .hrv import (
    FrequencyDomainHRV,
    HeartRate,
    NonlinearHRV,
    TimeDomainHRV,
    frequency_domain_hrv,
    heart_rate,
    nonlinear_hrv,
    rr_intervals,
    time_domain_hrv,
)

__all__ = ["ECGReport", "analyze"]

log = logging.getLogger(__name__)


@dataclass
class ECGReport:
    """Everything :func:`analyze` computed for one recording."""

    fs: float
    raw: FloatArray
    clean: FloatArray
    r_peaks: IntArray
    rr_ms: FloatArray
    heart_rate: HeartRate
    time_domain: TimeDomainHRV | None = None
    frequency_domain: FrequencyDomainHRV | None = None
    nonlinear: NonlinearHRV | None = None
    rhythm_flags: list[str] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return self.raw.size / self.fs

    def summary(self) -> dict[str, Any]:
        """Flat, JSON-serialisable dictionary of all scalar results."""
        out: dict[str, Any] = {
            "fs_hz": self.fs,
            "duration_s": round(self.duration_s, 2),
            "beats_detected": int(self.r_peaks.size),
        }
        sections: list[dict[str, Any]] = [dict(self.heart_rate)]
        if self.time_domain:
            sections.append(dict(self.time_domain))
        if self.nonlinear:
            sections.append(dict(self.nonlinear))
        if self.frequency_domain:
            sections.append({k: v for k, v in self.frequency_domain.items() if k not in ("freqs", "psd")})
        for sec in sections:
            for k, v in sec.items():
                out[k] = None if isinstance(v, float) and math.isnan(v) else round(float(v), 3)
        out["rhythm_flags"] = self.rhythm_flags
        return out

    def to_json(self, path: str | Path | None = None) -> str:
        """Serialise :meth:`summary`; also write it to ``path`` if given."""
        text = json.dumps(self.summary(), indent=2)
        if path is not None:
            Path(path).write_text(text + "\n")
        return text


def rhythm_flags(hr: HeartRate, td: TimeDomainHRV | None) -> list[str]:
    """Simple rule-based screening flags. Not a diagnosis."""
    flags: list[str] = []
    m = hr["mean_bpm"]
    if np.isfinite(m):
        if m < 60:
            flags.append("bradycardia (mean HR < 60 bpm)")
        elif m > 100:
            flags.append("tachycardia (mean HR > 100 bpm)")
    if td and td["mean_nn_ms"] > 0 and td["sdnn_ms"] / td["mean_nn_ms"] > 0.15:
        flags.append("highly irregular RR intervals (CV > 15%) - review for arrhythmia")
    return flags


def analyze(
    x: ArrayLike,
    fs: float,
    powerline_freq: float | None = 50.0,
    config: DetectorConfig | None = None,
) -> ECGReport:
    """Run the full pipeline on a single-lead ECG.

    Args:
        x: ECG samples in mV.
        fs: Sampling frequency in Hz.
        powerline_freq: Mains frequency to notch out (50 Europe, 60 US), or ``None``.
        config: Optional detector parameters.

    Example:
        >>> from ecg_analyzer import simulate_ecg
        >>> ecg = simulate_ecg(duration=60, heart_rate=75)
        >>> round(analyze(ecg.signal, ecg.fs).heart_rate["mean_bpm"])
        75
    """
    raw = np.asarray(x, dtype=np.float64)
    clean = remove_baseline(raw, fs)
    if powerline_freq:
        clean = notch(clean, fs, powerline_freq)
    clean = bandpass(clean, fs, 0.5, 40.0)

    det = detect_r_peaks(clean, fs, config)
    rr = rr_intervals(det.r_peaks, fs)
    hr = heart_rate(det.r_peaks, fs)

    def attempt(fn: Any) -> Any:
        try:
            return fn(rr)
        except InsufficientBeatsError as exc:
            log.warning("%s skipped: %s", fn.__name__, exc)
            return None

    td: TimeDomainHRV | None = attempt(time_domain_hrv)
    return ECGReport(
        fs=float(fs),
        raw=raw,
        clean=clean,
        r_peaks=det.r_peaks,
        rr_ms=rr,
        heart_rate=hr,
        time_domain=td,
        frequency_domain=attempt(frequency_domain_hrv),
        nonlinear=attempt(nonlinear_hrv),
        rhythm_flags=rhythm_flags(hr, td),
    )
