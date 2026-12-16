"""Zero-phase filters for ECG pre-processing."""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

from ._types import ArrayLike, FloatArray
from .exceptions import InvalidParameterError

__all__ = ["bandpass", "notch", "remove_baseline"]


def bandpass(x: ArrayLike, fs: float, low: float = 0.5, high: float = 40.0, order: int = 4) -> FloatArray:
    """Zero-phase Butterworth band-pass filter.

    The default 0.5–40 Hz band is the usual monitoring bandwidth. ``high`` is clipped
    to 95 % of the Nyquist frequency.

    Raises:
        InvalidParameterError: If the band is empty or ``low`` is not positive.
    """
    nyq = fs / 2.0
    high = min(high, 0.95 * nyq)
    if not 0 < low < high:
        raise InvalidParameterError(f"need 0 < low < high < fs/2, got low={low}, high={high}")
    sos = sps.butter(order, [low / nyq, high / nyq], btype="band", output="sos")
    return np.asarray(sps.sosfiltfilt(sos, np.asarray(x, dtype=np.float64)), dtype=np.float64)


def remove_baseline(x: ArrayLike, fs: float, window_s: tuple[float, float] = (0.2, 0.6)) -> FloatArray:
    """Remove baseline wander with two cascaded median filters (200 ms, then 600 ms).

    The first filter removes the QRS and P waves, the second the T wave; the result is the
    baseline, which is subtracted. Unlike a high-pass filter this preserves the ST segment.
    """
    arr = np.asarray(x, dtype=np.float64)
    w1 = int(window_s[0] * fs) | 1  # medfilt needs odd kernel sizes
    w2 = int(window_s[1] * fs) | 1
    baseline = sps.medfilt(sps.medfilt(arr, w1), w2)
    return np.asarray(arr - baseline, dtype=np.float64)


def notch(x: ArrayLike, fs: float, freq: float = 50.0, quality: float = 30.0) -> FloatArray:
    """Zero-phase IIR notch for power-line interference (50 Hz in Europe, 60 Hz in the US).

    Returns the input unchanged if ``freq`` is at or above the Nyquist frequency.
    """
    arr = np.asarray(x, dtype=np.float64)
    if freq >= fs / 2:
        return arr.copy()
    b, a = sps.iirnotch(freq, quality, fs)
    return np.asarray(sps.filtfilt(b, a, arr), dtype=np.float64)
