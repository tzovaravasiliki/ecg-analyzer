"""Real-time (causal) Pan-Tompkins detector.

:class:`StreamingDetector` consumes samples in chunks of any size, as they would arrive
from a wearable or a serial port, and emits R peaks with a fixed, bounded latency.
Only causal operations are used, and memory is constant (ring buffers of about 1.5 s).

Pipeline per chunk (vectorised with NumPy, stateful across chunks):

1. causal 2nd-order Butterworth band-pass 5-15 Hz (``sosfilt`` with carried state)
2. five-point derivative from the original paper, ``(2x[n] + x[n-1] - x[n-3] - 2x[n-4]) / 8``
3. squaring and moving-window integration (running sum over carried history)
4. local-maximum picking with a look-ahead of ``refractory`` seconds
5. the same adaptive thresholds, T-wave test and search-back as the offline detector

The first ``learning_period`` seconds are buffered to initialise the thresholds and are
then classified, so early beats are not lost.

Example:
    >>> from ecg_analyzer import simulate_ecg
    >>> ecg = simulate_ecg(duration=20, heart_rate=60)
    >>> det = StreamingDetector(fs=ecg.fs)
    >>> peaks = []
    >>> for chunk in np.array_split(ecg.signal, 40):  # 0.5 s chunks
    ...     peaks.extend(det.update(chunk))
    >>> peaks.extend(det.flush())
    >>> len(peaks) == len(ecg.r_peaks)
    True
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy import signal as sps
from scipy.ndimage import maximum_filter1d

from ._types import ArrayLike, FloatArray, IntArray
from .detection import DetectorConfig, ThresholdState

__all__ = ["StreamingDetector", "detect_streaming"]


@dataclass
class _Candidate:
    index: int  # global sample index in the integrated signal
    value: float


class _History:
    """Fixed-length buffer of the most recent samples, addressable by global index."""

    def __init__(self, length: int) -> None:
        self.buf: FloatArray = np.zeros(length)
        self.end = 0  # global index one past the newest sample

    def extend(self, x: FloatArray) -> None:
        n = self.buf.size
        if x.size >= n:
            self.buf = x[-n:].copy()
        else:
            self.buf = np.concatenate([self.buf[x.size :], x])
        self.end += x.size

    def window(self, start: int, stop: int) -> tuple[FloatArray, int]:
        """Samples in the global range [start, stop), clipped to what is still stored."""
        first = self.end - self.buf.size
        start, stop = max(start, first, 0), min(stop, self.end)
        if stop <= start:
            return np.empty(0), start
        return self.buf[start - first : stop - first], start


class StreamingDetector:
    """Causal, chunk-based Pan-Tompkins R-peak detector with constant memory.

    Args:
        fs: Sampling frequency in Hz.
        config: Detector parameters shared with the offline detector.

    Attributes:
        latency: Worst-case delay in seconds between an R peak and its emission.
    """

    def __init__(self, fs: float, config: DetectorConfig | None = None) -> None:
        self.fs = float(fs)
        self.cfg = config or DetectorConfig()
        nyq = self.fs / 2
        lo, hi = self.cfg.band
        self._sos = sps.butter(2, [lo / nyq, min(hi, 0.95 * nyq) / nyq], btype="band", output="sos")
        self._zi = sps.sosfilt_zi(self._sos) * 0.0
        self._win = max(1, int(self.cfg.integration_window * self.fs))
        self._look = max(1, int(self.cfg.refractory * self.fs))
        self._refractory = self._look

        # group delay of the causal band-pass at the QRS centre frequency
        centre = float(np.sqrt(lo * hi))
        _, gd = sps.group_delay(sps.sos2tf(self._sos), w=[centre], fs=self.fs)
        self._bp_delay = round(float(gd[0]))

        self.latency = (self._look + self._win + self._bp_delay) / self.fs
        self._reset_state()

    def _reset_state(self) -> None:
        keep = int(1.5 * self.fs) + self._win
        self._bp_tail: FloatArray = np.zeros(4)  # for the 5-point derivative
        self._sq_tail: FloatArray = np.zeros(self._win - 1)  # for the integrator
        self._mwi_tail: FloatArray = np.zeros(0)  # look-back for peak picking
        self._mwi_tail_start = 0
        self._zi = sps.sosfilt_zi(self._sos) * 0.0
        self._bp = _History(keep)
        self._deriv = _History(keep)
        self._n = 0
        self._state: ThresholdState | None = None
        self._learn_sum = 0.0
        self._learn_count = 0
        self._learn_max = 0.0
        self._pending: list[_Candidate] = []  # candidates seen during learning
        self._rejected: deque[_Candidate] = deque(maxlen=64)
        self._last_qrs: int | None = None
        self._last_slope = 0.0

    # ----------------------------------------------------------------- public API
    def update(self, samples: ArrayLike) -> list[int]:
        """Feed new samples; return R peaks (global sample indices) confirmed so far."""
        x = np.asarray(samples, dtype=np.float64).ravel()
        if x.size == 0:
            return []
        max_chunk = int(0.5 * self.fs)  # keep look-back buffers valid for large inputs
        if x.size > max_chunk:
            return [p for i in range(0, x.size, max_chunk) for p in self.update(x[i : i + max_chunk])]
        bp, self._zi = sps.sosfilt(self._sos, x, zi=self._zi)
        bp = np.asarray(bp, dtype=np.float64)

        ext = np.concatenate([self._bp_tail, bp])
        deriv = (2 * ext[4:] + ext[3:-1] - ext[1:-3] - 2 * ext[:-4]) * (self.fs / 8.0)
        self._bp_tail = ext[-4:]

        sq_ext = np.concatenate([self._sq_tail, deriv**2])
        csum = np.concatenate([[0.0], np.cumsum(sq_ext)])
        mwi = (csum[self._win :] - csum[: -self._win]) / self._win
        self._sq_tail = sq_ext[len(sq_ext) - (self._win - 1) :] if self._win > 1 else np.zeros(0)

        self._bp.extend(bp)
        self._deriv.extend(deriv)
        self._n += x.size
        if self._state is None and mwi.size:
            self._learn_sum += float(mwi.sum())
            self._learn_count += mwi.size
            self._learn_max = max(self._learn_max, float(mwi.max()))

        out: list[int] = []
        for cand in self._pick_peaks(mwi):
            out.extend(self._classify(cand))
        return out

    def flush(self) -> list[int]:
        """Process any buffered learning-phase candidates at the end of a short stream."""
        if self._state is None and self._pending:
            return self._finish_learning()
        return []

    def reset(self) -> None:
        """Forget all state, e.g. after a lead-off event."""
        self._reset_state()

    # ---------------------------------------------------------------- internals
    def _pick_peaks(self, mwi: FloatArray) -> list[_Candidate]:
        """Local maxima of the integrated signal, confirmed after ``refractory`` look-ahead."""
        ext = np.concatenate([self._mwi_tail, mwi])
        start = self._mwi_tail_start
        d = self._look
        found: list[_Candidate] = []
        if ext.size > 2 * d:
            mx = maximum_filter1d(ext, size=2 * d + 1, mode="nearest")
            centres = np.arange(d, ext.size - d)
            ok = (ext[centres] == mx[centres]) & (ext[centres] > ext[centres - 1]) & (ext[centres] > 0)
            for c in centres[ok]:
                found.append(_Candidate(index=start + int(c), value=float(ext[c])))
            cut = ext.size - 2 * d
            self._mwi_tail, self._mwi_tail_start = ext[cut:], start + cut
        else:
            self._mwi_tail = ext
        return found

    def _locate_r(self, cand_index: int) -> int:
        """Map an integrator peak to the R peak in the input signal."""
        lo = cand_index - self._win - self._look // 2
        seg, s0 = self._bp.window(lo, cand_index + 1)
        if seg.size == 0:
            return max(0, cand_index - self._win // 2 - self._bp_delay)
        return max(0, s0 + int(np.argmax(np.abs(seg))) - self._bp_delay)

    def _slope(self, cand_index: int) -> float:
        seg, _ = self._deriv.window(cand_index - self._win, cand_index + 1)
        return float(np.max(np.abs(seg))) if seg.size else 0.0

    def _classify(self, cand: _Candidate) -> list[int]:
        if self._state is None:
            self._pending.append(cand)
            if cand.index >= self.cfg.learning_period * self.fs:
                return self._finish_learning()
            return []
        return self._decide(cand)

    def _finish_learning(self) -> list[int]:
        mean = self._learn_sum / max(1, self._learn_count)
        self._state = ThresholdState(spki=0.25 * self._learn_max, npki=0.5 * mean)
        out: list[int] = []
        for c in self._pending:
            out.extend(self._decide(c))
        self._pending.clear()
        return out

    def _decide(self, cand: _Candidate) -> list[int]:
        st = self._state
        assert st is not None
        out: list[int] = []

        # search-back before considering the new candidate
        if self._last_qrs is not None and cand.index - self._last_qrs > self.cfg.searchback_factor * st.rr_average(
            int(self.fs)
        ):
            pool = [c for c in self._rejected if c.index > self._last_qrs + self._refractory]
            if pool:
                best = max(pool, key=lambda c: c.value)
                if best.value > st.threshold2:
                    self._accept(best, searchback=True)
                    out.append(self._locate_r(best.index))
                    self._rejected.clear()

        is_qrs = False
        if cand.value > st.threshold1:
            if self._last_qrs is not None and cand.index - self._last_qrs < self.cfg.t_wave_window * self.fs:
                is_qrs = self._slope(cand.index) > 0.5 * self._last_slope
            else:
                is_qrs = True
        if is_qrs:
            self._accept(cand)
            out.append(self._locate_r(cand.index))
        else:
            st.noise_peak(cand.value)
            self._rejected.append(cand)
        return out

    def _accept(self, cand: _Candidate, searchback: bool = False) -> None:
        st = self._state
        assert st is not None
        if self._last_qrs is not None:
            st.rr_history.append(cand.index - self._last_qrs)
        self._last_qrs = cand.index
        self._last_slope = self._slope(cand.index)
        st.signal_peak(cand.value, searchback=searchback)


def detect_streaming(x: ArrayLike, fs: float, chunk_s: float = 0.25, config: DetectorConfig | None = None) -> IntArray:
    """Convenience wrapper: run :class:`StreamingDetector` over a whole array in chunks."""
    sig = np.asarray(x, dtype=np.float64)
    det = StreamingDetector(fs, config)
    step = max(1, int(chunk_s * fs))
    peaks: list[int] = []
    for i in range(0, sig.size, step):
        peaks.extend(det.update(sig[i : i + step]))
    peaks.extend(det.flush())
    return np.asarray(sorted(set(peaks)), dtype=np.int64)
