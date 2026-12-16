"""Beat-detection scoring against reference annotations (ANSI/AAMI EC57 style)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ._types import ArrayLike

__all__ = ["DetectionScore", "evaluate_detection"]


@dataclass(frozen=True)
class DetectionScore:
    """True/false positives, false negatives and the derived metrics."""

    tp: int
    fp: int
    fn: int
    mean_abs_error_ms: float

    @property
    def sensitivity(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def ppv(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def f1(self) -> float:
        s, p = self.sensitivity, self.ppv
        return 2 * s * p / (s + p) if s + p else 0.0

    def to_dict(self) -> dict[str, float]:
        d: dict[str, float] = dict(asdict(self))
        d.update(sensitivity=self.sensitivity, ppv=self.ppv, f1=self.f1)
        return d


def evaluate_detection(detected: ArrayLike, reference: ArrayLike, fs: float, tolerance: float = 0.15) -> DetectionScore:
    """Match detections to reference beats one-to-one within ``tolerance`` seconds.

    Uses a greedy nearest-neighbour matching on sorted indices, O((n + m) log m).

    Example:
        >>> evaluate_detection([100, 500, 900], [100, 505, 1300], fs=100, tolerance=0.1).f1
        0.6666666666666666
    """
    tol = int(tolerance * fs)
    ref = np.sort(np.asarray(reference, dtype=np.int64))
    det = np.sort(np.asarray(detected, dtype=np.int64))
    used = np.zeros(det.size, dtype=bool)
    errors: list[int] = []
    for r in ref:
        j = int(np.searchsorted(det, r))
        options = [k for k in (j - 1, j) if 0 <= k < det.size and not used[k] and abs(det[k] - r) <= tol]
        if options:
            best = min(options, key=lambda k: abs(int(det[k]) - int(r)))
            used[best] = True
            errors.append(abs(int(det[best]) - int(r)))
    tp = len(errors)
    mae = float(np.mean(errors)) / fs * 1000 if errors else float("nan")
    return DetectionScore(tp=tp, fp=int(det.size - tp), fn=int(ref.size - tp), mean_abs_error_ms=mae)
