"""Loading ECG recordings from CSV files or PhysioNet (WFDB) records."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._types import FloatArray, IntArray
from .exceptions import ECGError, InvalidParameterError

__all__ = ["Recording", "load_csv", "load_wfdb"]

# MIT-BIH beat annotation symbols (non-beat annotations such as rhythm changes are excluded)
BEAT_SYMBOLS = frozenset("NLRBAaJSVrFejnE/fQ?")


@dataclass(frozen=True)
class Recording:
    """A loaded single-lead recording, with reference beats if available."""

    signal: FloatArray
    fs: float
    annotations: IntArray | None = None
    name: str = "ecg"


def load_csv(path: str | Path, fs: float | None = None, column: int | str = -1) -> Recording:
    """Load a single ECG lead from a CSV file.

    The file may have a header row. If ``fs`` is not given, the first column must be time
    in seconds and the sampling rate is inferred from it. Missing samples are interpolated.

    Raises:
        KeyError: If a named column does not exist.
        InvalidParameterError: If ``fs`` cannot be determined.
    """
    path = Path(path)
    with path.open(newline="") as f:
        first = next(csv.reader(f))
    has_header = any(c.strip() and not _is_number(c) for c in first)
    header = [h.strip() for h in first] if has_header else None

    data = np.genfromtxt(path, delimiter=",", skip_header=1 if has_header else 0, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]

    if isinstance(column, str):
        if header is None or column not in header:
            raise KeyError(f"column {column!r} not found in {path.name}")
        column = header.index(column)
    signal = np.asarray(data[:, column], dtype=np.float64)

    if fs is None:
        if data.shape[1] < 2:
            raise InvalidParameterError("fs not given and no time column to infer it from")
        dt = float(np.median(np.diff(data[:, 0])))
        if dt <= 0:
            raise InvalidParameterError("time column must be increasing")
        fs = 1.0 / dt

    bad = np.isnan(signal)
    if bad.all():
        raise ECGError(f"no numeric samples in column {column} of {path.name}")
    if bad.any():
        idx = np.arange(signal.size)
        signal = np.interp(idx, idx[~bad], signal[~bad])
    return Recording(signal=signal, fs=float(fs), name=path.stem)


def load_wfdb(record: str, channel: int = 0, pn_dir: str | None = None, seconds: float | None = None) -> Recording:
    """Load a PhysioNet record, e.g. ``load_wfdb("100", pn_dir="mitdb")``.

    Needs the optional ``wfdb`` package (``pip install "ecg-analyzer[physionet]"``).
    Beat annotations from the ``atr`` file are returned when present.
    """
    try:
        import wfdb
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError('load_wfdb needs wfdb: pip install "ecg-analyzer[physionet]"') from exc

    sampto = int(seconds * wfdb.rdheader(record, pn_dir=pn_dir).fs) if seconds else None
    rec = wfdb.rdrecord(record, pn_dir=pn_dir, sampto=sampto, channels=[channel])
    signal = np.asarray(rec.p_signal[:, 0], dtype=np.float64)
    ann: IntArray | None = None
    try:
        a = wfdb.rdann(record, "atr", pn_dir=pn_dir, sampto=sampto)
        ann = np.array([s for s, sym in zip(a.sample, a.symbol, strict=True) if sym in BEAT_SYMBOLS], dtype=np.int64)
    except (FileNotFoundError, ValueError, OSError):  # pragma: no cover - annotations are optional
        ann = None
    name = f"{pn_dir}_{record}" if pn_dir else Path(record).name
    return Recording(signal=signal, fs=float(rec.fs), annotations=ann, name=name)


def _is_number(s: str) -> bool:
    try:
        float(s)
    except ValueError:
        return False
    return True
