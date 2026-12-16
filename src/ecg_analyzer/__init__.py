"""ecg_analyzer: single-lead ECG analysis.

Pipeline: load or simulate -> filter -> detect R peaks (Pan-Tompkins, offline or real-time)
-> heart rate and HRV (time, frequency and non-linear domain).
"""

from __future__ import annotations

import logging

from .detection import DetectorConfig, PanTompkinsResult, detect_r_peaks
from .evaluation import DetectionScore, evaluate_detection
from .exceptions import ECGError, InsufficientBeatsError, InvalidParameterError, SignalTooShortError
from .filters import bandpass, notch, remove_baseline
from .hrv import frequency_domain_hrv, heart_rate, nonlinear_hrv, rr_intervals, time_domain_hrv
from .io import Recording, load_csv, load_wfdb
from .pipeline import ECGReport, analyze
from .streaming import StreamingDetector, detect_streaming
from .synthetic import SyntheticECG, simulate_ecg

__version__ = "0.2.0"

logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "DetectionScore",
    "DetectorConfig",
    "ECGError",
    "ECGReport",
    "InsufficientBeatsError",
    "InvalidParameterError",
    "PanTompkinsResult",
    "Recording",
    "SignalTooShortError",
    "StreamingDetector",
    "SyntheticECG",
    "__version__",
    "analyze",
    "bandpass",
    "detect_r_peaks",
    "detect_streaming",
    "evaluate_detection",
    "frequency_domain_hrv",
    "heart_rate",
    "load_csv",
    "load_wfdb",
    "nonlinear_hrv",
    "notch",
    "remove_baseline",
    "rr_intervals",
    "simulate_ecg",
    "time_domain_hrv",
]
