"""Regenerate the README figures and the sample CSV.

python examples/make_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

from ecg_analyzer import analyze, detect_r_peaks, evaluate_detection, simulate_ecg
from ecg_analyzer.plotting import plot_hrv, plot_pan_tompkins, plot_strip

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "docs" / "images"
IMG.mkdir(parents=True, exist_ok=True)

syn = simulate_ecg(duration=300, heart_rate=68, noise_std=0.04, baseline_wander=0.3, powerline=0.06, seed=42)
report = analyze(syn.signal, syn.fs)

plot_strip(report, start=20, seconds=8, path=IMG / "strip.png")
plot_hrv(report, path=IMG / "hrv.png")
plot_pan_tompkins(report.clean, syn.fs, detect_r_peaks(report.clean, syn.fs), seconds=4, path=IMG / "pan_tompkins.png")

print(report.to_json())
print(evaluate_detection(report.r_peaks, syn.r_peaks, syn.fs).to_dict())

# 60 s sample recording for trying the CSV loader
sample = simulate_ecg(duration=60, fs=250, heart_rate=75, noise_std=0.03, seed=7)
(ROOT / "data").mkdir(exist_ok=True)
np.savetxt(
    ROOT / "data" / "sample_ecg.csv",
    np.column_stack([sample.time, sample.signal]),
    delimiter=",",
    header="time_s,ecg_mv",
    comments="",
    fmt="%.4f",
)
