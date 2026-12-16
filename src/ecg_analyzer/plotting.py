"""Matplotlib figures for an ECGReport."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ._types import FloatArray
from .detection import PanTompkinsResult
from .pipeline import ECGReport

__all__ = ["plot_hrv", "plot_pan_tompkins", "plot_strip"]

PathLike = str | Path | None

ECG_RED = "#c0392b"
INK = "#2c3e50"
MUTED = "#95a5a6"


def _ecg_paper(ax: Axes, t0: float, t1: float, ymin: float, ymax: float) -> None:
    """Draw the pink ECG-paper grid (0.2 s / 0.5 mV major, 0.04 s / 0.1 mV minor)."""
    for x in np.arange(np.floor(t0 / 0.04) * 0.04, t1, 0.04):
        ax.axvline(x, color="#f8d7da", lw=0.4, zorder=0)
    for y in np.arange(np.floor(ymin / 0.1) * 0.1, ymax, 0.1):
        ax.axhline(y, color="#f8d7da", lw=0.4, zorder=0)
    for x in np.arange(np.floor(t0 / 0.2) * 0.2, t1, 0.2):
        ax.axvline(x, color="#f1a9a0", lw=0.8, zorder=0)
    for y in np.arange(np.floor(ymin / 0.5) * 0.5, ymax, 0.5):
        ax.axhline(y, color="#f1a9a0", lw=0.8, zorder=0)


def plot_strip(report: ECGReport, start: float = 0.0, seconds: float = 10.0, path: PathLike = None) -> Figure:
    """Raw vs. cleaned ECG with detected R peaks, on ECG-paper grid."""
    fs = report.fs
    a, b = int(start * fs), int(min(report.raw.size, (start + seconds) * fs))
    t = np.arange(a, b) / fs
    peaks = report.r_peaks[(report.r_peaks >= a) & (report.r_peaks < b)]

    fig, axes = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True)
    for ax, sig, title in (
        (axes[0], report.raw, "Raw signal"),
        (axes[1], report.clean, "Filtered (baseline removed, 0.5–40 Hz) with detected R peaks"),
    ):
        seg = sig[a:b]
        lo, hi = seg.min() - 0.2, seg.max() + 0.3
        _ecg_paper(ax, t[0], t[-1], lo, hi)
        ax.plot(t, seg, color=INK, lw=1.0)
        ax.set_ylim(lo, hi)
        ax.set_xlim(t[0], t[-1])
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_ylabel("mV")
        for s in ax.spines.values():
            s.set_visible(False)
    axes[1].plot(peaks / fs, report.clean[peaks], "v", color=ECG_RED, ms=7, label="R peak")
    axes[1].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False)
    axes[1].set_xlabel("Time (s)")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig


def plot_hrv(report: ECGReport, path: PathLike = None) -> Figure:
    """Tachogram, Poincaré plot and RR power spectrum."""
    rr = report.rr_ms
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    if rr.size < 3:
        for ax in axes:
            ax.text(0.5, 0.5, "Not enough beats", ha="center", va="center")
            ax.set_axis_off()
        if path:
            fig.savefig(path, dpi=130)
        return fig

    ax = axes[0]
    ax.plot(np.cumsum(rr) / 1000, rr, color=INK, lw=1.2, marker="o", ms=2.5)
    ax.set_title("RR tachogram", loc="left", fontsize=11)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("RR interval (ms)")

    ax = axes[1]
    ax.scatter(rr[:-1], rr[1:], s=12, color=ECG_RED, alpha=0.7)
    lim = [rr.min() - 20, rr.max() + 20]
    ax.plot(lim, lim, color=MUTED, lw=0.8, ls="--")
    if report.nonlinear:
        nl = report.nonlinear
        ax.set_title(f"Poincaré plot  (SD1 {nl['sd1_ms']:.1f} ms, SD2 {nl['sd2_ms']:.1f} ms)", loc="left", fontsize=11)
    else:
        ax.set_title("Poincaré plot", loc="left", fontsize=11)
    ax.set_xlabel("RRₙ (ms)")
    ax.set_ylabel("RRₙ₊₁ (ms)")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")

    ax = axes[2]
    fd = report.frequency_domain
    if fd:
        f, p = fd["freqs"], fd["psd"]
        m = f <= 0.5
        ax.plot(f[m], p[m], color=INK, lw=1.2)
        lf = (f >= 0.04) & (f < 0.15)
        hf = (f >= 0.15) & (f < 0.40)
        ax.fill_between(f[lf], p[lf], color="#5dade2", alpha=0.5, label=f"LF {fd['lf_ms2']:.0f} ms²")
        ax.fill_between(f[hf], p[hf], color="#f5b041", alpha=0.5, label=f"HF {fd['hf_ms2']:.0f} ms²")
        ax.legend(frameon=False)
        ax.set_title(f"RR power spectrum  (LF/HF {fd['lf_hf_ratio']:.2f})", loc="left", fontsize=11)
    else:
        ax.text(0.5, 0.5, "Recording too short\nfor spectral HRV", ha="center", va="center")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (ms²/Hz)")

    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig


def plot_pan_tompkins(
    x: FloatArray, fs: float, result: PanTompkinsResult, seconds: float = 5.0, path: PathLike = None
) -> Figure:
    """Show the intermediate Pan-Tompkins stages."""
    n = int(seconds * fs)
    t = np.arange(n) / fs
    peaks = result.r_peaks[result.r_peaks < n]
    fig, axes = plt.subplots(3, 1, figsize=(12, 6), sharex=True)
    stages = (
        (x[:n], "Input ECG"),
        (result.filtered[:n], "Band-pass 5–15 Hz"),
        (result.integrated[:n], "Derivative → squared → 150 ms moving-window integration"),
    )
    for ax, (sig, title) in zip(axes, stages, strict=True):
        ax.plot(t, sig, color=INK, lw=1.0)
        ax.set_title(title, loc="left", fontsize=10)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].plot(peaks / fs, x[peaks], "v", color=ECG_RED, ms=7)
    for p in peaks:
        axes[2].axvline(p / fs, color=ECG_RED, lw=0.8, alpha=0.5)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig
