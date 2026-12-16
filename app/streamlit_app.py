"""Interactive web app.

pip install -e ".[app]"
streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import io
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from ecg_analyzer import (
    ECGReport,
    Recording,
    StreamingDetector,
    analyze,
    detect_r_peaks,
    evaluate_detection,
    load_csv,
    simulate_ecg,
)
from ecg_analyzer.plotting import plot_hrv, plot_pan_tompkins, plot_strip

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample_ecg.csv"

st.set_page_config(page_title="ECG Analyzer", page_icon="🫀", layout="wide")
st.title("🫀 ECG Analyzer")
st.caption("Pan-Tompkins R-peak detection, heart rate and HRV. Educational tool, not a medical device.")


# ------------------------------------------------------------------ data source
with st.sidebar:
    st.header("Signal")
    source = st.radio("Source", ["Synthetic", "Sample CSV", "Upload CSV"])
    if source == "Synthetic":
        duration = st.slider("Duration (s)", 10, 600, 180, step=10)
        hr = st.slider("Heart rate (bpm)", 35, 190, 72)
        noise = st.slider("Noise (mV)", 0.0, 0.3, 0.03, step=0.01)
        wander = st.slider("Baseline wander (mV)", 0.0, 1.5, 0.2, step=0.05)
        hum = st.slider("Mains hum (mV)", 0.0, 0.3, 0.05, step=0.01)
        resp = st.slider("Respiratory modulation (s)", 0.0, 0.1, 0.04, step=0.005)
        seed = st.number_input("Seed", value=0, step=1)
    elif source == "Upload CSV":
        upload = st.file_uploader("CSV: time column (s) + ECG column (mV)", type="csv")
        fs_override = st.number_input("Sampling rate (Hz, 0 = infer from time column)", value=0.0)
    mains = st.selectbox("Mains frequency", [50, 60, 0], format_func=lambda f: f"{f} Hz" if f else "off")


@st.cache_data(show_spinner=False)
def _synthetic(duration: float, hr: float, noise: float, wander: float, hum: float, resp: float, seed: int):
    s = simulate_ecg(duration=duration, heart_rate=hr, noise_std=noise, baseline_wander=wander,
                     powerline=hum, hf_amplitude=resp, seed=seed)  # fmt: skip
    return Recording(s.signal, s.fs, s.r_peaks, "synthetic")


@st.cache_data(show_spinner=False)
def _csv(data: bytes, name: str, fs: float | None) -> Recording:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d) / Path(name).name
        tmp.write_bytes(data)
        return load_csv(tmp, fs=fs)


if source == "Synthetic":
    rec = _synthetic(duration, hr, noise, wander, hum, resp, int(seed))
elif source == "Sample CSV":
    rec = load_csv(SAMPLE)
else:
    if upload is None:
        st.info("Upload a CSV to start, or pick another source in the sidebar.")
        st.stop()
    try:
        rec = _csv(upload.getvalue(), upload.name, fs_override or None)
    except Exception as exc:
        st.error(f"Could not read the file: {exc}")
        st.stop()


@st.cache_data(show_spinner="Analysing…")
def _analyze(signal: np.ndarray, fs: float, mains: int) -> ECGReport:
    return analyze(signal, fs, powerline_freq=mains or None)


report = _analyze(rec.signal, rec.fs, mains)
summary = report.summary()

# ------------------------------------------------------------------ headline metrics
c = st.columns(6)
c[0].metric("Heart rate", f"{summary['mean_bpm']:.0f} bpm" if summary["mean_bpm"] else "–")
c[1].metric("Beats", summary["beats_detected"])
c[2].metric("SDNN", f"{summary.get('sdnn_ms', 0):.1f} ms")
c[3].metric("RMSSD", f"{summary.get('rmssd_ms', 0):.1f} ms")
lfhf = summary.get("lf_hf_ratio")
c[4].metric("LF/HF", f"{lfhf:.2f}" if lfhf else "–")
if rec.annotations is not None:
    score = evaluate_detection(report.r_peaks, rec.annotations, rec.fs)
    c[5].metric("Detector F1", f"{100 * score.f1:.1f} %", help=f"TP {score.tp}, FP {score.fp}, FN {score.fn}")
else:
    c[5].metric("Duration", f"{report.duration_s:.0f} s")

for flag in report.rhythm_flags:
    st.warning(flag)

tab_ecg, tab_hrv, tab_pt, tab_live, tab_data = st.tabs(["ECG strip", "HRV", "Pan-Tompkins stages", "Real-time", "Data"])

with tab_ecg:
    max_start = max(0.0, report.duration_s - 10)
    start = st.slider("Window start (s)", 0.0, max_start, 0.0, step=1.0) if max_start > 0 else 0.0
    fig = plot_strip(report, start=start, seconds=10)
    st.pyplot(fig)
    plt.close(fig)

with tab_hrv:
    fig = plot_hrv(report)
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "LF 0.04–0.15 Hz reflects mixed sympathetic/parasympathetic activity; HF 0.15–0.4 Hz respiratory vagal tone."
    )

with tab_pt:
    fig = plot_pan_tompkins(report.clean, report.fs, detect_r_peaks(report.clean, report.fs), seconds=5)
    st.pyplot(fig)
    plt.close(fig)

with tab_live:
    st.write("Plays the recording through the causal `StreamingDetector`, 100 ms at a time.")
    speed = st.select_slider("Speed", options=[1, 2, 5, 10], value=2, format_func=lambda s: f"{s}×")
    if st.button("▶ Play"):
        det = StreamingDetector(rec.fs)
        chunk = int(0.1 * rec.fs)
        win = int(6 * rec.fs)
        chart, status = st.empty(), st.empty()
        beats: list[int] = []
        stop = min(rec.signal.size, int(60 * rec.fs))
        for i in range(0, stop, chunk):
            beats += det.update(rec.signal[i : i + chunk])
            lo = max(0, i + chunk - win)
            seg = report.clean[lo : i + chunk]
            marks = np.full(seg.size, np.nan)
            for b in beats:
                if lo <= b < i + chunk:
                    marks[b - lo] = report.clean[b]
            chart.line_chart({"ECG": seg, "R peak": marks}, height=260)
            bpm = 60 * rec.fs / np.mean(np.diff(beats[-6:])) if len(beats) > 2 else float("nan")
            status.markdown(f"**t = {(i + chunk) / rec.fs:5.1f} s** · beats {len(beats)} · "
                            f"HR {bpm:.0f} bpm · latency ≤ {det.latency * 1000:.0f} ms")  # fmt: skip
            time.sleep(0.1 / speed)

with tab_data:
    st.json(summary)
    buf = io.StringIO()
    np.savetxt(buf, np.column_stack([report.r_peaks, report.r_peaks / rec.fs]), delimiter=",",
               header="sample,time_s", comments="", fmt=["%d", "%.4f"])  # fmt: skip
    d1, d2 = st.columns(2)
    d1.download_button("Download report (JSON)", report.to_json(), "ecg_report.json", "application/json")
    d2.download_button("Download R peaks (CSV)", buf.getvalue(), "r_peaks.csv", "text/csv")
