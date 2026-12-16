# ECG Analyzer

A typed, tested Python toolkit for **single-lead ECG analysis**: it cleans the signal,
detects R peaks with the Pan-Tompkins algorithm — offline or **in real time** — and reports
heart rate and heart-rate variability in the time, frequency and non-linear domains.

![Filtered ECG with detected R peaks](images/strip.png)

| | |
|---|---|
| **Detectors** | Zero-phase offline Pan-Tompkins; causal streaming detector with ≤ 0.4 s latency and constant memory |
| **HRV** | Mean NN, SDNN, RMSSD, pNN50 · LF, HF, LF/HF (Welch) · Poincaré SD1/SD2 |
| **Inputs** | CSV, PhysioNet/WFDB (MIT-BIH and others), built-in simulator with ground truth |
| **Interfaces** | Python API, `ecg-analyze` CLI, Streamlit web app |
| **Quality** | mypy `--strict`, property-based tests, ≥ 90 % coverage, CI on Windows/macOS/Linux |

```bash
pip install ecg-analyzer
ecg-analyze demo
```

!!! warning "Not a medical device"
    This is an educational and research project and must not be used for diagnosis.
