<div align="center">

# 🫀 ECG Analyzer

**Offline and real-time R-peak detection, heart rate and HRV for single-lead ECG.**

[![CI](https://github.com/tzovaravasiliki/ecg-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/tzovaravasiliki/ecg-analyzer/actions/workflows/ci.yml)
[![Docs](https://github.com/tzovaravasiliki/ecg-analyzer/actions/workflows/docs.yml/badge.svg)](https://tzovaravasiliki.github.io/ecg-analyzer)
![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![Coverage ≥ 90%](https://img.shields.io/badge/coverage-%E2%89%A590%25-brightgreen)
![mypy strict](https://img.shields.io/badge/mypy-strict-1f5082)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

[Documentation](https://tzovaravasiliki.github.io/ecg-analyzer) ·
[Algorithm](docs/algorithm.md) ·
[Real-time detector](docs/streaming.md) ·
[MIT-BIH: 99.4 % Se](benchmarks/results.md)

</div>

![Filtered ECG with detected R peaks](docs/images/strip.png)

ECG Analyzer cleans a raw ECG, finds every heartbeat with my own implementation of the
**Pan-Tompkins algorithm**, and reports **heart rate** and **heart-rate variability** in the time,
frequency and non-linear domains. It ships two detectors that share the same decision logic:

- an **offline** zero-phase detector for recorded data (~37 000× faster than real time), and
- a **causal streaming detector** for live sensors: any chunk size, constant memory, beats emitted within 0.4 s.

It reads PhysioNet records (e.g. MIT-BIH), any CSV export, and includes an ECG simulator with
ground-truth beats used throughout the test suite. Everything is available as a Python API, a
CLI, and a Streamlit web app.

## Highlights

| | |
|---|---|
| **Signal processing** | Median-filter baseline removal, 50/60 Hz notch, 0.5–40 Hz zero-phase band-pass |
| **Pan-Tompkins** | 5–15 Hz band-pass → derivative → squaring → 150 ms integration → adaptive dual thresholds, search-back, T-wave discrimination, refractory period |
| **Real time** | `StreamingDetector`: causal filters with carried state, ring buffers, look-ahead peak confirmation; output identical for any chunking |
| **HRV** | Mean NN, SDNN, RMSSD, pNN50 · LF/HF via Welch on a spline-resampled tachogram · Poincaré SD1/SD2 · ectopic-beat rejection |
| **Validation** | Sensitivity / PPV / F1 / timing error (ANSI/AAMI EC57 style); automated MIT-BIH benchmark in CI |
| **Engineering** | Fully typed (`mypy --strict`), 75+ tests incl. property-based (Hypothesis) and doctests, ≥ 90 % coverage gate, CI on Windows/macOS/Linux × Python 3.10–3.13, pre-commit, docs site, PyPI release workflow, Docker |

## Quick start

```bash
git clone https://github.com/tzovaravasiliki/ecg-analyzer.git
cd ecg-analyzer
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -e ".[app]"

ecg-analyze demo                       # synthetic ECG with known beats
ecg-analyze csv data/sample_ecg.csv    # your own recording (time_s, ecg_mv)
ecg-analyze stream                     # live, beat by beat
streamlit run app/streamlit_app.py     # web app
```

<details>
<summary>Example output of <code>ecg-analyze demo</code></summary>

```
  beats_detected                  143
  mean_bpm                        72.091
  sdnn_ms                         37.38
  rmssd_ms                        38.881
  pnn50_pct                       20.567
  sd1_ms                          27.591
  sd2_ms                          45.091
  lf_hf_ratio                     0.594
  detector_tp                     143
  detector_fp                     0
  detector_sensitivity            1.0
  detector_ppv                    1.0
  detector_mean_abs_error_ms      0.7964
```

</details>

### Python API

```python
from ecg_analyzer import analyze, load_csv, StreamingDetector

rec = load_csv("data/sample_ecg.csv")
report = analyze(rec.signal, rec.fs, powerline_freq=50)
print(report.summary())  # dict, also report.to_json("report.json")

det = StreamingDetector(fs=rec.fs)  # real time
for chunk in sensor_chunks():
    for r in det.update(chunk):
        print(f"beat at {r / rec.fs:.2f} s")
```

### PhysioNet

```bash
pip install -e ".[physionet]"
ecg-analyze physionet 100 --db mitdb      # scored against cardiologist annotations
python benchmarks/mitbih.py               # all 48 MIT-BIH records, both detectors
```

## How it works

![Pan-Tompkins stages](docs/images/pan_tompkins.png)

The band-pass keeps the QRS energy, the derivative and squaring emphasise its steep slopes, and the
integrator turns each complex into one pulse. Thresholds adapt to running signal and noise peak
levels; missed beats are recovered by search-back, and tall T waves are rejected by comparing slopes.
Full details and equations: [docs/algorithm.md](docs/algorithm.md).

![Tachogram, Poincaré plot and spectrum](docs/images/hrv.png)

## Accuracy on MIT-BIH

All 48 records of the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/), 109,494 cardiologist-annotated
beats, 150 ms matching window (ANSI/AAMI EC57). Re-run automatically by CI whenever a detector changes.

| Detector | Sensitivity | +P (PPV) | F1 | Mean timing error |
|---|---:|---:|---:|---:|
| Offline (zero-phase) | **99.37 %** | **99.19 %** | 99.28 % | 4.5 ms |
| Streaming (causal, real time) | **99.04 %** | **99.69 %** | 99.37 % | 10.4 ms |

For comparison, Pan & Tompkins (1985) reported 99.3 % of beats detected on this database.
Per-record results: [benchmarks/results.md](benchmarks/results.md).

## Performance

30-minute recording at 360 Hz (`python benchmarks/speed.py`):

| | Time | Speed |
|---|---:|---:|
| Offline Pan-Tompkins | 49 ms | 37 000× real time |
| Streaming detector (100 ms chunks) | 0.97 s | 1 900× real time |
| Full `analyze()` pipeline | 122 ms | 15 000× real time |

## Project structure

```
ecg-analyzer/
├── src/ecg_analyzer/
│   ├── detection.py     # offline Pan-Tompkins, DetectorConfig
│   ├── streaming.py     # real-time causal detector
│   ├── evaluation.py    # Se / PPV / F1 / timing error
│   ├── hrv.py           # time, frequency, non-linear HRV
│   ├── filters.py       # baseline, notch, band-pass
│   ├── pipeline.py      # analyze() -> ECGReport
│   ├── synthetic.py     # simulator with ground truth
│   ├── io.py            # CSV and PhysioNet loaders
│   ├── plotting.py      # ECG-paper strip, tachogram, Poincaré, PSD
│   └── cli.py           # `ecg-analyze`
├── app/                 # Streamlit web app
├── benchmarks/          # MIT-BIH accuracy, throughput
├── tests/               # pytest + Hypothesis
├── docs/                # MkDocs site
└── .github/workflows/   # CI, docs, benchmark, release
```

## Development

```bash
pip install -e ".[dev,app,docs]"
pre-commit install
pytest --cov          # tests + coverage gate
mypy                  # strict typing
mkdocs serve          # docs preview
```

See [CONTRIBUTING.md](CONTRIBUTING.md). VS Code users get ready-made run configurations
(`.vscode/launch.json`) for the demo, the live stream, the web app and the tests.

## Roadmap

- [x] MIT-BIH results for all 48 records
- [ ] Improve offline performance on noisy records (114, 207)
- [ ] QRS width and QT interval estimation
- [ ] Atrial-fibrillation detection from RR irregularity
- [ ] Sample entropy and DFA α1
- [ ] Live input from a serial port / BLE chest strap

## References

- Pan J., Tompkins W. J. *A real-time QRS detection algorithm.* IEEE Trans. Biomed. Eng. 32(3), 1985.
- Task Force of the ESC and NASPE. *Heart rate variability: standards of measurement, physiological interpretation and clinical use.* Circulation 93(5), 1996.
- McSharry P. E. et al. *A dynamical model for generating synthetic electrocardiogram signals.* IEEE Trans. Biomed. Eng. 50(3), 2003.
- Moody G. B., Mark R. G. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Eng. Med. Biol. 20(3), 2001.

## Disclaimer

Educational and research software. **Not a medical device**; not for diagnosis.

## Author

**Vasiliki Tzovara** — Informatics with Applications in Biomedicine, University of Thessaly.
If you use this project, please cite it via [CITATION.cff](CITATION.cff).
