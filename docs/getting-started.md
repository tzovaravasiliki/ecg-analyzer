# Getting started

## Install

```bash
git clone https://github.com/tzovaravasiliki/ecg-analyzer.git
cd ecg-analyzer
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,app,physionet]"
```

## Command line

```bash
ecg-analyze demo                                # synthetic ECG with known beats
ecg-analyze csv data/sample_ecg.csv             # time_s, ecg_mv columns
ecg-analyze csv my.csv --fs 250 --column lead2  # explicit rate and column
ecg-analyze stream --duration 30                # live, beat-by-beat console output
ecg-analyze physionet 100 --db mitdb            # stream a PhysioNet record
ecg-analyze -v --no-plots -o results demo       # verbose, JSON + CSV only
```

Each run writes `<name>_report.json`, `<name>_r_peaks.csv` and two figures to `./output`.

## Python

```python
from ecg_analyzer import analyze, load_csv
from ecg_analyzer.plotting import plot_hrv

rec = load_csv("data/sample_ecg.csv")
report = analyze(rec.signal, rec.fs, powerline_freq=50)
print(report.summary())
plot_hrv(report, path="hrv.png")
```

Real time, e.g. from a serial port or BLE wearable:

```python
from ecg_analyzer import StreamingDetector

det = StreamingDetector(fs=250)
for chunk in device.read_chunks():  # any chunk size
    for r in det.update(chunk):
        print("beat at", r / 250, "s")
```

## Web app

```bash
streamlit run app/streamlit_app.py
```

Synthetic signals with adjustable noise, uploads, a Pan-Tompkins stage view, a live
real-time playback and downloads of the report and R-peak list.
