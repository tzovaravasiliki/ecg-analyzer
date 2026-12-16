# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/)
and the project uses [Semantic Versioning](https://semver.org/).

## [0.2.0] — 2026-12-16

### Added
- `StreamingDetector`: causal, chunk-based real-time Pan-Tompkins with constant memory and bounded latency
- `ecg-analyze stream` command and a real-time tab in the new Streamlit web app
- Poincaré SD1/SD2 (`nonlinear_hrv`)
- `DetectorConfig` for tuning the detector; `Recording` and `DetectionScore` result types
- Mean timing error in detection scores
- MIT-BIH benchmark script and GitHub Actions workflow; throughput benchmark
- Documentation site (MkDocs Material + API reference), release workflow with PyPI trusted publishing
- Property-based tests (Hypothesis), doctests, app smoke tests; coverage gate at 90 %
- Full type hints, `py.typed`, mypy `--strict`; pre-commit hooks; custom exception hierarchy; logging
- CI on Windows, macOS and Linux, Python 3.10–3.13; wheel build and smoke test

### Changed
- `load_csv` and `load_wfdb` return a `Recording`
- `evaluate_detection` moved to `ecg_analyzer.evaluation` and returns a `DetectionScore`
- Minimum Python version is now 3.10

## [0.1.0] — 2026-12-16

### Added
- Offline Pan-Tompkins R-peak detection, filters, time- and frequency-domain HRV
- Synthetic ECG generator, CSV and WFDB loaders, CLI, plots
