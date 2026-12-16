# Validation

## Synthetic ground truth

The test suite simulates ECGs with known R-peak positions and checks:

- ≥ 99 % sensitivity and PPV from 40 to 180 bpm, two noise levels, strong baseline wander and mains hum
- sampling rates of 128, 250, 360, 500 and 1000 Hz, and inverted-polarity leads
- mean timing error below 5 ms (offline) and 15 ms (streaming)
- recovery of an attenuated beat by search-back
- streaming results identical for chunk sizes from 10 ms to 7 s, and emitted within the stated latency
- LF or HF dominance of the HRV spectrum when only that modulation is simulated

**Property-based tests** (Hypothesis) generate random heart rates, noise levels, sampling rates,
gains and offsets and check invariants: every simulated beat is found, detection is invariant to
amplitude scaling and DC offset, outputs are sorted, unique and in range, and score bookkeeping is
consistent (`TP + FP = detections`, `TP + FN = references`).

## MIT-BIH Arrhythmia Database

Run the **MIT-BIH benchmark** workflow from the GitHub Actions tab (or `python benchmarks/mitbih.py`
locally). It streams all 48 records from PhysioNet, scores both detectors against the cardiologist
annotations with a 150 ms window (ANSI/AAMI EC57), and commits the table to
[`benchmarks/results.md`](https://github.com/tzovaravasiliki/ecg-analyzer/blob/main/benchmarks/results.md).

| Detector | Sensitivity | +P (PPV) | F1 | Mean timing error |
|---|---:|---:|---:|---:|
| Offline (zero-phase) | 99.37 % | 99.19 % | 99.28 % | 4.5 ms |
| Streaming (causal) | 99.04 % | 99.69 % | 99.37 % | 10.4 ms |

48 records, 109,494 annotated beats. For reference, the original Pan-Tompkins paper reported 99.3 % of beats detected.
