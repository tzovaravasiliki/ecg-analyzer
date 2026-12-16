"""Benchmark both detectors on the MIT-BIH Arrhythmia Database (48 half-hour records).

Records are streamed from PhysioNet with ``wfdb``; nothing is stored locally.
Scoring follows ANSI/AAMI EC57: beats are matched within 150 ms, the first 5 minutes
are included (no learning-period exclusion), and all beat-type annotations count.

    pip install -e ".[physionet]"
    python benchmarks/mitbih.py                     # all records, full length
    python benchmarks/mitbih.py --records 100 101 --minutes 5

Writes ``benchmarks/results.md`` and ``benchmarks/results.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ecg_analyzer import DetectionScore, detect_r_peaks, detect_streaming, evaluate_detection, load_wfdb
from ecg_analyzer.filters import bandpass, notch

RECORDS = [
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109", "111", "112",
    "113", "114", "115", "116", "117", "118", "119", "121", "122", "123", "124", "200",
    "201", "202", "203", "205", "207", "208", "209", "210", "212", "213", "214", "215",
    "217", "219", "220", "221", "222", "223", "228", "230", "231", "232", "233", "234",
]  # fmt: skip
PACED = {"102", "104", "107", "217"}
HERE = Path(__file__).parent


def _total(scores: list[DetectionScore]) -> DetectionScore:
    return DetectionScore(
        tp=sum(s.tp for s in scores),
        fp=sum(s.fp for s in scores),
        fn=sum(s.fn for s in scores),
        mean_abs_error_ms=float(np.nanmean([s.mean_abs_error_ms for s in scores])),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="*", default=RECORDS)
    ap.add_argument("--minutes", type=float, default=None, help="only the first N minutes of each record")
    args = ap.parse_args()

    rows = []
    offline: list[DetectionScore] = []
    online: list[DetectionScore] = []
    t0 = time.perf_counter()
    for rec_id in args.records:
        rec = load_wfdb(rec_id, pn_dir="mitdb", seconds=args.minutes * 60 if args.minutes else None)
        assert rec.annotations is not None
        x = bandpass(notch(rec.signal, rec.fs, 60.0), rec.fs, 0.5, 40.0)
        a = evaluate_detection(detect_r_peaks(x, rec.fs).r_peaks, rec.annotations, rec.fs)
        b = evaluate_detection(detect_streaming(rec.signal, rec.fs), rec.annotations, rec.fs)
        offline.append(a)
        online.append(b)
        rows.append({"record": rec_id, "paced": rec_id in PACED, "beats": int(rec.annotations.size),
                     "offline": a.to_dict(), "streaming": b.to_dict()})  # fmt: skip
        print(f"{rec_id}  beats {rec.annotations.size:5d}  offline Se {a.sensitivity:.4f} +P {a.ppv:.4f}"
              f"  | streaming Se {b.sensitivity:.4f} +P {b.ppv:.4f}")  # fmt: skip

    tot_a, tot_b = _total(offline), _total(online)
    elapsed = time.perf_counter() - t0

    lines = [
        "# MIT-BIH Arrhythmia Database benchmark",
        "",
        f"{len(rows)} records, {sum(r['beats'] for r in rows):,} annotated beats, 150 ms matching window. "
        f"Run time {elapsed:.0f} s (including download).",
        "",
        "| Detector | TP | FP | FN | Sensitivity | +P (PPV) | F1 | Mean timing error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in (("Offline (zero-phase)", tot_a), ("Streaming (causal)", tot_b)):
        lines.append(
            f"| {name} | {s.tp:,} | {s.fp:,} | {s.fn:,} | {100 * s.sensitivity:.2f} % | {100 * s.ppv:.2f} % "
            f"| {100 * s.f1:.2f} % | {s.mean_abs_error_ms:.1f} ms |"
        )
    lines += ["", "## Per record", "", "| Record | Beats | Offline Se | Offline +P | Streaming Se | Streaming +P |",
              "|---|---:|---:|---:|---:|---:|"]  # fmt: skip
    for r in rows:
        tag = f"{r['record']} (paced)" if r["paced"] else r["record"]
        o, s = r["offline"], r["streaming"]
        lines.append(
            f"| {tag} | {r['beats']:,} | {100 * o['sensitivity']:.2f} | {100 * o['ppv']:.2f} "
            f"| {100 * s['sensitivity']:.2f} | {100 * s['ppv']:.2f} |"
        )
    (HERE / "results.md").write_text("\n".join(lines) + "\n")
    (HERE / "results.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("\n" + "\n".join(lines[4:8]))


if __name__ == "__main__":
    main()
