"""Command-line interface: ``ecg-analyze``.

Examples:
    ecg-analyze demo                               # synthetic ECG, writes ./output
    ecg-analyze csv data/sample_ecg.csv            # first column time (s), last column mV
    ecg-analyze csv my.csv --fs 250 --column ecg
    ecg-analyze stream --duration 30               # real-time detector, live console output
    ecg-analyze physionet 100 --db mitdb           # needs: pip install "ecg-analyzer[physionet]"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from ._types import IntArray
from .evaluation import evaluate_detection
from .io import Recording, load_csv, load_wfdb
from .pipeline import ECGReport, analyze
from .streaming import StreamingDetector
from .synthetic import simulate_ecg

log = logging.getLogger("ecg_analyzer")


def _print_table(summary: dict[str, Any]) -> None:
    width = max(len(k) for k in summary)
    print()
    for k, v in summary.items():
        if k == "rhythm_flags":
            v = "; ".join(v) if v else "none"
        print(f"  {k:<{width}}  {v}")
    print()


def _analyse_and_save(rec: Recording, out: Path, powerline: float | None, plots: bool) -> ECGReport:
    out.mkdir(parents=True, exist_ok=True)
    report = analyze(rec.signal, rec.fs, powerline_freq=powerline)
    summary = report.summary()
    if rec.annotations is not None and rec.annotations.size:
        score = evaluate_detection(report.r_peaks, rec.annotations, rec.fs)
        summary.update({f"detector_{k}": round(v, 4) for k, v in score.to_dict().items()})
    _print_table(summary)

    (out / f"{rec.name}_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savetxt(out / f"{rec.name}_r_peaks.csv", report.r_peaks, fmt="%d", header="r_peak_sample", comments="")
    if plots:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from .plotting import plot_hrv, plot_strip

        plot_strip(report, path=out / f"{rec.name}_strip.png")
        plot_hrv(report, path=out / f"{rec.name}_hrv.png")
        plt.close("all")
    print(f"Saved results to {out.resolve()}")
    return report


def _stream(args: argparse.Namespace) -> int:
    """Simulate a live device: feed 100 ms chunks at real-time speed and print each beat."""
    ecg = simulate_ecg(duration=args.duration, heart_rate=args.hr, noise_std=args.noise, seed=args.seed)
    det = StreamingDetector(ecg.fs)
    chunk = int(0.1 * ecg.fs)
    print(
        f"Streaming {args.duration:.0f} s at {ecg.fs:.0f} Hz (latency <= {det.latency * 1000:.0f} ms). Ctrl+C to stop."
    )
    last: int | None = None
    found: list[int] = []
    try:
        for i in range(0, ecg.signal.size, chunk):
            for p in det.update(ecg.signal[i : i + chunk]):
                found.append(p)
                bpm = f"{60 * ecg.fs / (p - last):5.1f} bpm" if last is not None else "    -    "
                print(f"  beat at {p / ecg.fs:7.2f} s   {bpm}")
                last = p
            if not args.fast:
                time.sleep(chunk / ecg.fs)
    except KeyboardInterrupt:
        print("stopped")
    found.extend(det.flush())
    peaks: IntArray = np.asarray(sorted(set(found)), dtype=np.int64)
    upto = ecg.r_peaks[ecg.r_peaks < (peaks.max() if peaks.size else 0) + ecg.fs]
    score = evaluate_detection(peaks, upto, ecg.fs)
    print(f"\n{score.tp} beats, sensitivity {score.sensitivity:.3f}, PPV {score.ppv:.3f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ecg-analyze", description="Single-lead ECG analysis: R peaks, heart rate, HRV.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("-o", "--out", default="output", help="output folder (default: ./output)")
    p.add_argument("--powerline", type=float, default=50.0, help="notch frequency in Hz, 0 to disable (default 50)")
    p.add_argument("--no-plots", action="store_true", help="skip figure generation")
    p.add_argument("-v", "--verbose", action="count", default=0, help="-v for info, -vv for debug logging")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="analyse a synthetic ECG with known R peaks")
    d.add_argument("--duration", type=float, default=120)
    d.add_argument("--hr", type=float, default=72)
    d.add_argument("--noise", type=float, default=0.03)
    d.add_argument("--seed", type=int, default=0)

    c = sub.add_parser("csv", help="analyse a CSV file")
    c.add_argument("path", type=Path)
    c.add_argument("--fs", type=float, default=None, help="sampling rate; inferred from a time column if omitted")
    c.add_argument("--column", default="-1", help="column index or header name of the ECG lead")

    s = sub.add_parser("stream", help="real-time detector demo on a simulated live signal")
    s.add_argument("--duration", type=float, default=20)
    s.add_argument("--hr", type=float, default=72)
    s.add_argument("--noise", type=float, default=0.03)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--fast", action="store_true", help="do not wait in real time")

    w = sub.add_parser("physionet", help="analyse a PhysioNet record (needs wfdb)")
    w.add_argument("record")
    w.add_argument("--db", default="mitdb")
    w.add_argument("--seconds", type=float, default=None, help="only the first N seconds")
    w.add_argument("--channel", type=int, default=0)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=[logging.WARNING, logging.INFO, logging.DEBUG][min(args.verbose, 2)],
        format="%(levelname)s %(name)s: %(message)s",
    )
    out = Path(args.out)
    pl = args.powerline or None
    plots = not args.no_plots

    if args.cmd == "demo":
        syn = simulate_ecg(
            duration=args.duration, heart_rate=args.hr, noise_std=args.noise, powerline=0.05, seed=args.seed
        )
        _analyse_and_save(Recording(syn.signal, syn.fs, syn.r_peaks, "demo"), out, pl, plots)
    elif args.cmd == "csv":
        col: int | str = int(args.column) if args.column.lstrip("-").isdigit() else args.column
        _analyse_and_save(load_csv(args.path, fs=args.fs, column=col), out, pl, plots)
    elif args.cmd == "stream":
        return _stream(args)
    elif args.cmd == "physionet":
        rec = load_wfdb(args.record, channel=args.channel, pn_dir=args.db, seconds=args.seconds)
        _analyse_and_save(rec, out, 60.0 if args.powerline == 50.0 and args.db == "mitdb" else pl, plots)
    return 0


if __name__ == "__main__":
    sys.exit(main())
