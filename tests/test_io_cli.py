import json
from pathlib import Path

import numpy as np
import pytest

from ecg_analyzer import ECGError, InvalidParameterError, analyze, load_csv, simulate_ecg
from ecg_analyzer.cli import main
from ecg_analyzer.filters import bandpass, notch, remove_baseline
from ecg_analyzer.plotting import plot_hrv, plot_pan_tompkins, plot_strip


@pytest.fixture
def ecg_csv(tmp_path: Path):
    syn = simulate_ecg(duration=30, fs=250, seed=5)
    path = tmp_path / "rec.csv"
    np.savetxt(
        path, np.column_stack([syn.time, syn.signal]), delimiter=",", header="time_s,ecg_mv", comments="", fmt="%.5f"
    )
    return path, syn


def test_load_csv_infers_fs(ecg_csv) -> None:
    path, syn = ecg_csv
    rec = load_csv(path)
    assert rec.fs == pytest.approx(250, rel=1e-3)
    assert rec.signal.size == syn.signal.size
    assert rec.name == "rec"


def test_load_csv_by_column_name_and_missing_values(tmp_path: Path) -> None:
    p = tmp_path / "gaps.csv"
    p.write_text("t,ecg\n0,1\n0.01,\n0.02,3\n0.03,4\n")
    rec = load_csv(p, column="ecg")
    np.testing.assert_allclose(rec.signal, [1, 2, 3, 4])
    assert rec.fs == pytest.approx(100)


def test_load_csv_errors(tmp_path: Path) -> None:
    single = tmp_path / "one.csv"
    single.write_text("1\n2\n3\n")
    with pytest.raises(InvalidParameterError):
        load_csv(single)
    assert load_csv(single, fs=100).signal.size == 3
    with pytest.raises(KeyError):
        load_csv(single, fs=100, column="ecg")
    backwards = tmp_path / "back.csv"
    backwards.write_text("2,1\n1,2\n0,3\n")
    with pytest.raises(InvalidParameterError):
        load_csv(backwards)
    empty = tmp_path / "empty.csv"
    empty.write_text("t,ecg\n0,\n1,\n")
    with pytest.raises(ECGError):
        load_csv(empty)


def test_notch_removes_powerline() -> None:
    fs = 500
    t = np.arange(0, 10, 1 / fs)
    assert np.std(notch(np.sin(2 * np.pi * 50 * t), fs, 50)[fs:-fs]) < 0.05
    x = np.ones(100)
    np.testing.assert_array_equal(notch(x, 80, 50), x)  # above Nyquist: unchanged


def test_baseline_removal_and_bandpass_reduce_drift() -> None:
    syn = simulate_ecg(duration=20, baseline_wander=1.0, seed=0)
    for y in (remove_baseline(syn.signal, syn.fs), bandpass(syn.signal, syn.fs)):
        assert abs(np.median(y)) < 0.1
    with pytest.raises(InvalidParameterError):
        bandpass(syn.signal, syn.fs, low=50, high=10)


def test_simulate_rejects_bad_params() -> None:
    with pytest.raises(InvalidParameterError):
        simulate_ecg(duration=0)


def test_report_json_roundtrip(tmp_path: Path, ecg_5min) -> None:
    report = analyze(ecg_5min.signal, ecg_5min.fs)
    out = tmp_path / "r.json"
    data = json.loads(report.to_json(out))
    assert json.loads(out.read_text()) == data
    assert {"sdnn_ms", "sd1_ms", "lf_hf_ratio", "beats_detected"} <= set(data)


def test_plots_render(tmp_path: Path, ecg_5min) -> None:
    from ecg_analyzer import detect_r_peaks

    report = analyze(ecg_5min.signal, ecg_5min.fs)
    plot_strip(report, path=tmp_path / "a.png")
    plot_hrv(report, path=tmp_path / "b.png")
    plot_pan_tompkins(report.clean, report.fs, detect_r_peaks(report.clean, report.fs), path=tmp_path / "c.png")
    short = analyze(simulate_ecg(duration=3, seed=0).signal, 360)
    plot_hrv(short, path=tmp_path / "d.png")
    assert all((tmp_path / f"{n}.png").stat().st_size > 5000 for n in "abcd")


def test_cli_demo_writes_outputs(tmp_path: Path) -> None:
    assert main(["-o", str(tmp_path), "demo", "--duration", "60"]) == 0
    report = json.loads((tmp_path / "demo_report.json").read_text())
    assert report["detector_sensitivity"] >= 0.99
    assert (tmp_path / "demo_strip.png").stat().st_size > 10_000
    assert (tmp_path / "demo_r_peaks.csv").read_text().startswith("r_peak_sample")


def test_cli_csv_without_plots(tmp_path: Path, ecg_csv) -> None:
    path, _ = ecg_csv
    assert main(["-o", str(tmp_path / "out"), "--no-plots", "-v", "csv", str(path), "--column", "ecg_mv"]) == 0
    assert (tmp_path / "out" / "rec_report.json").exists()
    assert not (tmp_path / "out" / "rec_strip.png").exists()


def test_cli_stream(capsys) -> None:
    assert main(["stream", "--duration", "10", "--fast"]) == 0
    out = capsys.readouterr().out
    assert "beat at" in out and "sensitivity 1.000" in out


def test_cli_version(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["--version"])
    assert "ecg-analyze" in capsys.readouterr().out


def test_load_wfdb_with_fake_wfdb(monkeypatch) -> None:
    import sys
    import types

    fake = types.ModuleType("wfdb")
    sig = simulate_ecg(duration=20, seed=0)
    fake.rdheader = lambda record, pn_dir=None: types.SimpleNamespace(fs=360)
    fake.rdrecord = lambda record, pn_dir=None, sampto=None, channels=None: types.SimpleNamespace(
        p_signal=sig.signal[:sampto, None], fs=360
    )
    fake.rdann = lambda record, ext, pn_dir=None, sampto=None: types.SimpleNamespace(
        sample=[*sig.r_peaks, 10], symbol=[*(["N"] * sig.r_peaks.size), "+"]
    )
    monkeypatch.setitem(sys.modules, "wfdb", fake)

    from ecg_analyzer import load_wfdb

    rec = load_wfdb("100", pn_dir="mitdb", seconds=10)
    assert rec.signal.size == 3600 and rec.fs == 360 and rec.name == "mitdb_100"
    assert rec.annotations is not None and rec.annotations.size == sig.r_peaks.size  # "+" is not a beat
