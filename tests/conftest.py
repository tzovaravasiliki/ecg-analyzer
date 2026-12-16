import matplotlib
import pytest

from ecg_analyzer import SyntheticECG, simulate_ecg

matplotlib.use("Agg")


@pytest.fixture(scope="session")
def ecg_60s() -> SyntheticECG:
    """One minute of clean-ish synthetic ECG at 360 Hz."""
    return simulate_ecg(duration=60, heart_rate=72, seed=11)


@pytest.fixture(scope="session")
def ecg_5min() -> SyntheticECG:
    """Five minutes, long enough for spectral HRV."""
    return simulate_ecg(duration=300, heart_rate=68, noise_std=0.03, seed=12)
