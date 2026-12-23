"""Tests of the concrete DSP operations against signals with known properties."""

import subprocess
import sys

import numpy as np
import polars as pl
import pytest

from dsp_pipeline.data import DataInterface
from dsp_pipeline.instructions.frequency_analysis import FFT, Bode, Welch
from dsp_pipeline.instructions.statistic_analysis import Mean, Std
from dsp_pipeline.instructions.time_frequency_analysis import CWT, DWT, STFT
from dsp_pipeline.instructions.time_operations import (
    Convolve,
    Decimate,
    Derivative,
    FirFilter,
    Hilbert,
    IirFilter,
    Integral,
    MedianFilter,
    PeakFinding,
    Resample,
    SavgolFilter,
)

RATE = 1000.0
T = np.arange(2000) / RATE
SLOW = np.sin(2 * np.pi * 10 * T)
FAST = 0.5 * np.sin(2 * np.pi * 200 * T)
MIDDLE = slice(300, -300)


def make(metadata=None, **columns):
    columns = columns or {"x": SLOW + FAST}
    size = len(next(iter(columns.values())))
    frame = pl.DataFrame({"time": np.arange(size) / RATE, **columns})
    return DataInterface(id="test", metadata=metadata or {}, data=frame)


def run(operation, data, cols=("x",), **params):
    assert operation.execute(data, list(cols), params) is data
    return data


def x(data, col="x"):
    return data.time_data[col].to_numpy()


def test_all_operations_are_registered_on_import(tmp_path):
    # In a fresh process, because other tests clear the register.
    code = (
        "from dsp_pipeline.instructions.instruction import INSTRUCTION_REGISTER as r;"
        "print(' '.join(sorted(r)))"
    )
    env = {"PYTHONPATH": ":".join(p for p in sys.path if p)}
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env, cwd=tmp_path,
    )
    assert out.stdout.splitlines()[-1].split() == sorted(
        "basic_export bode convolve cwt decimate derivative detrend dwt fft fill_gaps fir_filter hilbert "
        "iir_filter integral mean medfilt peak_finding plot_bode plot_histogram plot_psd plot_scalogram "
        "plot_signal plot_spectrogram plot_spectrum resample savgol_filter std stft welch".split(),
    )


@pytest.mark.parametrize("operation", [IirFilter(), FirFilter()])
@pytest.mark.parametrize(
    "btype,cutoff,expected", [
        ("lowpass", 50, SLOW), ("highpass", 100, FAST), ("bandpass", [150, 250], FAST),
        ("bandstop", [100, 300], SLOW),
    ],
)
def test_filters_separate_two_sines(operation, btype, cutoff, expected):
    data = run(operation, make(), cutoff=cutoff, btype=btype)
    np.testing.assert_allclose(x(data)[MIDDLE], expected[MIDDLE], atol=0.03)


def test_causal_filter_does_not_use_future_samples():
    step = np.r_[np.zeros(1000), np.ones(1000)]
    for operation in (IirFilter(), FirFilter()):
        data = run(operation, make(x=step), cutoff=50, zero_phase=False)
        np.testing.assert_allclose(x(data)[:1000], 0, atol=1e-12)


def test_derivative_and_integral():
    w = 2 * np.pi * 10
    data = run(Derivative(), make(x=SLOW), suffix="_d")
    np.testing.assert_allclose(x(data, "x_d")[1:-1], w * np.cos(w * T)[1:-1], atol=0.1)
    np.testing.assert_array_equal(x(data), SLOW)
    data = run(Integral(), make(x=SLOW))
    np.testing.assert_allclose(x(data), (1 - np.cos(w * T)) / w, atol=1e-4)
    second = run(Derivative(), make(x=T**2), order=2)
    np.testing.assert_allclose(x(second)[5:-5], 2, atol=1e-6)


def test_hilbert_outputs():
    np.testing.assert_allclose(x(run(Hilbert(), make(x=3 * SLOW))), 3, atol=1e-6)
    data = run(Hilbert(), make(x=SLOW), output="frequency")
    np.testing.assert_allclose(x(data), 10, atol=1e-6)
    with pytest.raises(ValueError, match="Unknown Hilbert output"):
        run(Hilbert(), make(), output="nope")


def test_smoothing():
    spike = np.zeros(50)
    spike[20] = 9
    np.testing.assert_array_equal(x(run(MedianFilter(), make(x=spike))), 0)
    average = x(run(Convolve(), make(x=spike), kernel=[1, 1, 1], normalize=True))
    np.testing.assert_allclose(average[18:23], [0, 3, 3, 3, 0], atol=1e-12)
    # A cubic is reproduced exactly by a third order fit.
    np.testing.assert_allclose(x(run(SavgolFilter(), make(x=T**3))), T**3, atol=1e-9)


def test_kernel_longer_than_signal_keeps_length():
    assert len(x(run(Convolve(), make(x=np.ones(5)), kernel=[1.0] * 9))) == 5


def test_peak_finding_keeps_signal_and_marks_peaks():
    data = run(PeakFinding(), make(x=SLOW), height=0.9)
    np.testing.assert_array_equal(x(data), SLOW)
    peaks = data.time_data.filter(pl.col("x_peak"))["time"].to_numpy()
    np.testing.assert_allclose(peaks, 0.025 + 0.1 * np.arange(20), atol=1e-9)


@pytest.mark.parametrize(
    "operation,params,rate", [
        (Decimate(), {"factor": 4}, 250), (Resample(), {"target_rate": 250}, 250),
        (Resample(), {"target_rate": 1500}, 1500),
    ],
)
def test_rate_changes(operation, params, rate):
    shared = {"sample_rate": RATE}
    data = run(operation, make(metadata=shared, x=SLOW + FAST, other=SLOW), **params)
    assert data.time_data.columns == ["time", "x"]
    assert data.metadata["sample_rate"] == pytest.approx(rate)
    assert shared == {"sample_rate": RATE}
    time = x(data, "time")
    np.testing.assert_allclose(np.diff(time), 1 / rate)
    expected = np.sin(2 * np.pi * 10 * time)
    if rate > 400:
        expected += 0.5 * np.sin(2 * np.pi * 200 * time)
    np.testing.assert_allclose(x(data)[50:-50], expected[50:-50], atol=0.03)


@pytest.mark.parametrize("size", [1000, 1001])
@pytest.mark.parametrize("window", ["boxcar", "hann"])
def test_fft_amplitude(size, window):
    # The frequency falls exactly on a bin for both lengths.
    t = np.arange(size) / RATE
    signal = 2 + 3 * np.cos(2 * np.pi * (100 * RATE / size) * t)
    result = run(FFT(), make(x=signal), window=window).frequency_data
    assert result["x_magnitude"][0] == pytest.approx(2)
    assert result["x_magnitude"][100] == pytest.approx(3)
    assert result["x_phase"][100] == pytest.approx(0, abs=1e-6)


def test_fft_nyquist_is_not_doubled():
    result = run(FFT(), make(x=np.tile([1.0, -1.0], 50))).frequency_data
    assert result["x_magnitude"][-1] == pytest.approx(1)


def test_welch_integrates_to_signal_power():
    noise = np.random.default_rng(0).normal(0, 2, 50_000)
    result = run(Welch(), make(x=noise)).frequency_data
    assert np.trapezoid(result["x_psd"], result["frequency"]) == pytest.approx(4, rel=0.05)


def test_results_share_a_frame_without_losing_rows():
    data = run(FFT(), make())
    run(Welch(), data)
    run(Welch(), data, nperseg=100)
    frame = data.frequency_data
    assert set(frame.columns) == {"frequency", "x_magnitude", "x_phase", "x_psd"}
    assert frame["frequency"].is_sorted() and frame["frequency"].is_unique().all()
    assert frame["x_magnitude"].drop_nulls().len() == 1001
    assert frame["x_psd"].drop_nulls().len() == 51


def test_bode_recovers_gain_and_delay():
    noise = np.random.default_rng(0).normal(size=20_000)
    delayed = 2 * np.r_[0, noise[:-1]]
    data = run(Bode(), make(u=noise, y=delayed), cols=["u", "y"])
    frame = data.frequency_data.filter(pl.col("frequency").is_between(20, 400))
    np.testing.assert_allclose(frame["y_gain_db"], 20 * np.log10(2), atol=0.1)
    np.testing.assert_allclose(frame["y_phase_deg"], -360 * frame["frequency"] / RATE, atol=1)
    assert frame["y_coherence"].min() > 0.99
    with pytest.raises(ValueError, match="output column"):
        run(Bode(), make())


@pytest.mark.parametrize("operation,column", [(STFT(), "x_stft"), (CWT(), "x_cwt")])
def test_time_frequency_follows_a_frequency_step(operation, column):
    step = np.where(T < 1, np.sin(2 * np.pi * 50 * T), np.sin(2 * np.pi * 200 * T))
    frame = run(operation, make(x=step)).time_frequency_data
    for low, high, expected in [(0.3, 0.7, 50), (1.3, 1.7, 200)]:
        part = frame.filter(pl.col("time").is_between(low, high))
        strongest = part.group_by("frequency").agg(pl.col(column).mean()).sort(column)[-1]
        assert strongest["frequency"][0] == pytest.approx(expected, rel=0.06)


def test_dwt_preserves_energy():
    signal = np.random.default_rng(0).normal(size=1024)
    frame = run(DWT(), make(x=signal), level=4).time_frequency_data
    assert frame.height == 1024
    assert frame["frequency"].n_unique() == 5
    assert (frame["x_dwt"] ** 2).sum() == pytest.approx((signal**2).sum())


def test_statistics():
    data = make(x=np.array([1.0, 2, 3, 4]), y=np.array([2.0, 2, 2, 2]))
    run(Mean(), data, cols=["x"])
    run(Std(), data, cols=["x", "y"])
    run(Mean(), data, cols=["y"])
    rows = {row["column"]: row for row in data.statistics_data.to_dicts()}
    assert rows["x"]["mean"] == 2.5 and rows["y"]["mean"] == 2
    assert rows["x"]["std"] == pytest.approx(np.std([1, 2, 3, 4], ddof=1))
    assert rows["y"]["std"] == 0


def test_sample_rate_sources():
    params = {"cutoff": 50}
    from_time = x(run(IirFilter(), make(), **params))
    explicit = x(run(IirFilter(), make({"sample_rate": RATE}), sample_rate=RATE, **params))
    np.testing.assert_allclose(from_time, explicit)
    data = make()
    data.time_data = data.time_data.drop("time")
    with pytest.raises(ValueError, match="Unknown sample rate"):
        run(IirFilter(), data, **params)
    data = make()
    data.time_data = data.time_data.with_columns(pl.col("time") ** 2)
    with pytest.raises(ValueError, match="not uniformly"):
        run(IirFilter(), data, **params)


@pytest.mark.parametrize("operation", [SavgolFilter(), Decimate(), FFT(), Bode(), Mean()])
def test_invalid_input_raises(operation):
    for cols in (None, [], ["missing"]):
        with pytest.raises(ValueError):
            operation.execute(make(), cols, {})
    gap = SLOW.copy()
    gap[5] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        operation.execute(make(x=gap, y=gap), ["x", "y"], {})


def test_misspelled_parameter_raises():
    with pytest.raises(TypeError, match="cutof"):
        run(IirFilter(), make(), cutof=50)
