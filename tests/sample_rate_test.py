"""Tests of how the sample rate is found and checked."""

from datetime import datetime

import numpy as np
import polars as pl
import pytest

from dsp_pipeline import Pipeline, PipelineError, algorithm, plots, read_data
from dsp_pipeline.instructions.instruction import INSTRUCTION_REGISTER
from dsp_pipeline.instructions.time_operations import Decimate, Resample

T = np.arange(1000) / 1000
X = np.sin(2 * np.pi * 20 * T)
START = datetime(2026, 1, 1, 12)


@pytest.fixture(autouse=True)
def operations():
    """Provide a step that needs the rate, and restore the register."""
    saved = dict(INSTRUCTION_REGISTER)

    @algorithm("statistic")
    def rate(x, *, sample_rate):
        return sample_rate

    INSTRUCTION_REGISTER.update({"decimate": Decimate(), "resample": Resample()})
    yield
    INSTRUCTION_REGISTER.clear()
    INSTRUCTION_REGISTER.update(saved)


def used_rate(data, **options):
    result = Pipeline().add("rate", "x").process(data, **options)
    rate = result.statistics_data["rate"][0]
    assert result.metadata["sample_rate"] == rate
    return rate


def dates(unit="us", zone=None):
    offsets = pl.Series(np.arange(1000) * 1_000_000).cast(pl.Duration("ns"))
    return (pl.Series([START] * 1000, dtype=pl.Datetime(unit, zone)) + offsets).rename("time")


@pytest.mark.parametrize("unit,factor", [("s", 1), ("ms", 1e3), ("us", 1e6), ("ns", 1e9)])
def test_time_units(unit, factor):
    data = {"time": T * factor, "x": X}
    assert used_rate(data, time_unit=unit) == 1000
    assert used_rate(data, time_unit=unit, sample_rate=1000) == 1000
    integers = {"time": np.arange(1000) * 5, "x": X}
    assert used_rate(integers, time_unit=unit) == pytest.approx(factor / 5)


def test_wrong_time_unit_is_explained():
    with pytest.raises(ValueError, match="Unknown time_unit 'min'"):
        used_rate({"time": T, "x": X}, time_unit="min")
    for data in (X, {"time": dates(), "x": X}):
        with pytest.raises(ValueError, match="column with numbers"):
            used_rate(data, time_unit="ms")


@pytest.mark.parametrize(
    "given,message", [
        (100, "given as 100 Hz, but column 'time' says 1000 Hz"),
        (1e6, "look like ms; set time_unit='ms'"), (1e9, "look like us"), (1e12, "look like ns"),
        (1011, "says 1000 Hz"), (0, "must be positive"),
    ],
)
def test_contradicting_rate_stops_even_if_no_step_needs_it(given, message):
    with pytest.raises(PipelineError, match=message):
        Pipeline().process({"time": T, "x": X}, sample_rate=given)


def test_contradicting_rate_in_a_step():
    pipeline = Pipeline().add("rate", "x", sample_rate=100)
    with pytest.raises(PipelineError, match="says 1000 Hz"):
        pipeline.process({"time": T, "x": X})
    with pytest.raises(PipelineError, match="sets a sample rate of 100 Hz, but the data has 1000"):
        pipeline.process(X, sample_rate=1000)
    # The original rate is no longer right after decimation.
    pipeline = Pipeline().add("decimate", "x", factor=2).add("rate", "x", sample_rate=1000)
    with pytest.raises(PipelineError, match="the data has 500 Hz"):
        pipeline.process(X, sample_rate=1000)


def test_irregular_times_with_a_fitting_rate_are_accepted():
    jitter = T + np.random.default_rng(0).normal(0, 2e-4, T.size)
    gap = np.where(T < 0.5, T, T + 60)
    coarse = np.floor(np.arange(1000) / 100)  # 100 Hz, but times in whole seconds
    missing = np.where(T == 0.5, np.nan, T)
    assert used_rate({"time": jitter, "x": X}, sample_rate=1000) == 1000
    with pytest.raises(PipelineError, match="rows .* are missing"):
        used_rate({"time": gap, "x": X}, sample_rate=1000)
    assert used_rate({"time": coarse, "x": X}, sample_rate=100.0) == 100
    assert used_rate({"time": missing, "x": X}, sample_rate=1000) == 1000
    with pytest.raises(PipelineError, match="not uniformly.*set 'sample_rate'"):
        used_rate({"time": jitter, "x": X})
    with pytest.raises(PipelineError, match="not increasing"):
        used_rate({"time": T[::-1], "x": X}, sample_rate=1000)


@pytest.mark.parametrize(
    "time", [
        dates("ms"), dates("us"), dates("ns", "Europe/Warsaw"),
        pl.Series(np.arange(1000)).cast(pl.Duration("ms")),
    ],
)
def test_dates_and_durations(time):
    data = pl.DataFrame({"time": time, "x": X})
    assert used_rate(data) == 1000
    with pytest.raises(PipelineError, match="says 1000 Hz"):
        used_rate(data, sample_rate=50)
    for step in ({"factor": 4}, {"target_rate": 250}):
        name = "decimate" if "factor" in step else "resample"
        result = Pipeline().add(name, "x", **step).add("rate", "x").process(data)
        assert result.statistics_data["rate"][0] == 250
        new = result.time_data["time"]
        assert new.cast(time.dtype).to_list() == time.gather_every(4).to_list()
    plots.signal(data, "x").canvas.draw()


def test_daily_dates():
    days = pl.date_range(START.date(), datetime(2026, 1, 10).date(), eager=True)
    data = pl.DataFrame({"time": days, "x": np.arange(10.0)})
    assert used_rate(data) == pytest.approx(1 / 86400)
    result = Pipeline().add("resample", "x", target_rate=2 / 86400).process(data)
    assert result.time_data["time"][1] == datetime(2026, 1, 1, 12)


def test_dates_in_csv_files(tmp_path):
    pl.DataFrame({"time": dates(), "x": X}).write_csv(tmp_path / "a.csv")
    assert used_rate(tmp_path / "a.csv") == 1000
    (tmp_path / "b.csv").write_text("time,x\nnoon,1\nevening,2\n")
    with pytest.raises(PipelineError, match="has the type String"):
        used_rate(tmp_path / "b.csv")
    assert used_rate(tmp_path / "b.csv", sample_rate=5) == 5


def test_time_unit_from_read_yaml_and_many(tmp_path):
    pl.DataFrame({"time": T * 1000, "x": X}).write_csv(tmp_path / "a.csv")
    assert read_data(tmp_path / "a.csv", time_unit="ms").time_data["time"][-1] == 0.999
    config = tmp_path / "p.yaml"
    config.write_text(
        "data: {files: a.csv, time_unit: ms}\ninstructions: [{operation: rate, columns: x}]",
    )
    pipeline = Pipeline.from_yaml(config)
    many = pipeline.process_many([tmp_path / "a.csv", {"time": T * 1000, "x": X}], time_unit="ms")
    for result in [*pipeline.run(), *many]:
        assert result.metadata["sample_rate"] == 1000
