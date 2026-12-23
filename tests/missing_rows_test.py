import logging
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from dsp_pipeline import Pipeline, PipelineError, read_data

N = 1000
T = np.arange(N) / 1000
CLEAN = np.sin(2 * np.pi * 20 * T)


def without(*rows, time=T):
    keep = np.setdiff1d(np.arange(N), rows)
    return pl.DataFrame({"time": time, "x": CLEAN}).select(pl.all().gather(keep))


@pytest.mark.parametrize("rate", [None, 1000])
@pytest.mark.parametrize("rows", [[500], [1], [998], [10, 11, 12], [5, 300, 301, 900]])
def test_few_missing_rows_are_restored(caplog, rate, rows):
    result = Pipeline().add("fft", "x").process(without(*rows), sample_rate=rate)
    np.testing.assert_allclose(result.time_data["time"], T, atol=1e-12)
    np.testing.assert_allclose(result.time_data["x"], CLEAN, atol=0.04)
    kept = np.setdiff1d(np.arange(N), rows)
    np.testing.assert_array_equal(result.time_data["x"].gather(kept), CLEAN[kept])
    assert result.metadata["restored_rows"] == rows
    assert result.metadata["sample_rate"] == pytest.approx(1000)
    assert result.frequency_data["x_magnitude"][20] == pytest.approx(1, abs=1e-3)
    (record,) = [r for r in caplog.records if "restored" in r.message]
    assert record.levelno == logging.WARNING
    assert "'data'" in record.message and f"first at row {rows[0]}" in record.message


def test_complete_data_is_not_touched(caplog):
    result = Pipeline().process(without(), sample_rate=1000)
    assert result.time_data.equals(without())
    assert "restored_rows" not in result.metadata and not caplog.records


@pytest.mark.parametrize("rate", [None, 1000])
@pytest.mark.parametrize(
    "rows,message", [
        (range(100, 111), "11 rows .* the longest gap has 11 rows and follows row 99"),
        (range(1, 999, 15), "67 rows .6.7%. are missing"),
        (range(200, 700), "500 rows .50.0%. are missing"),
    ],
)
def test_many_missing_rows_are_an_error(rate, rows, message):
    with pytest.raises(PipelineError, match=f"Cannot use 'data': {message}"):
        Pipeline().add("fft", "x").process(without(*rows), sample_rate=rate)


def test_limits():
    pipeline = Pipeline().add("fft", "x")
    assert len(pipeline.process(without(*range(100, 110))).metadata["restored_rows"]) == 10
    assert len(pipeline.process(without(*range(1, 999, 20))).metadata["restored_rows"]) == 50
    # A single row may be missing from a short recording as well.
    short = pipeline.process({"time": [0, 1, 3, 4], "x": [0, 1, 3, 4]})
    assert short.time_data["x"].to_list() == [0, 1, 2, 3, 4]


def test_many_missing_rows_only_warn_if_the_rate_is_not_needed(caplog):
    frame = without(*range(200, 700))
    result = Pipeline().add("mean", "x").process(frame)
    assert result.time_data.equals(frame)
    assert "left as it is" in caplog.text


def test_jitter_is_not_mistaken_for_missing_rows():
    rng = np.random.default_rng(0)
    for scale in (1e-5, 5e-5, 2e-4):
        time = np.sort(T + rng.normal(0, scale, N))
        result = Pipeline().process(without(time=time), sample_rate=1000)
        assert result.time_data.height == N
    time = T + rng.uniform(-1e-4, 1e-4, N)
    result = Pipeline().process(without(400, 401, time=time), sample_rate=1000)
    assert result.metadata["restored_rows"] == [400, 401]


def test_irregular_times_must_cover_the_right_duration():
    time = np.sort(np.random.default_rng(0).uniform(0, 1, N))
    assert Pipeline().process(without(time=time), sample_rate=1000).time_data.height == N
    time[700:] += 0.4  # typical steps still fit in places, but the total does not
    with pytest.raises(PipelineError):
        Pipeline().process(without(time=time), sample_rate=1000)


@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
@pytest.mark.parametrize("zone", [None, "Europe/Warsaw"])
def test_dates_and_other_columns(unit, zone):
    times = [datetime(2026, 1, 1) + timedelta(milliseconds=i) for i in range(N)]
    frame = pl.DataFrame({
        "time": pl.Series(times, dtype=pl.Datetime(unit)).dt.replace_time_zone(zone),
        "count": range(N),
        "label": ["a"] * N,
        "ok": [True] * N,
        "gappy": [None if i == 499 else 1.0 for i in range(N)],
    })
    keep = [i for i in range(N) if i not in (500, 501)]
    table = Pipeline().process(frame.select(pl.all().gather(keep)), sample_rate=1000).time_data
    assert table["time"].equals(frame["time"])
    assert table["count"].to_list() == list(range(N))
    assert table["label"][499:503].to_list() == ["a", None, None, "a"]
    assert table["ok"][499:503].to_list() == [True, None, None, True]
    assert table["gappy"].null_count() == 3  # nothing to interpolate from


@pytest.mark.parametrize("workers,processes", [(1, False), (2, False), (2, True)])
def test_files_with_skip(tmp_path, caplog, capfd, workers, processes):
    without(500).write_csv(tmp_path / "few.csv")
    without(*range(200, 700)).write_csv(tmp_path / "many.csv")
    pipeline = Pipeline().add("fft", "x").read(tmp_path / "*.csv")
    (result,) = pipeline.run(workers, processes, on_error="skip")
    assert result.id == "few" and result.metadata["restored_rows"] == [500]
    assert [failure.id for failure in pipeline.failures] == ["many"]
    # Also from worker processes, where the main program would not see it otherwise.
    assert caplog.text.count("1 missing row (0.10%) restored") == 1
    assert "restored" not in capfd.readouterr().err
    # Reading alone does not change anything.
    assert read_data(tmp_path / "few.csv").time_data.height == N - 1


def test_fill_gaps_logs_a_warning(caplog):
    Pipeline().add("fill_gaps", "x", "y", method="zero").process({"x": [1, None], "y": [1, 2]})
    assert "'data': missing values were filled (zero): 1 in 'x'" in caplog.text
    assert "in 'y'" not in caplog.text


def test_step_messages_from_processes_reach_the_log(caplog):
    with caplog.at_level(logging.DEBUG):
        Pipeline().add("mean", "x").process_many([[1.0], [2.0]], workers=2, processes=True)
    messages = [r.message for r in caplog.records if "(mean) on" in r.message]
    assert len(messages) == 2 and "'data_1' took" in messages[0]
