"""Formats seen in public recordings: sensor logs, NOAA CO2 and SILSO sunspot files."""

import numpy as np
import polars as pl
import pytest

from dsp_pipeline import Pipeline, PipelineError, read_data
from dsp_pipeline.load import CSVFileReader

STAMPS = [f"2024-01-01 00:{i:02}:00" for i in range(60)]
LOG = "timestamp,value\n" + "".join(f"{stamp},{i}\n" for i, stamp in enumerate(STAMPS))


def write(tmp_path, text):
    path = tmp_path / "a.csv"
    path.write_text(text)
    return path


def test_time_column_with_another_name(tmp_path):
    path = write(tmp_path, LOG)
    frame = pl.read_csv(path)
    pipeline = Pipeline().add("fft", "value")
    with pytest.raises(PipelineError, match=r"available: \['timestamp', 'value'\].*time_column="):
        pipeline.process(path)
    config = tmp_path / "p.yaml"
    config.write_text(
        "data: {files: a.csv, time_column: timestamp}\n"
        "instructions: [{operation: fft, columns: value}]",
    )
    name = {"time_column": "timestamp"}
    results = [
        pipeline.process(path, **name),
        pipeline.process(frame, **name),
        *pipeline.process_many([path, frame], **name),
        *pipeline.read(path, **name).run(),
        *Pipeline.from_yaml(config).run(),
    ]
    assert len(results) == 6
    for result in results:
        assert result.time_data.columns == ["time", "value"]
        assert result.metadata["sample_rate"] == pytest.approx(1 / 60)


def test_wrong_time_column(tmp_path):
    path = write(tmp_path, "time,t,x\n0,0,1\n1,1,2\n")
    with pytest.raises(ValueError, match="'when' not found; available"):
        read_data(path, time_column="when")
    with pytest.raises(ValueError, match="column 'time' besides"):
        read_data(path, time_column="t")
    assert read_data(path, time_column="time").time_data.columns == ["time", "t", "x"]


@pytest.mark.parametrize("names", ["time,x\n", "# time, x\n"])
@pytest.mark.parametrize("comments", ["#\n", "# from a, b and c; d\n# free to use\n"])
def test_comments_at_the_top(tmp_path, names, comments):
    path = write(tmp_path, f"{comments}{names}0.0,1.5\n0.1,2.5\n")
    frame = read_data(path).time_data
    assert frame.columns == ["time", "x"] and frame.rows() == [(0, 1.5), (0.1, 2.5)]


def test_comments_with_own_column_names_or_options(tmp_path):
    path = write(tmp_path, "# time;x\n0,5;1,5\n")
    assert read_data(path, columns=["a", "b"]).time_data.rows() == [(0.5, 1.5)]
    path = write(tmp_path, "#1\n#2\n")
    frame = CSVFileReader().read(path, {"has_header": True}, skip_rows=0)
    assert frame.columns == ["#1"]


def test_padded_numbers_and_marks_for_missing_values(tmp_path):
    path = write(tmp_path, "x;y;name;code\n  1,5; 1;a; 1\n -2,5;NA;b;x2\n  -1;;c; 3\n")
    frame = read_data(path, missing_values=[-1]).time_data
    assert frame["x"].to_list() == [1.5, -2.5, None]
    assert frame["y"].to_list() == [1, None, None]
    assert frame["name"].to_list() == ["a", "b", "c"]
    assert frame["code"].dtype == pl.String  # not only numbers, so nothing is changed


def test_text_stays_text_if_types_are_given(tmp_path):
    path = write(tmp_path, "id\n007\n008\n")
    frame = CSVFileReader().read(path, {"has_header": True}, schema_overrides={"id": pl.String})
    assert frame["id"].to_list() == ["007", "008"]


def test_missing_values_do_not_touch_the_time(tmp_path):
    path = write(tmp_path, "time,x,n\n-1,-1,5\n0,2.5,-1\n1,-999.99,7\n")
    frame = read_data(path, missing_values=[-1, -999.99]).time_data
    assert frame.rows() == [(-1, None, 5), (0, 2.5, None), (1, None, 7)]


def test_uneven_times_are_located():
    time = np.arange(100.0)
    time[40:] -= 11  # as when a clock is set back
    with pytest.raises(PipelineError, match="step after row 39 is -10 s, but 1 s is typical"):
        Pipeline().add("fft", "x").process({"time": time, "x": time})
