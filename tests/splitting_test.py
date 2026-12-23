import logging

import numpy as np
import polars as pl
import pytest

from dsp_pipeline import Pipeline, PipelineError, split_at_gaps

N = 1000
X = np.sin(np.arange(N))


def recording(*gaps):
    """Rows 0 to 999 at 100 Hz, with the time delayed by so many rows at the given rows."""
    index = np.arange(N, dtype=float)
    for row, rows in gaps:
        index[row:] += rows
    return pl.DataFrame({"time": index / 100, "x": X})


LONG = recording((300, 50), (305, 11), (700, 2000))


def test_parts():
    frame = LONG.clone()
    parts = split_at_gaps(frame)
    assert [p.id for p in parts] == [f"data_part{i}" for i in (1, 2, 3, 4)]
    assert [p.metadata["first_row"] for p in parts] == [0, 300, 305, 700]
    assert {p.metadata["source_id"] for p in parts} == {"data"}
    assert pl.concat([p.time_data for p in parts]).equals(frame) and frame.equals(LONG)


def test_short_parts_are_left_out(caplog):
    parts = split_at_gaps(LONG, min_samples=6)
    assert [(p.id, p.metadata["first_row"]) for p in parts] == [
        ("data_part1", 0), ("data_part2", 305), ("data_part3", 700),
    ]
    assert "1 parts with fewer than 6 samples were left out (5 rows)" in caplog.text
    with pytest.raises(ValueError, match="No part of 'data' has at least 9999"):
        split_at_gaps(LONG, min_samples=9999)
    with pytest.raises(ValueError, match="at least 1"):
        split_at_gaps(LONG, min_samples=0)


def test_only_gaps_that_are_not_restored_split():
    (whole,) = split_at_gaps(recording((500, 10)))
    assert whole.id == "data" and "source_id" not in whole.metadata
    assert len(Pipeline().process(whole).metadata["restored_rows"]) == 10
    assert len(split_at_gaps(recording((500, 11)))) == 2


def test_clock_that_jumps_back():
    parts = split_at_gaps(recording((400, -100), (600, -1)))
    assert [p.time_data.height for p in parts] == [400, 200, 400]
    for result in Pipeline().add("fft", "x").process_many(parts):
        assert result.metadata["sample_rate"] == pytest.approx(100)


@pytest.mark.parametrize(
    "frame,message", [
        ({"x": X}, "needs a 'time' column"),
        ({"time": [0, None, 2], "x": [1, 2, 3]}, "missing values"),
        ({"time": [3, 2, 1], "x": [1, 2, 3]}, "no regular step"),
        ({"time": [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2], "x": range(12)}, "too irregular"),
    ],
)
def test_data_that_cannot_be_split(frame, message):
    with pytest.raises(ValueError, match=message):
        split_at_gaps(frame)


def test_one_row_is_one_part():
    assert len(split_at_gaps({"time": [0.0], "x": [1.0]}, min_samples=1)) == 1


@pytest.mark.parametrize("workers,processes", [(1, False), (2, False), (2, True)])
def test_files(tmp_path, caplog, workers, processes):
    LONG.write_csv(tmp_path / "a.csv")
    recording().write_csv(tmp_path / "b.csv")
    pl.DataFrame({"x": X}).write_csv(tmp_path / "c.csv")
    pipeline = Pipeline().add("savgol_filter", "x")
    with pytest.raises(PipelineError, match="split_gaps=True"):
        pipeline.read(tmp_path / "a.csv", sample_rate=100).run()
    pipeline.read(tmp_path / "*.csv", split_gaps=True)
    with caplog.at_level(logging.INFO):
        results = pipeline.run(workers, processes, on_error="skip")
    # The part with 5 rows is too short for the filter; the other parts are not affected.
    assert [r.id for r in results] == ["a_part1", "a_part3", "a_part4", "b"]
    assert [(f.id, f.path.name) for f in pipeline.failures] == [("a_part2", "a.csv"), ("c", "c.csv")]
    assert "Finished: 4 processed, 2 failed" in caplog.text
    assert caplog.text.count("split into 4 parts") == 1
    with pytest.raises(PipelineError, match="a_part2"):
        pipeline.run(workers, processes)


def test_yaml_and_paths(tmp_path):
    LONG.write_csv(tmp_path / "a.csv")
    config = tmp_path / "p.yaml"
    config.write_text(
        "data: {files: a.csv, split_gaps: true, min_samples: 100}\n"
        "instructions:\n"
        "  - {operation: mean, columns: x}\n"
        f"  - {{operation: basic_export, columns: x, kwargs: {{path: '{tmp_path}/out_{{id}}.csv'}}}}\n",
    )
    assert len(Pipeline.from_yaml(config).run()) == 3
    assert len(list(tmp_path.glob("out_a_part*.csv"))) == 3
    config.write_text(config.read_text().replace("_{id}", ""))
    with pytest.raises(PipelineError, match="same path"):
        Pipeline.from_yaml(config).run()
