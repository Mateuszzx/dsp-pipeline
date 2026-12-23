"""Tests of skipping and reporting items that fail."""

import csv

import numpy as np
import pytest

from dsp_pipeline import Failure, Pipeline, PipelineError
from dsp_pipeline.cli import main
from dsp_pipeline.instructions.export import BasicExporter
from dsp_pipeline.instructions.instruction import INSTRUCTION_REGISTER
from dsp_pipeline.instructions.statistic_analysis import Mean

MODES = [(1, False), (3, False), (2, True)]


@pytest.fixture(autouse=True)
def register():
    """Provide the operations even if other tests cleared the register."""
    saved = dict(INSTRUCTION_REGISTER)
    INSTRUCTION_REGISTER.update({"mean": Mean(), "basic_export": BasicExporter()})
    yield
    INSTRUCTION_REGISTER.clear()
    INSTRUCTION_REGISTER.update(saved)


@pytest.fixture
def folder(tmp_path):
    """Good files, one with text instead of numbers, and one that is not a valid table."""
    (tmp_path / "a.csv").write_text("x\n1\n3\n")
    (tmp_path / "b_text.csv").write_text("x\nbad\n2\n")
    (tmp_path / "c.csv").write_text("x\n5\n7\n")
    (tmp_path / "d_broken.csv").write_text("x\n1\n1,2,3\n")
    (tmp_path / "e.csv").write_text("x\n9\n9\n")
    return tmp_path


@pytest.mark.parametrize("workers,processes", MODES)
def test_bad_files_are_skipped_and_reported(folder, workers, processes):
    pipeline = Pipeline().add("mean", "x").read(folder / "*.csv")
    results = pipeline.run(workers, processes, on_error="skip")
    assert [(r.id, r.statistics_data["mean"][0]) for r in results] == [("a", 2), ("c", 6), ("e", 9)]
    text, broken = pipeline.failures
    assert text.id == "b_text" and text.path == folder / "b_text.csv"
    assert "Step 1 (mean) failed for 'b_text'" in text.error and "not numeric" in text.error
    assert broken.id == "d_broken" and f"Cannot read '{broken.path}'" in broken.error


@pytest.mark.parametrize("workers,processes", MODES)
def test_first_bad_file_stops_by_default(folder, workers, processes):
    pipeline = Pipeline().add("mean", "x").read(folder / "*.csv")
    with pytest.raises(PipelineError, match="b_text"):
        pipeline.run(workers, processes)
    assert pipeline.failures == []
    with pytest.raises(PipelineError, match=r"Cannot read '.*d_broken\.csv'"):
        pipeline.read(folder / "d*.csv").run(workers, processes)


def test_process_many_reports_items_in_memory():
    pipeline = Pipeline().add("mean", "x")
    items = [[1.0, 3.0], 5, [np.nan], "missing.csv", [4.0]]
    results = pipeline.process_many(items, on_error="skip")
    assert [r.id for r in results] == ["data_1", "data_5"]
    assert [f.id for f in pipeline.failures] == ["data_2", "data_3", "missing"]
    assert pipeline.failures[0] == Failure("data_2", None, pipeline.failures[0].error)
    assert "Cannot use int" in pipeline.failures[0].error
    with pytest.raises(TypeError):
        pipeline.process_many(items)


def test_failures_belong_to_the_latest_run(folder):
    pipeline = Pipeline().add("mean", "x").read(folder / "*.csv")
    unfinished = pipeline.stream(on_error="skip")
    next(unfinished)
    pipeline.read(folder / "a.csv").run(on_error="skip")
    list(unfinished)
    assert pipeline.failures == []


def test_setup_mistakes_are_not_skipped(folder):
    pipeline = Pipeline().add("basic_export", "x", path=str(folder / "out" / "same.csv"))
    (folder / "out").mkdir()
    with pytest.raises(PipelineError, match="same path"):
        pipeline.read(folder / "[ac].csv").run(on_error="skip")
    with pytest.raises(PipelineError, match="'stop' or 'skip'"):
        pipeline.run(on_error="ignore")


def test_command_line(folder, caplog, monkeypatch):
    monkeypatch.chdir(folder)
    config = folder / "p.yaml"
    config.write_text("data: {files: '*.csv'}\ninstructions: [{operation: mean, columns: x}]")
    out = folder / "out"
    assert main(["run", str(config), "-o", str(out), "--skip-errors"]) == 1
    assert "Finished: 3 processed, 2 failed" in caplog.text
    assert "Skipped 'b_text': Step 1 (mean) failed" in caplog.text
    (log_file,) = (folder / "logs").glob("*.log")
    text = log_file.read_text()
    assert "Skipped 'b_text'" in text and "Processed 'a'" in text and "e_statistics.csv" in text
    assert "\033[" not in text and "\033[" not in caplog.text
    with open(out / "failures.csv", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [row["id"] for row in rows] == ["b_text", "d_broken"]
    assert rows[0]["file"].endswith("b_text.csv") and rows[0]["error"]
    assert (out / "e_statistics.csv").exists()

    assert main(["run", str(config), "-o", str(folder / "stopped")]) == 1
    assert caplog.records[-1].levelname == "ERROR" and "b_text" in caplog.records[-1].message
    for name in ("b_text", "d_broken"):
        (folder / f"{name}.csv").unlink()
    assert main(["run", str(config), "-o", str(out), "--skip-errors"]) == 0
    assert (out / "failures.csv").read_text().splitlines() == ["id,file,error"]


def test_unreadable_file_on_the_command_line_is_a_clear_error(folder, capsys, monkeypatch):
    monkeypatch.chdir(folder)
    config = folder / "p.yaml"
    config.write_text("data: {files: 'd*.csv'}\ninstructions: [{operation: mean, columns: x}]")
    assert main(["run", str(config), "-o", str(folder / "out")]) == 1
    assert "Cannot read" in capsys.readouterr().err


def test_steps_are_not_logged_by_default(folder, caplog, monkeypatch):
    monkeypatch.chdir(folder)
    config = folder / "p.yaml"
    config.write_text("data: {files: a.csv}\ninstructions: [{operation: mean, columns: x}]")
    assert main(["run", str(config), "-o", "out"]) == 0
    assert "took" not in caplog.text


def test_verbose_flag(folder, caplog, monkeypatch):
    monkeypatch.chdir(folder)
    config = folder / "p.yaml"
    config.write_text("data: {files: a.csv}\ninstructions: [{operation: mean, columns: x}]")
    assert main(["run", str(config), "-o", "out", "--verbose"]) == 0
    assert "Step 1 (mean) on 'a' took" in caplog.text


def test_library_logs_without_creating_files(folder, caplog, monkeypatch):
    monkeypatch.chdir(folder)
    Pipeline().add("mean", "x").read("*.csv").run(on_error="skip")
    assert [r.levelname for r in caplog.records].count("WARNING") == 2
    assert not (folder / "logs").exists()
