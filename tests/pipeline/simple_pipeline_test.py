"""Tests of the ready to use pipeline, file helpers and command line."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from dsp_pipeline import Pipeline, PipelineError, describe_operation, read_data, save_results
from dsp_pipeline.cli import main
from dsp_pipeline.instructions import instruction
from dsp_pipeline.pipeline import simple_pipeline

EXAMPLES = Path(__file__).parents[2] / "examples"
T = np.arange(1000) / 1000


@pytest.fixture(autouse=True)
def register(monkeypatch):
    """Provide the operations even if other tests cleared the global register."""
    from dsp_pipeline.instructions import frequency_analysis, statistic_analysis, time_operations

    classes = [
        time_operations.Detrend, time_operations.IirFilter, time_operations.Decimate,
        frequency_analysis.FFT, statistic_analysis.Std,
    ]
    operations = {cls.instruction_name: cls() for cls in classes}
    monkeypatch.setattr(instruction, "INSTRUCTION_REGISTER", operations)
    monkeypatch.setattr(simple_pipeline, "INSTRUCTION_REGISTER", operations)


@pytest.fixture
def frame():
    return pl.DataFrame({"time": T, "x": T + np.sin(2 * np.pi * 20 * T)})


def test_process_leaves_input_unchanged(frame):
    data = Pipeline().process(frame)
    result = Pipeline().add("decimate", "x", factor=2).add("fft", "x").process(data)
    assert result.time_data.height == 500 and result.frequency_data is not None
    assert data.time_data.equals(frame) and data.frequency_data is None and data.metadata == {}


def test_run_and_save_many_files(frame, tmp_path):
    for name in ("b", "a"):
        frame.write_csv(tmp_path / f"{name}.csv")
    pipeline = Pipeline().add("std", "x").read(tmp_path / "*.csv")
    results = pipeline.run()
    assert [r.id for r in results] == ["a", "b"]
    assert len(pipeline.run()) == 2
    files = save_results(results, tmp_path / "new" / "out")
    assert [f.name for f in files] == [
        "a_time.csv", "a_statistics.csv", "b_time.csv", "b_statistics.csv",
    ]
    with pytest.raises(ValueError, match="share the ids"):
        save_results([results[0], results[0]], tmp_path)


def test_read_files_without_header(tmp_path):
    values = np.column_stack([T, T**2])
    np.savetxt(tmp_path / "a.csv", values, delimiter=",")
    np.save(tmp_path / "b.npy", values)
    for name in ("a.csv", "b.npy"):
        data = read_data(tmp_path / name, sample_rate=1000, columns=["time", "x"])
        assert data.time_data.shape == (1000, 2)
        assert data.metadata == {"sample_rate": 1000}


@pytest.mark.parametrize(
    "step,message", [
        (("detrend",), "no columns given"),
        (("detrend", "y"), r"Step 1 \(detrend\) cannot work for 'data'.*\['time', 'x'\]"),
        (("iir_filter", "x"), "cutoff"),
    ],
)
def test_failing_step_is_explained(frame, step, message):
    with pytest.raises(PipelineError, match=message):
        Pipeline().add(*step).process(frame)


def test_detrend_failure_is_not_hidden(frame):
    with pytest.raises(PipelineError, match="detrend"):
        Pipeline().add("detrend", "x", type="quadratic").process(frame)


def test_mistakes_are_explained(tmp_path):
    with pytest.raises(PipelineError, match="did you mean 'iir_filter'"):
        Pipeline().add("iir_filtr", "x")
    with pytest.raises(PipelineError, match="read"):
        Pipeline().run()
    with pytest.raises(FileNotFoundError, match="No data files"):
        Pipeline().read(tmp_path / "*.csv")


@pytest.mark.parametrize(
    "text,message", [
        ("", "must be a mapping"),
        ("instructions: []", "list of 'instructions'"),
        ("instructions: [{columns: [x]}]", "Missing 'operation'"),
        ("instructions: [{operation: iir_filter, cutoff: 5}]", "Unknown key 'cutoff' in instruction 1"),
        ("instructions: [{operation: fft, type: export}]", "Wrong type"),
        ("instructions: [{operation: fft}]\ndata: {}", "Missing 'files'"),
        ("a: [", "not valid YAML"),
    ],
)
def test_invalid_yaml(tmp_path, text, message):
    path = tmp_path / "p.yaml"
    path.write_text(text)
    with pytest.raises(PipelineError, match=message):
        Pipeline.from_yaml(path)


def test_cli_runs_example(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["run", str(EXAMPLES / "pipeline.yaml"), "-o", "out"]) == 0
    spectrum = pl.read_csv("out/motor_frequency.csv").sort("vibration_magnitude")[-1]
    assert spectrum["frequency"][0] == pytest.approx(25)
    assert main(["operations"]) == 0
    assert "iir_filter" in capsys.readouterr().out
    assert main(["run", "missing.yaml"]) == 1
    assert "missing.yaml" in capsys.readouterr().err


def test_describe_operation_lists_parameters():
    assert "cutoff" in describe_operation("iir_filter")


def test_import_has_no_side_effects(tmp_path):
    out = subprocess.run(
        [sys.executable, "-c", "import dsp_pipeline"],
        capture_output=True, text=True, check=True, cwd=tmp_path,
        env={"PYTHONPATH": ":".join(p for p in sys.path if p), "HOME": str(tmp_path)},
    )
    assert out.stdout == ""
    assert not (tmp_path / "logs").exists()
