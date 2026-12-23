"""Tests of plots, and of streaming and parallel processing."""

import inspect

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest

from dsp_pipeline import Pipeline, PipelineError, algorithm, plots
from dsp_pipeline.data import DataInterface
from dsp_pipeline.instructions import frequency_analysis, time_frequency_analysis, visualize
from dsp_pipeline.instructions._columnwise import merge_results
from dsp_pipeline.instructions.export import BasicExporter
from dsp_pipeline.instructions.instruction import INSTRUCTION_REGISTER
from dsp_pipeline.instructions.visualize import drawing
from dsp_pipeline.instructions.visualize.drawing import reduce_points

T = np.arange(2000) / 1000
X = np.sin(2 * np.pi * 50 * T)


@pytest.fixture(autouse=True)
def setup():
    """Provide the operations even if other tests cleared the register, and close figures."""
    saved = dict(INSTRUCTION_REGISTER)
    modules = (frequency_analysis, time_frequency_analysis, visualize)
    classes = [getattr(m, n) for m in modules for n in m.__all__]
    for cls in [*classes, BasicExporter]:
        if hasattr(cls, "instruction_name"):
            INSTRUCTION_REGISTER[cls.instruction_name] = cls()
    yield
    INSTRUCTION_REGISTER.clear()
    INSTRUCTION_REGISTER.update(saved)
    plt.close("all")


@pytest.fixture
def result():
    noise = np.random.default_rng(0).normal(size=T.size)
    pipeline = Pipeline().add("bode", "u", "x")
    for name in ("fft", "welch", "stft", "cwt"):
        pipeline.add(name, "x", "u")
    return pipeline.process({"time": T, "x": X, "u": noise})


@pytest.mark.parametrize("name", plots.__all__)
def test_every_plot_works_as_function_and_as_step(name, result, tmp_path):
    columns = ["x"] if name == "bode" else ["x", "u"]
    figure = getattr(plots, name)(result, *columns, path=tmp_path / "new" / "a.svg")
    assert figure.axes and (tmp_path / "new" / "a.svg").stat().st_size > 1000
    opened = len(plt.get_fignums())
    Pipeline().add(f"plot_{name}", *columns, path=str(tmp_path / "{id}.png")).process(result)
    assert (tmp_path / "data.png").stat().st_size > 1000
    assert len(plt.get_fignums()) == opened


def test_missing_results_are_explained(result):
    data = Pipeline().process({"x": X})
    with pytest.raises(ValueError, match="run 'fft' on them first"):
        plots.spectrum(data, "x")
    with pytest.raises(ValueError, match="no data with frequency"):
        plots.spectrum(result, "x", min_frequency=9999)
    with pytest.raises(PipelineError, match="'path' to save"):
        Pipeline().add("plot_signal", "x").process(data)
    assert not plt.get_fignums()


def test_spectrum_labels_strongest_frequency_not_offset():
    data = Pipeline().add("fft", "x").process({"time": T, "x": 100 + X})
    texts = [text.get_text() for text in plots.spectrum(data, "x").axes[0].texts]
    assert texts == ["50 Hz"]


def test_signal_accepts_arrays_and_marks_peaks():
    assert plots.signal(X, "x").axes[0].get_xlabel() == "Sample"
    assert plots.signal(X, "x", sample_rate=1000).axes[0].get_xlabel() == "Time (s)"
    axes = plots.signal({"x": [0.0, 1, 0], "x_peak": [False, True, False]}, "x").axes[0]
    np.testing.assert_array_equal(axes.collections[0].get_offsets(), [[1, 1]])


def test_unusual_signals_can_be_plotted():
    data = {"flat": np.zeros(2000), "gap": np.where(T < 1, np.nan, X), "a$b$": X}
    plots.signal(data, *data).canvas.draw()
    plots.histogram(data, *data).canvas.draw()
    flat = Pipeline().process({"x": np.zeros(2000)})
    for name in ("fft", "welch", "stft", "cwt"):
        flat = Pipeline().add(name, "x", sample_rate=1000).process(flat)
    for name in ("spectrum", "psd", "spectrogram", "scalogram"):
        getattr(plots, name)(flat, "x").canvas.draw()


def test_reduced_line_keeps_extremes():
    y = np.random.default_rng(0).normal(size=1_000_003)
    y[123_456], y[777_777] = 50, -50
    index, values = reduce_points(np.arange(y.size), y)
    assert values.size < 6500
    assert values.max() == 50 and values.min() == -50
    assert index[0] == 0 and index[-1] == y.size - 1
    np.testing.assert_array_equal(y[index], values)


def test_merging_on_equal_and_different_grids_agrees():
    keys = pl.DataFrame({"frequency": [1.0, 2.0]})
    old = keys.with_columns(a=pl.Series([1, 2]))
    same = merge_results(old, keys.with_columns(b=pl.Series([3, 4])), ["frequency"])
    assert same.to_dict(as_series=False) == {"frequency": [1, 2], "a": [1, 2], "b": [3, 4]}
    other = pl.DataFrame({"frequency": [2.0, 3.0], "b": [3, 4]})
    assert merge_results(old, other, ["frequency"]).rows() == [(1, 1, None), (2, 2, 3), (3, None, 4)]


def items(count, loaded=None):
    for number in range(count):
        if loaded is not None:
            loaded.append(number)
        frame = pl.DataFrame({"x": X * number})
        yield DataInterface(id=f"d{number}", metadata={"sample_rate": 1000}, data=frame)


def test_workers_give_the_same_results_in_order(tmp_path):
    pipeline = Pipeline().add("fft", "x").add("plot_spectrum", "x", path=f"{tmp_path}/{{id}}.png")
    runs = []
    for workers in (1, 3):
        pipeline.data_generator = items(5)
        runs.append(pipeline.run(workers))
    assert [r.id for r in runs[1]] == [f"d{n}" for n in range(5)]
    for one, many in zip(*runs, strict=True):
        assert one.frequency_data.equals(many.frequency_data)
    assert len(list(tmp_path.glob("*.png"))) == 5


@pytest.mark.parametrize("workers", [1, 3])
def test_stream_does_not_load_everything(workers):
    pipeline, loaded = Pipeline(), []
    pipeline.data_generator = items(20, loaded)
    next(pipeline.stream(workers))
    assert len(loaded) <= 2 * workers


@pytest.mark.parametrize("workers", [1, 3])
def test_failure_in_a_worker_is_reported(workers):
    @algorithm("statistic")
    def fails_on_third(x):
        if x.max() > 1.5:
            raise ValueError("too big")
        return 0

    pipeline = Pipeline().add("fails_on_third", "x")
    pipeline.data_generator = items(5)
    with pytest.raises(PipelineError, match="'d2': too big"):
        pipeline.run(workers)
    with pytest.raises(PipelineError, match="At least one worker"):
        pipeline.run(0)


def test_files_are_not_overwritten(tmp_path):
    pipeline = Pipeline().add("basic_export", "x", path=f"{tmp_path}/same.csv")
    pipeline.data_generator = items(2)
    with pytest.raises(PipelineError, match="add '{id}'"):
        pipeline.run()
    pipeline = Pipeline().add("basic_export", "x", path=f"{tmp_path}/{{id}}.csv")
    pipeline.data_generator = items(2)
    pipeline.run()
    assert (tmp_path / "d0.csv").exists() and (tmp_path / "d1.csv").exists()


@pytest.mark.parametrize("name", plots.__all__)
def test_functions_have_the_options_of_the_pipeline_steps(name):
    def options(function):
        parameters = inspect.signature(function).parameters.values()
        return {p.name: p.default for p in parameters if p.kind is p.KEYWORD_ONLY}

    own = options(getattr(plots, name))
    for extra in ("title", "path", "sample_rate"):
        own.pop(extra, None)
    assert own == options(getattr(drawing, f"draw_{name}"))
