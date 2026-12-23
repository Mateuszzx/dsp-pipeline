import re

import numpy as np
import pytest

from dsp_pipeline import Pipeline, PipelineError, algorithm, dsp
from dsp_pipeline.instructions import frequency_analysis, statistic_analysis
from dsp_pipeline.instructions import time_frequency_analysis, time_operations
from dsp_pipeline.instructions.instruction import INSTRUCTION_REGISTER, InstructionType
from dsp_pipeline.instructions.instruction import Operation, register_instruction

MODULES = (frequency_analysis, statistic_analysis, time_frequency_analysis, time_operations)
X = np.random.default_rng(0).normal(size=200)


@pytest.fixture(autouse=True)
def restore_register():
    saved = dict(INSTRUCTION_REGISTER)
    for cls in [value for module in MODULES for value in vars(module).values()]:
        if isinstance(cls, type) and hasattr(cls, "instruction_name"):
            INSTRUCTION_REGISTER[cls.instruction_name] = cls()
    yield
    INSTRUCTION_REGISTER.clear()
    INSTRUCTION_REGISTER.update(saved)


@pytest.fixture
def calls():
    """Add an operation that records when it runs."""
    seen = []

    @algorithm()
    def spy(x):
        seen.append(x.size)
        return x

    return seen


@pytest.mark.parametrize(
    "steps,message", [
        ([("iir_filter", {"cutoff": 50})], "Step 2 (iir_filter) cannot work for 'data': 'cutoff'"),
        (
            [("decimate", {"factor": 2}), ("fir_filter", {"cutoff": 30, "numtaps": 5})],
            "Step 3 (fir_filter) cannot work for 'data': 'cutoff' should be below half the sample "
            "rate (25 Hz), got 30 Hz",
        ),
        ([("resample", {"target_rate": 20}), ("cwt", {"max_frequency": 15})], "at 20 Hz"),
        ([("decimate", {"factor": 10}), ("decimate", {"factor": 2})], "at least 28 samples"),
        ([("decimate", {"factor": 2}), ("fft", {"sample_rate": 100})], "the data has 50 Hz"),
        ([("savgol_filter", {"window_length": 201})], "window_length=201 needs at least 201"),
        ([("welch", {"nperseg": 256, "noverlap": 200})], "at least 201 samples"),
    ],
)
def test_nothing_runs_if_a_later_step_cannot(calls, steps, message):
    pipeline = Pipeline().add("spy", "x")
    for operation, params in steps:
        pipeline.add(operation, "x", **params)
    with pytest.raises(PipelineError, match=re.escape(message)):
        pipeline.process(X, sample_rate=100)
    assert calls == []


def test_columns_are_followed_through_the_steps(calls):
    data = {"x": X, "y": X}
    good = Pipeline().add("spy", "x", suffix="_s").add("decimate", "x_s", factor=2)
    assert good.add("mean", "x_s").process(data, sample_rate=100).time_data.columns == ["x_s"]
    calls.clear()
    with pytest.raises(PipelineError, match=r"Step 3 \(mean\).*\['y'\] not found.*\['x_s'\]"):
        Pipeline().add("spy", "x", suffix="_s").add("decimate", "x_s", factor=2).add(
            "mean", "y",
        ).process(data, sample_rate=100)
    assert calls == []


def test_missing_sample_rate_is_found_first(calls):
    with pytest.raises(PipelineError, match=r"Step 2 \(fft\) cannot work"):
        Pipeline().add("spy", "x").add("fft", "x").process(X)
    assert calls == []


@pytest.mark.parametrize("on_error", ["stop", "skip"])
def test_known_rate_is_checked_before_reading(tmp_path, on_error):
    (tmp_path / "a.csv").write_text("not,readable\n1")
    pipeline = Pipeline().add("iir_filter", "x", cutoff=60)
    with pytest.raises(PipelineError, match=r"Step 1 \(iir_filter\) cannot work: 'cutoff'"):
        pipeline.read(tmp_path / "*.csv", sample_rate=100).run(on_error=on_error)
    with pytest.raises(PipelineError, match="cannot work: 'cutoff'"):
        pipeline.process_many([X], sample_rate=100, on_error=on_error)
    config = tmp_path / "p.yaml"
    config.write_text(
        "instructions: [{operation: iir_filter, columns: x, kwargs: {cutoff: 60}}]\n"
        "data: {files: a.csv, sample_rate: 100}",
    )
    with pytest.raises(PipelineError, match="cannot work: 'cutoff'"):
        Pipeline.from_yaml(config)


def test_unknown_operation_may_change_the_data():
    @register_instruction
    class Faster(Operation):
        instruction_name = "faster"
        instruction_type = InstructionType.TIMESERIES_OPERATION

        def __init__(self):
            pass

        def execute(self, data, cols=None, params=None):
            data.metadata = {"sample_rate": 1000}
            data.time_data = data.time_data.rename({"x": "z"})
            return data

    pipeline = Pipeline().add("faster", "x").add("iir_filter", "z", cutoff=200)
    assert pipeline.process(X, sample_rate=100).time_data.columns == ["z"]


@pytest.mark.parametrize(
    "call,message", [
        (lambda: dsp.iir_filter(X, sample_rate=100, cutoff=50), "iir_filter: 'cutoff' should be"),
        (lambda: dsp.iir_filter(X, sample_rate=100, cutoff=5, btype="low-pass"), "'btype'"),
        (lambda: dsp.iir_filter(X[:9], sample_rate=100, cutoff=5), "this filter needs at least"),
        (lambda: dsp.medfilt(X, kernel_size=4), "'kernel_size' should be odd"),
        (lambda: dsp.fft(X, 100, window="hamm1ng"), "'window' is not valid"),
        (lambda: dsp.bode(X, X, 100, nperseg=200), "at least 201 samples"),
        (lambda: dsp.detrend(X, type="quadratic"), "detrend: 'type'"),
    ],
)
def test_functions_make_the_same_checks(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_early_checks_agree_with_the_calculation():
    """A signal passes the check exactly if SciPy accepts it."""
    cases = [
        ("iir_filter", {"cutoff": 10, "order": order, "btype": btype})
        for order in (1, 2, 3) for btype in ("lowpass", "highpass")
    ]
    cases += [
        ("fir_filter", {"cutoff": 10, "numtaps": 5}),
        ("decimate", {"factor": 2}),
        ("savgol_filter", {}),
        ("welch", {"nperseg": 16, "noverlap": 8}),
        ("std", {}),
    ]
    for name, params in cases:
        operation = INSTRUCTION_REGISTER[name]
        for size in range(1, 34):
            data = Pipeline().process(X[:size], sample_rate=100)
            try:
                operation.execute(data, ["x"], params)
                works = True
            except ValueError:
                works = False
            try:
                Pipeline().add(name, "x", **params).process(X[:size], sample_rate=100)
                passed = True
            except PipelineError as error:
                assert "cannot work" in str(error)
                passed = False
            assert passed == works, (name, params, size)
