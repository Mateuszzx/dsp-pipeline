import re

import numpy as np
import pytest
from pydantic import PositiveFloat

from dsp_pipeline import Pipeline, PipelineError, algorithm
from dsp_pipeline.instructions import frequency_analysis, statistic_analysis
from dsp_pipeline.instructions import time_frequency_analysis, time_operations, visualize
from dsp_pipeline.instructions.export import BasicExporter
from dsp_pipeline.instructions.instruction import INSTRUCTION_REGISTER, Operation
from dsp_pipeline.instructions.parameters import check_parameters

MODULES = (
    frequency_analysis, statistic_analysis, time_frequency_analysis, time_operations, visualize,
)


@pytest.fixture(autouse=True)
def restore_register():
    saved = dict(INSTRUCTION_REGISTER)
    classes = [value for module in MODULES for value in vars(module).values()]
    for cls in [*classes, BasicExporter]:
        if isinstance(cls, type) and hasattr(cls, "instruction_name"):
            INSTRUCTION_REGISTER[cls.instruction_name] = cls()
    yield
    INSTRUCTION_REGISTER.clear()
    INSTRUCTION_REGISTER.update(saved)


def added(operation, **params):
    return Pipeline().add(operation, "x", **params).instruction_set[0].parameters


@pytest.mark.parametrize(
    "operation,params,message", [
        ("iir_filter", {"cutof": 5}, "iir_filter: unknown parameter 'cutof', did you mean"),
        ("iir_filter", {}, "missing parameter 'cutoff'"),
        ("iir_filter", {"cutoff": -5}, "'cutoff' should be greater than 0, got -5"),
        ("iir_filter", {"cutoff": "low"}, "'cutoff' should be a valid number"),
        ("iir_filter", {"cutoff": 5, "btype": "low-pass"}, "'lowpass', 'highpass'"),
        ("iir_filter", {"cutoff": 5, "btype": "bandpass"}, "two frequencies"),
        ("iir_filter", {"cutoff": [5, 9]}, "one frequency"),
        ("iir_filter", {"cutoff": [9, 5], "btype": "bandstop"}, "[low, high]"),
        ("iir_filter", {"cutoff": 5, "ftype": "ellip", "rp": 1}, "needs 'rs'"),
        ("fir_filter", {"cutoff": 5, "btype": "highpass", "numtaps": 10}, "odd"),
        ("savgol_filter", {"window_length": 3}, "'polyorder' should be less"),
        ("medfilt", {"kernel_size": 4}, "'kernel_size' should be odd, got 4"),
        ("convolve", {"kernel": []}, "at least 1 item"),
        ("resample", {"target_rate": float("nan")}, "finite"),
        ("fft", {"window": "hamm1ng"}, "'window' is not valid"),
        ("welch", {"noverlap": 256}, "'noverlap' (256) should be less"),
        ("bode", {"nperseg": 0}, "'nperseg' should be"),
        ("cwt", {"wavelet": "db4x"}, "wavelet name"),
        ("dwt", {"wavelet": "db4x"}, "wavelet name"),
        ("std", {"sample_rate": 0}, "'sample_rate' should be greater than 0"),
        ("mean", {"axis": 1}, "available: ['sample_rate']"),
        ("detrend", {"type": "quadratic"}, "'linear' or 'constant'"),
        ("plot_signal", {}, "'path' to save"),
        ("plot_histogram", {"path": "a.png", "bins": 0}, "'bins'"),
        ("basic_export", {}, "missing parameter 'path'"),
    ],
)
def test_mistakes_are_found_when_adding(operation, params, message):
    pipeline = Pipeline()
    with pytest.raises(PipelineError, match=re.escape(message)):
        pipeline.add(operation, "x", **params)
    assert pipeline.instruction_set == []


def test_all_problems_are_reported_at_once():
    with pytest.raises(PipelineError, match="'order'.*unknown parameter 'zzz'.*missing.*'cutoff'"):
        added("iir_filter", order=0, zzz=1)


def test_values_are_converted_and_defaults_left_out():
    assert added("iir_filter", cutoff="50") == {"cutoff": 50.0}
    params = added("iir_filter", cutoff=np.array([5, 9]), btype="bandpass", order=np.int64(2))
    assert params == {"cutoff": [5.0, 9.0], "btype": "bandpass", "order": 2}
    assert added("fft", window=["kaiser", 8]) == {"window": ("kaiser", 8)}
    assert added("peak_finding", height=[None, 2]) == {"height": (None, 2.0)}
    assert added("welch", noverlap=None, sample_rate=10) == {"noverlap": None, "sample_rate": 10}


def test_every_operation_declares_its_parameters():
    undeclared = [
        n for n, o in INSTRUCTION_REGISTER.items()
        if type(o).__module__.startswith("dsp_pipeline.") and not o.accepted_parameters()
    ]
    assert undeclared == []


def test_algorithm_type_hints_are_checked():
    @algorithm()
    def shift(x, *, by: PositiveFloat, offset: np.ndarray | None = None, extra=None):
        return x + by

    assert added("shift", by=2, extra={"any": "thing"}, suffix="_b")["by"] == 2
    for params, message in [
        ({"by": -1}, "greater than 0"),
        ({"by": 1, "offset": 3}, "instance of ndarray"),
        ({"bye": 1}, "did you mean 'by'"),
    ]:
        with pytest.raises(PipelineError, match=message):
            added("shift", **params)


def test_algorithms_that_cannot_be_checked_are_accepted():
    @algorithm()
    def loose(x, by: "Undefined" = 1, **options):  # noqa: F821
        return x

    params = {"by": object(), "anything": 1}
    assert added("loose", **params) == params


def test_operation_without_declaration_is_accepted():
    class Plain(Operation):
        def __init__(self):
            pass

        def execute(self, data, cols=None, params=None):
            return data

    assert check_parameters("plain", Plain(), {"a": 1}) == {"a": 1}


@pytest.mark.parametrize(
    "text,message", [
        (
            "instructions: [{operation: fft}, {operation: medfilt, kwargs: {kernel: 3}}]",
            "Instruction 2 .*did you mean 'kernel_size'",
        ),
        ("instructions: [{operation: fft, kwarg: {}}]", "'kwarg' in instruction 1, did you mean"),
        ("instructions: [fft]", "instruction 1 must be a mapping"),
        ("instructions: [{operation: fft, columns: [1]}]", "'columns.0' in instruction 1"),
        ("instructions: [{operation: fft, kwargs: 3}]", "'kwargs' in instruction 1"),
        ("instructions: [{operation: fft}]\ndata: {files: a.csv, time_unit: min}", "'time_unit'"),
        ("instructions: [{operation: fft}]\ndata: a.csv", "'data' must be a mapping"),
    ],
)
def test_yaml_mistakes_name_the_place(tmp_path, text, message):
    path = tmp_path / "p.yaml"
    path.write_text(text)
    with pytest.raises(PipelineError, match=message):
        Pipeline.from_yaml(path)
