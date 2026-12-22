"""Tests of processing in worker processes."""

import subprocess
import sys

import numpy as np
import pytest

from dsp_pipeline import Pipeline, PipelineError, algorithm
from dsp_pipeline.instructions.frequency_analysis import FFT, Welch
from dsp_pipeline.instructions.instruction import INSTRUCTION_REGISTER

SIGNALS = [np.random.default_rng(n).normal(size=1000) for n in range(5)]


@algorithm("statistic")
def slow_maximum(x):
    """Pure Python, defined in an importable module."""
    if len(x) == 3:
        raise ValueError("too short")
    return max(x.tolist())


MINE = INSTRUCTION_REGISTER["slow_maximum"]


@pytest.fixture(autouse=True)
def register():
    """Provide the operations even if other tests cleared the register."""
    saved = dict(INSTRUCTION_REGISTER)
    INSTRUCTION_REGISTER.update({"fft": FFT(), "welch": Welch(), "slow_maximum": MINE})
    yield
    INSTRUCTION_REGISTER.clear()
    INSTRUCTION_REGISTER.update(saved)


def test_processes_give_the_same_results():
    pipeline = Pipeline().add("welch", "x").add("slow_maximum", "x")
    one = pipeline.process_many(SIGNALS, sample_rate=1000)
    many = pipeline.process_many(SIGNALS, sample_rate=1000, workers=2, processes=True)
    assert [r.id for r in many] == [f"data_{n}" for n in range(1, 6)]
    for a, b in zip(one, many, strict=True):
        assert a.frequency_data.equals(b.frequency_data)
        assert a.statistics_data.equals(b.statistics_data)
        assert b.metadata == {"sample_rate": 1000}


def test_failures_in_processes_are_reported():
    pipeline = Pipeline().add("slow_maximum", "x")
    with pytest.raises(PipelineError, match="slow_maximum.*'data_2': too short"):
        pipeline.process_many([[1.0], [1.0] * 3], workers=2, processes=True)

    @algorithm("statistic")
    def local(x):
        return 0

    with pytest.raises(PipelineError, match="'local' is not available.*top level"):
        Pipeline().add("local", "x").process_many(SIGNALS, workers=2, processes=True)


def test_yaml_algorithms_and_files_with_processes(tmp_path):
    (tmp_path / "mine.py").write_text(
        "from dsp_pipeline import algorithm\n"
        "@algorithm('statistic')\ndef from_file(x):\n    return x.sum()\n",
    )
    for name in "ab":
        (tmp_path / f"{name}.csv").write_text("x\n1\n2\n")
    config = tmp_path / "p.yaml"
    config.write_text(
        "algorithms: mine.py\ndata: {files: '*.csv'}\n"
        "instructions: [{operation: from_file, columns: x}]",
    )
    results = Pipeline.from_yaml(config).run(workers=2, processes=True)
    assert [(r.id, r.statistics_data["from_file"][0]) for r in results] == [("a", 3), ("b", 3)]


SCRIPT = """
from dsp_pipeline import Pipeline, algorithm

@algorithm("statistic")
def mine(x):
    return x.sum()

{guard}
    results = Pipeline().add("mine", "x").process_many([[1.0, 2.0]] * 3, workers=2, processes=True)
    print([r.statistics_data["mine"][0] for r in results])
"""


def test_scripts_with_and_without_main_guard(tmp_path):
    outputs = []
    for guard in ('if __name__ == "__main__":', "if True:"):
        (tmp_path / "script.py").write_text(SCRIPT.format(guard=guard))
        command = [sys.executable, str(tmp_path / "script.py")]
        outputs.append(subprocess.run(command, capture_output=True, text=True, timeout=60))
    assert outputs[0].stdout.strip() == "[3.0, 3.0, 3.0]"
    assert outputs[1].returncode != 0 and "put the code that runs" in outputs[1].stderr
