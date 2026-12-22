"""Tests of user-defined algorithms."""

import numpy as np
import pytest

from dsp_pipeline import Pipeline, PipelineError, algorithm, describe_operation
from dsp_pipeline.instructions.instruction import INSTRUCTION_REGISTER

X = np.sin(np.arange(100.0))


@pytest.fixture(autouse=True)
def restore_register():
    saved = dict(INSTRUCTION_REGISTER)
    yield
    INSTRUCTION_REGISTER.clear()
    INSTRUCTION_REGISTER.update(saved)


def test_signal_algorithm():
    @algorithm()
    def scale(x, *, factor):
        """Scale it."""
        x *= factor  # modifying the argument in place is allowed
        return x

    result = Pipeline().add("scale", "x", factor=2, suffix="_new").process(X)
    np.testing.assert_array_equal(result.time_data["x_new"], 2 * X)
    np.testing.assert_array_equal(result.time_data["x"], X)
    np.testing.assert_array_equal(scale(X.copy(), factor=3), 3 * X)
    assert describe_operation("scale") == "scale(x, *, factor)\n\nScale it."
    with pytest.raises(PipelineError, match="wrong"):
        Pipeline().add("scale", "x", wrong=1).process(X)


@pytest.mark.parametrize("kind", ["signal", "statistic", "frequency", "time_frequency"])
def test_sample_rate_is_filled_in(kind):
    seen = []

    @algorithm(kind)
    def probe(x, *, sample_rate):
        seen.append(sample_rate)
        return {
            "signal": x, "statistic": 1, "frequency": {"frequency": [1], "v": [2]},
            "time_frequency": {"time": [0], "frequency": [1], "v": [2]},
        }[kind]

    Pipeline().add("probe", "x").process(X, sample_rate=250)
    Pipeline().add("probe", "x", sample_rate=50).process(X, sample_rate=250)
    assert seen == [250, 50]


def test_results_are_stored_with_builtin_layout():
    @algorithm("statistic")
    def peak(x):
        return x.max()

    @algorithm("time_frequency", name="spots")
    def anything(x):
        return {"time": [0, 1], "frequency": [5, 5], "power": [1.0, 2.0]}

    data = {"time": 10 + np.arange(100) / 10, "a": X, "b": 2 * X}
    result = Pipeline().add("peak", "a", "b").add("spots", "a").process(data)
    assert result.statistics_data.rows() == [("a", X.max()), ("b", 2 * X.max())]
    assert result.time_frequency_data.columns == ["time", "frequency", "a_power"]
    assert result.time_frequency_data["time"].to_list() == [10, 11]


@pytest.mark.parametrize(
    "kind,returned,message", [
        ("signal", 1.0, "must return shape"), ("signal", [1.0], "must return shape"),
        ("frequency", {"v": [1]}, "must return the columns"),
        ("frequency", {"frequency": [1]}, "at least one value"),
    ],
)
def test_wrong_return_value_is_explained(kind, returned, message):
    @algorithm(kind)
    def broken(x):
        return returned

    with pytest.raises(PipelineError, match=message):
        Pipeline().add("broken", "x").process(X, sample_rate=1)


def test_names():
    def define(value):
        @algorithm("statistic")
        def constant(x):
            return value

    define(1)
    define(2)  # the same function again, as in a notebook
    assert Pipeline().add("constant", "x").process(X).statistics_data["constant"][0] == 2
    with pytest.raises(ValueError, match="already registered"):
        algorithm(name="constant")(lambda x: x)


def test_misuse_is_explained():
    with pytest.raises(TypeError, match="parentheses"):
        @algorithm
        def f(x):
            return x
    with pytest.raises(ValueError, match="Unknown kind"):
        algorithm("spectrum")
    with pytest.raises(ValueError, match="reserved"):
        algorithm()(lambda x, suffix: x)


def test_yaml_loads_algorithm_file(tmp_path):
    (tmp_path / "mine.py").write_text(
        "from dsp_pipeline import algorithm\n"
        "@algorithm('statistic')\ndef answer(x):\n    return 42\n",
    )
    config = tmp_path / "p.yaml"
    config.write_text("algorithms: [mine.py]\ninstructions: [{operation: answer, columns: x}]")
    for _ in range(2):
        result = Pipeline.from_yaml(config).process(X)
        assert result.statistics_data["answer"][0] == 42
    (tmp_path / "mine.py").write_text("1 / 0")
    with pytest.raises(PipelineError, match="mine.py.*division"):
        Pipeline.from_yaml(config)
    (tmp_path / "mine.py").unlink()
    with pytest.raises(PipelineError, match="does not exist"):
        Pipeline.from_yaml(config)
