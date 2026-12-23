import numpy as np
import polars as pl
import pytest

from dsp_pipeline import Pipeline, PipelineError, dsp

N = np.nan


@pytest.mark.parametrize(
    "method,expected", [
        ("linear", [1, 2, 3, 4, 10, 10]),
        ("zero", [1, 0, 0, 4, 10, 0]),
        ("previous", [1, 1, 1, 4, 10, 10]),
        ("median", [1, 4, 4, 4, 10, 4]),
    ],
)
@pytest.mark.parametrize("empty", [None, N, np.inf, -np.inf])
def test_methods(method, expected, empty):
    x = [1, empty, empty, 4, 10, empty]
    np.testing.assert_allclose(dsp.fill_gaps(x, method=method), expected)


def brute_force(x, count):
    known = [i for i, v in enumerate(x) if np.isfinite(v)]
    result = list(x)
    for i, value in enumerate(x):
        if not np.isfinite(value):
            # Of two samples at the same distance, the earlier one is taken.
            nearest = sorted(known, key=lambda k: (abs(k - i), k))[:count]
            weights = [1 / abs(k - i) for k in nearest]
            result[i] = sum(w * x[k] for w, k in zip(weights, nearest, strict=True)) / sum(weights)
    return result


@pytest.mark.parametrize("count", [1, 2, 3, 4, 7, 500])
def test_neighbors_match_the_definition(count):
    rng = np.random.default_rng(count)
    for share in (0.05, 0.5, 0.9):
        x = rng.normal(size=100)
        x[rng.random(100) < share] = N
        filled = dsp.fill_gaps(x, method="neighbors", neighbors=count, max_gap=None)
        np.testing.assert_allclose(filled, brute_force(x, count))


def test_neighbors_in_blocks(monkeypatch):
    x = np.random.default_rng(0).normal(size=3000)
    x[::2] = N
    count = 1500
    filled = dsp.fill_gaps(x, method="neighbors", neighbors=count)  # more rows than one block
    np.testing.assert_allclose(filled, brute_force(x, count))


def test_two_neighbors_equal_a_line_for_single_samples():
    x = np.random.default_rng(0).normal(size=99)
    x[1::4] = N
    np.testing.assert_allclose(
        dsp.fill_gaps(x, method="neighbors", neighbors=2), dsp.fill_gaps(x, method="linear"),
    )


@pytest.mark.parametrize("method", ["linear", "zero", "median", "neighbors"])
def test_gap_at_the_start(method):
    filled = dsp.fill_gaps([N, N, 3, 3], method=method)
    np.testing.assert_allclose(filled, [0, 0, 3, 3] if method == "zero" else [3, 3, 3, 3])


def test_what_cannot_be_filled():
    with pytest.raises(ValueError, match="no previous sample"):
        dsp.fill_gaps([N, 1], method="previous")
    with pytest.raises(ValueError, match="only missing values"):
        dsp.fill_gaps([N, N], method="zero")
    with pytest.raises(ValueError, match="'method' should be"):
        dsp.fill_gaps([1, N], method="mean")
    with pytest.raises(ValueError, match="'neighbors' should be"):
        dsp.fill_gaps([1, N], method="neighbors", neighbors=0)


def test_long_gaps_are_refused():
    x = np.ones(50)
    x[3:5] = N
    x[20:31] = N
    with pytest.raises(ValueError, match="gap of 11 samples at row 20 is longer than max_gap=10"):
        dsp.fill_gaps(x)
    np.testing.assert_array_equal(dsp.fill_gaps(x, max_gap=11), np.ones(50))
    np.testing.assert_array_equal(dsp.fill_gaps(x, max_gap=None), np.ones(50))


def test_input_is_unchanged_and_known_samples_are_kept():
    x = np.array([1, N, 3])
    dsp.fill_gaps(x)
    assert np.isnan(x[1])
    np.testing.assert_array_equal(dsp.fill_gaps([1.5, 2.5]), [1.5, 2.5])


def test_pipeline_continues_after_filling():
    time = np.arange(1000) / 1000
    clean = np.sin(2 * np.pi * 20 * time)
    x = clean.copy()
    x[[100, 101, 500]] = N
    frame = pl.DataFrame({"time": time, "x": x, "count": [None, *range(999)]})
    with pytest.raises(PipelineError, match="'fill_gaps' can replace them"):
        Pipeline().add("fft", "x").process(frame)
    result = Pipeline().add("fill_gaps", "x", "count").add("fft", "x").process(frame)
    np.testing.assert_allclose(result.time_data["x"], clean, atol=0.01)
    assert result.metadata["filled_samples"] == {"x": 3, "count": 1}
    assert result.frequency_data["x_magnitude"][20] == pytest.approx(1, abs=1e-3)


def test_suffix_keeps_the_original_and_counts_add_up():
    pipeline = Pipeline().add("fill_gaps", "x", suffix="_f").add("fill_gaps", "x").add(
        "fill_gaps", "x",
    )
    result = pipeline.process({"x": [1, None, 3]})
    assert result.time_data["x_f"].to_list() == [1, 2, 3]
    assert result.metadata["filled_samples"] == {"x": 2}
