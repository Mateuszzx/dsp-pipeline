"""Tests of the function interface and of in-memory data in Pipeline."""

import inspect

import numpy as np
import polars as pl
import pytest

from dsp_pipeline import Pipeline, dsp
from dsp_pipeline.files import to_data

RATE = 1000
T = np.arange(1000) / RATE
X = np.sin(2 * np.pi * 20 * T) + np.sin(2 * np.pi * 300 * T)

PARAMS = {
    "convolve": {"kernel": [1, 1]}, "decimate": {"factor": 2}, "resample": {"target_rate": 500},
    "fir_filter": {"cutoff": 50}, "iir_filter": {"cutoff": 50},
}


@pytest.mark.parametrize("name", [n for n in dsp.__all__ if n != "bode"])
def test_every_function_works_and_is_documented(name):
    function = getattr(dsp, name)
    params = dict(PARAMS.get(name, {}))
    if "sample_rate" in inspect.signature(function).parameters:
        params["sample_rate"] = RATE
        with pytest.raises(ValueError, match="positive"):
            function(X, **{**params, "sample_rate": 0})
    before = X.copy()
    from_array = function(X, **params)
    from_list = function(X.tolist(), **params)
    np.testing.assert_array_equal(X, before)
    if isinstance(from_array, pl.DataFrame):
        assert from_array.equals(from_list)
    elif isinstance(from_array, tuple):
        assert from_array[1] == 500 and len(from_array[0]) == 500
    else:
        assert from_array.shape == X.shape
        np.testing.assert_array_equal(from_array, from_list)
    assert function.__name__ == name and function.__doc__
    with pytest.raises(TypeError):
        function(X, **params, misspelled=1)


def test_function_matches_pipeline():
    clean = dsp.iir_filter(X, sample_rate=RATE, cutoff=50)
    result = Pipeline().add("iir_filter", "x", cutoff=50).process(X, sample_rate=RATE)
    np.testing.assert_array_equal(result.time_data["x"].to_numpy(), clean)


def test_bode():
    noise = np.random.default_rng(0).normal(size=5000)
    frame = dsp.bode(noise, 10 * noise, RATE)
    np.testing.assert_allclose(frame["gain_db"], 20)
    with pytest.raises(ValueError, match="differ in length"):
        dsp.bode(noise, noise[:-1], RATE)


@pytest.mark.parametrize(
    "bad,message", [
        ([], "empty"), ([1, np.nan], "NaN"), ([[1, 2], [3, 4]], "one-dimensional"), ([1j, 2], "complex"),
    ],
)
def test_invalid_signals(bad, message):
    with pytest.raises(ValueError, match=message):
        dsp.medfilt(bad)


class FakePandas:
    """Has the parts of a Pandas DataFrame that are used."""

    columns = ["time", "x"]

    def __getitem__(self, name):
        return pl.Series({"time": T, "x": X}[name])

    def to_numpy(self):
        raise AssertionError("columns should be converted one by one")


@pytest.mark.parametrize(
    "data", [
        {"time": T, "x": X}, pl.DataFrame({"time": T, "x": X}), FakePandas(),
    ],
)
def test_pipeline_accepts_tables(data):
    result = Pipeline().add("fft", "x").process(data)
    assert result.frequency_data.height == 501


def test_unsupported_data():
    for data in (5, np.ones((2, 2))):
        with pytest.raises(TypeError, match="Cannot use"):
            to_data(data)
