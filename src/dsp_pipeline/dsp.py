"""
The operations as plain functions, for use in other projects.

Every function takes a one-dimensional array, list or Series and returns new data; the input is
never modified. Pass ``sample_rate`` in Hz where a function needs it.

Examples
--------
>>> from dsp_pipeline import dsp
>>> clean = dsp.iir_filter(samples, sample_rate=1000, cutoff=50)
>>> spectrum = dsp.fft(clean, sample_rate=1000)
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import Any, Concatenate, Literal

import numpy as np
import polars as pl
from numpy.typing import ArrayLike
from scipy.signal import detrend as scipy_detrend

from dsp_pipeline.instructions import Operation
from dsp_pipeline.instructions._columnwise import as_signal, check_rate
from dsp_pipeline.instructions.frequency_analysis import FFT, Bode, Welch
from dsp_pipeline.instructions.parameters import Window, check_parameters, with_defaults
from dsp_pipeline.instructions.planning import SignalInfo
from dsp_pipeline.instructions.time_frequency_analysis import CWT, DWT, STFT
from dsp_pipeline.instructions.time_operations import (
    Convolve,
    Decimate,
    Derivative,
    Detrend,
    FillGaps,
    FirFilter,
    Hilbert,
    IirFilter,
    Integral,
    MedianFilter,
    PeakFinding,
    Resample,
    SavgolFilter,
)

__all__ = [
    "bode",
    "convolve",
    "cwt",
    "decimate",
    "derivative",
    "detrend",
    "dwt",
    "fft",
    "fill_gaps",
    "fir_filter",
    "hilbert",
    "iir_filter",
    "integral",
    "medfilt",
    "peak_finding",
    "resample",
    "savgol_filter",
    "stft",
    "welch",
]


def _check(
    name: str,
    operation: Operation,
    params: dict[str, Any],
    sample_rate: float | None,
    size: int,
) -> dict[str, Any]:
    """
    Check parameters by themselves and against the signal, like a pipeline does.

    Parameters
    ----------
    name : str
    operation : Operation
    params : dict[str, Any]
    sample_rate : float | None
        In Hz. None if the function does not use it.
    size : int
        Number of samples.

    Returns
    -------
    dict[str, Any]
        The parameters, converted to the declared types.

    Raises
    ------
    ValueError
        If the operation cannot work.
    """
    own = {key: value for key, value in params.items() if key not in ("sample_rate", "start")}
    checked = check_parameters(name, operation, own)
    complete = with_defaults(operation, checked) or checked
    try:
        operation.check_signal(["x", "y"], complete, SignalInfo(None, sample_rate, size))
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from error
    return checked


def _function[**P, R](
    method: Callable[Concatenate[np.ndarray, P], R],
    name: str,
    doc: str,
) -> Callable[Concatenate[ArrayLike, P], R]:
    """
    Turn the calculation of an operation into a function that checks its input.

    Parameters
    ----------
    method : Callable
    name : str
    doc : str

    Returns
    -------
    Callable
        Function with the same parameters as the method.
    """
    signature = inspect.signature(method)
    operation: Operation = getattr(method, "__self__")  # noqa: B009

    @functools.wraps(method)
    def function(x: ArrayLike, *args: P.args, **kwargs: P.kwargs) -> R:
        """Check the input and run the calculation."""
        given: dict[str, Any] = signature.bind(x, *args, **kwargs).arguments
        values = as_signal(x, gaps=getattr(operation, "accepts_gaps", False))
        rate = given.get("sample_rate")
        if rate is not None:
            check_rate(rate)
        checked = _check(name, operation, kwargs, rate, values.size)
        kwargs.update(checked)
        return method(values, *args, **kwargs)

    function.__name__ = function.__qualname__ = name
    function.__module__ = __name__
    function.__doc__ = inspect.cleandoc(doc)
    return function


def detrend(x: ArrayLike, *, type: Literal["linear", "constant"] = "linear") -> np.ndarray:
    """
    Remove a trend from a signal.

    Parameters
    ----------
    x : ArrayLike
    type : Literal["linear", "constant"]
        "linear" or "constant". Default is "linear".

    Returns
    -------
    np.ndarray
    """
    check_parameters("detrend", Detrend(), {"type": type})
    return scipy_detrend(as_signal(x), type=type)


def bode(
    x: ArrayLike,
    y: ArrayLike,
    sample_rate: float,
    *,
    window: Window = "hann",
    nperseg: int = 256,
    noverlap: int | None = None,
) -> pl.DataFrame:
    """
    Estimate the frequency response of a system from its measured input and output.

    Parameters
    ----------
    x : ArrayLike
        Input of the system.
    y : ArrayLike
        Output of the system, with the same length.
    sample_rate : float
        Sample rate in Hz.
    window : str
        Window applied to each segment.
    nperseg : int
        Segment length in samples, less than the signal length.
    noverlap : int | None
        Overlap in samples. Default is half a segment.

    Returns
    -------
    pl.DataFrame
        Columns ``frequency``, ``gain_db``, ``phase_deg`` and ``coherence``.

    Raises
    ------
    ValueError
        If the signals have different lengths or are too short.
    """
    source, output = as_signal(x), as_signal(y)
    if source.size != output.size:
        raise ValueError(f"Input and output differ in length: {source.size} and {output.size}.")
    rate = check_rate(sample_rate)
    params = {"window": window, "nperseg": nperseg, "noverlap": noverlap}
    checked = _check("bode", Bode(), params, rate, source.size)
    return Bode()._response(source, output, rate, **checked)


# Return an array of the same length. peak_finding returns a boolean mask.
convolve = _function(Convolve()._transform, "convolve", Convolve.__doc__ or "")
derivative = _function(Derivative()._transform, "derivative", Derivative.__doc__ or "")
fill_gaps = _function(FillGaps()._transform, "fill_gaps", FillGaps.__doc__ or "")
fir_filter = _function(FirFilter()._transform, "fir_filter", FirFilter.__doc__ or "")
hilbert = _function(Hilbert()._transform, "hilbert", Hilbert.__doc__ or "")
iir_filter = _function(IirFilter()._transform, "iir_filter", IirFilter.__doc__ or "")
integral = _function(Integral()._transform, "integral", Integral.__doc__ or "")
medfilt = _function(MedianFilter()._transform, "medfilt", MedianFilter.__doc__ or "")
savgol_filter = _function(SavgolFilter()._transform, "savgol_filter", SavgolFilter.__doc__ or "")
peak_finding = _function(PeakFinding()._transform, "peak_finding", PeakFinding.__doc__ or "")

# Return the new values and the new sample rate.
decimate = _function(Decimate()._change_rate, "decimate", Decimate.__doc__ or "")
resample = _function(Resample()._change_rate, "resample", Resample.__doc__ or "")

# Return a DataFrame; "start" is the time of the first sample in seconds.
fft = _function(FFT()._analyze, "fft", FFT.__doc__ or "")
welch = _function(Welch()._analyze, "welch", Welch.__doc__ or "")
stft = _function(STFT()._analyze, "stft", STFT.__doc__ or "")
cwt = _function(CWT()._analyze, "cwt", CWT.__doc__ or "")
dwt = _function(DWT()._analyze, "dwt", DWT.__doc__ or "")
