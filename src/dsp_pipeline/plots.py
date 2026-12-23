"""
Plots of signals and analysis results, for scripts and notebooks.

These are plain functions around ``instructions.visualize``, which contains the drawing code and the
``plot_...`` steps for pipelines, like ``dsp`` is for the calculations.

Every function returns a Matplotlib figure. Pass ``path`` to save it, or call
``matplotlib.pyplot.show()`` to open it. The options of each plot are described in
``describe_operation("plot_signal")`` and so on.

Examples
--------
>>> from dsp_pipeline import Pipeline, plots
>>> result = Pipeline().add("fft", "x").process("data/motor.csv")
>>> plots.spectrum(result, "x", max_frequency=200, path="spectrum.png")
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from dsp_pipeline.data import DataInterface
from dsp_pipeline.files import to_data
from dsp_pipeline.instructions.visualize import drawing
from dsp_pipeline.instructions.visualize.plot_operations import finish

__all__ = ["bode", "histogram", "psd", "scalogram", "signal", "spectrogram", "spectrum"]


def _plot(
    draw: Callable[..., None],
    data: DataInterface,
    columns: tuple[str, ...],
    title: str | None,
    path: str | Path | None,
    options: dict[str, Any],
) -> Figure:
    """
    Draw a figure that Matplotlib can show.

    Parameters
    ----------
    draw : Callable
    data : DataInterface
    columns : tuple[str, ...]
    title : str | None
    path : str | Path | None
    options : dict[str, Any]

    Returns
    -------
    Figure
    """
    figure = plt.figure()
    try:
        draw(figure, data, list(columns), **options)
        finish(figure, title, path)
    except BaseException:
        plt.close(figure)
        raise
    return figure


def signal(
    data: Any,
    *columns: str,
    overlay: bool = False,
    start: float | None = None,
    end: float | None = None,
    sample_rate: float | None = None,
    title: str | None = None,
    path: str | Path | None = None,
) -> Figure:
    """
    Plot signals over time, with markers on the peaks if ``peak_finding`` was run.

    Parameters
    ----------
    data : Any
        Pipeline result, DataFrame, mapping, or a one-dimensional array, which is column ``x``.
    columns : str
        Columns to plot.
    overlay : bool, optional
        Draw all columns in one panel, to compare signals with the same unit. By default each
        column has its own panel.
    start : float | None, optional
        First time to show.
    end : float | None, optional
        Last time to show.
    sample_rate : float | None, optional
        Sample rate in Hz, for data without a time column.
    title : str | None, optional
    path : str | Path | None, optional
        Image file to write: png, svg or pdf.

    Returns
    -------
    Figure
    """
    options: dict[str, Any] = {"overlay": overlay, "start": start, "end": end}
    data = to_data(data, sample_rate)
    return _plot(drawing.draw_signal, data, columns, title, path, options)


def spectrum(
    data: DataInterface,
    *columns: str,
    overlay: bool = False,
    decibels: bool = False,
    min_frequency: float | None = None,
    max_frequency: float | None = None,
    title: str | None = None,
    path: str | Path | None = None,
) -> Figure:
    """
    Plot the amplitude spectrum computed by ``fft`` and label the strongest frequency.

    Parameters
    ----------
    data : DataInterface
        Pipeline result.
    columns : str
        Columns to plot.
    overlay : bool, optional
        Draw all columns in one panel. By default each column has its own panel.
    decibels : bool, optional
        Show 20 * log10(amplitude) instead of the amplitude. Default is False.
    min_frequency : float | None, optional
        Lowest frequency to show in Hz.
    max_frequency : float | None, optional
        Highest frequency to show in Hz.
    title : str | None, optional
    path : str | Path | None, optional
        Image file to write: png, svg or pdf.

    Returns
    -------
    Figure
    """
    options: dict[str, Any] = {
        "overlay": overlay,
        "decibels": decibels,
        "min_frequency": min_frequency,
        "max_frequency": max_frequency,
    }
    return _plot(drawing.draw_spectrum, data, columns, title, path, options)


def psd(
    data: DataInterface,
    *columns: str,
    overlay: bool = False,
    min_frequency: float | None = None,
    max_frequency: float | None = None,
    title: str | None = None,
    path: str | Path | None = None,
) -> Figure:
    """
    Plot the power spectral density computed by ``welch`` on a logarithmic scale.

    Parameters
    ----------
    data : DataInterface
        Pipeline result.
    columns : str
        Columns to plot.
    overlay : bool, optional
        Draw all columns in one panel. By default each column has its own panel.
    min_frequency : float | None, optional
        Lowest frequency to show in Hz.
    max_frequency : float | None, optional
        Highest frequency to show in Hz.
    title : str | None, optional
    path : str | Path | None, optional
        Image file to write: png, svg or pdf.

    Returns
    -------
    Figure
    """
    options: dict[str, Any] = {
        "overlay": overlay,
        "min_frequency": min_frequency,
        "max_frequency": max_frequency,
    }
    return _plot(drawing.draw_psd, data, columns, title, path, options)


def spectrogram(
    data: DataInterface,
    *columns: str,
    min_frequency: float | None = None,
    max_frequency: float | None = None,
    dynamic_range: float = 60,
    title: str | None = None,
    path: str | Path | None = None,
) -> Figure:
    """
    Plot the short-time Fourier transform computed by ``stft``; darker is stronger.

    Parameters
    ----------
    data : DataInterface
        Pipeline result.
    columns : str
        Columns to plot.
    min_frequency : float | None, optional
        Lowest frequency to show in Hz.
    max_frequency : float | None, optional
        Highest frequency to show in Hz.
    dynamic_range : float, optional
        Range of the color scale in dB below the maximum. Default is 60.
    title : str | None, optional
    path : str | Path | None, optional
        Image file to write: png, svg or pdf.

    Returns
    -------
    Figure
    """
    options: dict[str, Any] = {
        "min_frequency": min_frequency,
        "max_frequency": max_frequency,
        "dynamic_range": dynamic_range,
    }
    return _plot(drawing.draw_spectrogram, data, columns, title, path, options)


def scalogram(
    data: DataInterface,
    *columns: str,
    min_frequency: float | None = None,
    max_frequency: float | None = None,
    dynamic_range: float = 40,
    title: str | None = None,
    path: str | Path | None = None,
) -> Figure:
    """
    Plot the wavelet transform computed by ``cwt``; darker is stronger.

    Parameters
    ----------
    data : DataInterface
        Pipeline result.
    columns : str
        Columns to plot.
    min_frequency : float | None, optional
        Lowest frequency to show in Hz.
    max_frequency : float | None, optional
        Highest frequency to show in Hz.
    dynamic_range : float, optional
        Range of the color scale in dB below the maximum. Default is 40.
    title : str | None, optional
    path : str | Path | None, optional
        Image file to write: png, svg or pdf.

    Returns
    -------
    Figure
    """
    options: dict[str, Any] = {
        "min_frequency": min_frequency,
        "max_frequency": max_frequency,
        "dynamic_range": dynamic_range,
    }
    return _plot(drawing.draw_scalogram, data, columns, title, path, options)


def bode(
    data: DataInterface,
    *columns: str,
    min_frequency: float | None = None,
    max_frequency: float | None = None,
    title: str | None = None,
    path: str | Path | None = None,
) -> Figure:
    """
    Plot gain, phase and coherence computed by ``bode``. The columns are the system outputs.

    Trust the gain and phase only where the coherence is close to 1.

    Parameters
    ----------
    data : DataInterface
        Pipeline result.
    columns : str
        Columns to plot.
    min_frequency : float | None, optional
        Lowest frequency to show in Hz.
    max_frequency : float | None, optional
        Highest frequency to show in Hz.
    title : str | None, optional
    path : str | Path | None, optional
        Image file to write: png, svg or pdf.

    Returns
    -------
    Figure
    """
    options: dict[str, Any] = {"min_frequency": min_frequency, "max_frequency": max_frequency}
    return _plot(drawing.draw_bode, data, columns, title, path, options)


def histogram(
    data: Any,
    *columns: str,
    bins: int = 50,
    sample_rate: float | None = None,
    title: str | None = None,
    path: str | Path | None = None,
) -> Figure:
    """
    Plot how often each value occurs, with the mean marked.

    Parameters
    ----------
    data : Any
        Pipeline result, DataFrame, mapping, or a one-dimensional array, which is column ``x``.
    columns : str
        Columns to plot.
    bins : int, optional
        Number of bars. Default is 50.
    sample_rate : float | None, optional
        Sample rate in Hz, for data without a time column.
    title : str | None, optional
    path : str | Path | None, optional
        Image file to write: png, svg or pdf.

    Returns
    -------
    Figure
    """
    options: dict[str, Any] = {"bins": bins}
    data = to_data(data, sample_rate)
    return _plot(drawing.draw_histogram, data, columns, title, path, options)
