"""
Drawing functions behind the plots. Each one draws a DataInterface onto an empty figure.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import LogLocator, NullFormatter

from dsp_pipeline.data import DataInterface
from dsp_pipeline.instructions._columnwise import SAMPLE_RATE_KEY, TIME_COLUMN, check_columns
from dsp_pipeline.instructions.parameters import Count, Positive

SURFACE = "#ffffff"
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"
# Ordered so that neighbouring colors stay distinct for color-blind readers.
SERIES = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "dsp_blue",
    [SURFACE, "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)
MAX_BUCKETS = 2000


def reduce_points(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Thin out a long line to the minimum and maximum of each short section.

    The drawn line looks the same, and short spikes stay visible, unlike with plain decimation.

    Parameters
    ----------
    x : np.ndarray
    y : np.ndarray

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
    """
    if y.size <= 4 * MAX_BUCKETS:
        return x, y
    size = y.size // MAX_BUCKETS
    end = y.size // size * size
    blocks = y[:end].reshape(-1, size)
    offsets = np.arange(0, end, size)
    low = offsets + np.where(np.isnan(blocks), np.inf, blocks).argmin(axis=1)
    high = offsets + np.where(np.isnan(blocks), -np.inf, blocks).argmax(axis=1)
    index = np.unique(np.concatenate([[0], low, high, np.arange(end, y.size), [y.size - 1]]))
    return x[index], y[index]


def _axes(
    figure: Figure,
    rows: int,
    height: float = 2.4,
    share_x: bool = True,
) -> list[Axes]:
    """
    Create stacked panels.

    Parameters
    ----------
    figure : Figure
    rows : int
    height : float
        Height of one panel in inches.
    share_x : bool
        Use the same horizontal axis for all panels.

    Returns
    -------
    list[Axes]
    """
    figure.set_layout_engine("constrained")
    figure.set_facecolor(SURFACE)
    figure.set_size_inches(9, max(3.6, height * rows + 0.6))
    axes = list(figure.subplots(rows, 1, sharex=share_x, squeeze=False)[:, 0])
    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.set_axisbelow(True)
        ax.grid(True, color=GRID, linewidth=0.75)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(BASELINE)
        ax.tick_params(which="both", colors=MUTED, labelsize=9, length=0)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
    return axes


def _title(ax: Axes, text: str) -> None:
    """
    Set a left-aligned title. Dollar signs in column names are not treated as formulas.

    Parameters
    ----------
    ax : Axes
    text : str
    """
    ax.set_title(text, loc="left", fontsize=10, color=INK, parse_math=False)


def _label_log_axis(axis: Axis) -> None:
    """
    Label a logarithmic frequency axis at 1, 2, 5, 10, 20, 50 and so on.

    Parameters
    ----------
    axis : Axis
    """
    axis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    axis.set_major_formatter(lambda value, _: f"{value:,g}")
    axis.set_minor_formatter(NullFormatter())


def _legend(ax: Axes) -> None:
    """
    Add a legend above the plot, where it cannot cover the data.

    Parameters
    ----------
    ax : Axes
    """
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1, 1),
        ncols=4,
        frameon=False,
        fontsize=9,
        labelcolor=MUTED,
        borderaxespad=0.2,
    )


def _line(ax: Axes, x: np.ndarray, y: np.ndarray, color: str, label: str | None = None) -> None:
    """
    Draw a line, thinner if it is dense.

    Parameters
    ----------
    ax : Axes
    x : np.ndarray
    y : np.ndarray
    color : str
    label : str | None
    """
    x, y = reduce_points(x, y)
    width = 1.5 if y.size <= 1500 else 0.8
    ax.plot(x, y, color=color, linewidth=width, solid_joinstyle="round", label=label)


def _panels(
    figure: Figure,
    cols: list[str],
    overlay: bool,
) -> list[tuple[Axes, str, str]]:
    """
    Assign each column a panel and a color.

    Parameters
    ----------
    figure : Figure
    cols : list[str]
    overlay : bool
        Draw all columns in one panel instead of one panel each.

    Returns
    -------
    list[tuple[Axes, str, str]]
        Panel, column and color.

    Raises
    ------
    ValueError
        If there are more overlaid columns than distinct colors.
    """
    if not overlay:
        axes = _axes(figure, len(cols))
        for ax, col in zip(axes, cols, strict=True):
            _title(ax, col)
        return [(ax, col, SERIES[0]) for ax, col in zip(axes, cols, strict=True)]
    if len(cols) > len(SERIES):
        raise ValueError(f"At most {len(SERIES)} columns can be overlaid; use overlay=False.")
    ax = _axes(figure, 1, height=3.6)[0]
    return [(ax, col, color) for col, color in zip(cols, SERIES, strict=False)]


def _results(
    frame: pl.DataFrame | None,
    cols: list[str] | None,
    value: str,
    operation: str,
) -> pl.DataFrame:
    """
    Check that the results to plot have been computed.

    Parameters
    ----------
    frame : pl.DataFrame | None
    cols : list[str] | None
    value : str
        Suffix of the result columns.
    operation : str
        Operation that computes them, for the error message.

    Returns
    -------
    pl.DataFrame

    Raises
    ------
    ValueError
        If they have not.
    """
    if not cols:
        raise ValueError("No columns specified for the plot.")
    missing = [c for c in cols if frame is None or f"{c}_{value}" not in frame.columns]
    if frame is None or missing:
        raise ValueError(
            f"No '{operation}' results for {missing}; run '{operation}' on them first.",
        )
    return frame


def _crop(frame: pl.DataFrame, key: str, low: float | None, high: float | None) -> pl.DataFrame:
    """
    Keep the rows in a range.

    Parameters
    ----------
    frame : pl.DataFrame
    key : str
    low : float | None
    high : float | None

    Returns
    -------
    pl.DataFrame

    Raises
    ------
    ValueError
        If nothing is left.
    """
    if low is not None:
        frame = frame.filter(pl.col(key) >= low)
    if high is not None:
        frame = frame.filter(pl.col(key) <= high)
    if frame.is_empty():
        raise ValueError(f"There is no data with {key} between {low} and {high}.")
    return frame


def draw_signal(
    figure: Figure,
    data: DataInterface,
    cols: list[str] | None,
    *,
    overlay: bool = False,
    start: float | None = None,
    end: float | None = None,
) -> None:
    """
    Plot signals over time, with markers on the peaks if ``peak_finding`` was run.

    Parameters
    ----------
    overlay : bool, optional
        Draw all columns in one panel, to compare signals with the same unit. By default each
        column has its own panel.
    start : float | None, optional
        First time to show.
    end : float | None, optional
        Last time to show.
    """
    cols = check_columns(data, cols)
    frame = data.time_data
    label = "Time (s)"
    if TIME_COLUMN not in frame.columns:
        rate = (data.metadata or {}).get(SAMPLE_RATE_KEY)
        label = "Time (s)" if rate else "Sample"
        step = 1 / rate if rate else 1
        frame = frame.with_columns(pl.Series(TIME_COLUMN, np.arange(frame.height) * step))
    elif not frame[TIME_COLUMN].dtype.is_numeric():
        label = "Time"
    frame = _crop(frame, TIME_COLUMN, start, end)
    time = frame[TIME_COLUMN].to_numpy()

    panels = _panels(figure, cols, overlay)
    for ax, col, color in panels:
        values = frame[col].cast(pl.Float64).to_numpy()
        _line(ax, time, values, color, col if overlay else None)
        if not overlay and f"{col}_peak" in frame.columns:
            peaks = frame[f"{col}_peak"].to_numpy()
            name = f"Peaks ({peaks.sum()})"
            style: dict[str, Any] = {
                "color": SERIES[1],
                "edgecolors": SURFACE,
                "linewidths": 1.2,
                "zorder": 3,
            }
            ax.scatter(time[peaks], values[peaks], s=45, label=name, **style)
            _legend(ax)
        ax.margins(x=0.01)
    if overlay and len(cols) > 1:
        _legend(panels[0][0])
    panels[-1][0].set_xlabel(label)


def draw_spectrum(
    figure: Figure,
    data: DataInterface,
    cols: list[str] | None,
    *,
    overlay: bool = False,
    decibels: bool = False,
    min_frequency: float | None = None,
    max_frequency: float | None = None,
) -> None:
    """
    Plot the amplitude spectrum computed by ``fft`` and label the strongest frequency.

    Parameters
    ----------
    overlay : bool, optional
        Draw all columns in one panel. By default each column has its own panel.
    decibels : bool, optional
        Show 20 * log10(amplitude) instead of the amplitude. Default is False.
    min_frequency : float | None, optional
        Lowest frequency to show in Hz.
    max_frequency : float | None, optional
        Highest frequency to show in Hz.
    """
    frame = _results(data.frequency_data, cols, "magnitude", "fft")
    panels = _panels(figure, cols or [], overlay)
    for ax, col, color in panels:
        part = frame.select("frequency", f"{col}_magnitude").drop_nulls()
        part = _crop(part, "frequency", min_frequency, max_frequency)
        frequency, values = part["frequency"].to_numpy(), part[f"{col}_magnitude"].to_numpy()
        if decibels:
            values = 20 * np.log10(np.maximum(values, max(values.max(), 1e-300) * 1e-10))
        _line(ax, frequency, values, color, col if overlay else None)
        ax.set_ylabel("Amplitude (dB)" if decibels else "Amplitude")
        ax.margins(x=0.01, y=0.15)
        if not decibels:
            ax.set_ylim(bottom=0)
        oscillating = np.flatnonzero(frequency > 0)
        if not overlay and oscillating.size:
            peak = oscillating[values[oscillating].argmax()]
            left = frequency[peak] < (frequency[0] + frequency[-1]) / 2
            style: dict[str, Any] = {
                "color": color,
                "edgecolors": SURFACE,
                "linewidths": 1.2,
                "zorder": 3,
            }
            ax.scatter(frequency[peak], values[peak], s=45, **style)
            ax.annotate(
                f"{frequency[peak]:,.4g} Hz",
                (frequency[peak], values[peak]),
                xytext=(8 if left else -8, 3),
                textcoords="offset points",
                ha="left" if left else "right",
                fontsize=9,
                color=INK,
            )
    if overlay and len(panels) > 1:
        _legend(panels[0][0])
    panels[-1][0].set_xlabel("Frequency (Hz)")


def draw_psd(
    figure: Figure,
    data: DataInterface,
    cols: list[str] | None,
    *,
    overlay: bool = False,
    min_frequency: float | None = None,
    max_frequency: float | None = None,
) -> None:
    """
    Plot the power spectral density computed by ``welch`` on a logarithmic scale.

    Parameters
    ----------
    overlay : bool, optional
        Draw all columns in one panel. By default each column has its own panel.
    min_frequency : float | None, optional
        Lowest frequency to show in Hz.
    max_frequency : float | None, optional
        Highest frequency to show in Hz.
    """
    frame = _results(data.frequency_data, cols, "psd", "welch")
    panels = _panels(figure, cols or [], overlay)
    for ax, col, color in panels:
        part = frame.select("frequency", f"{col}_psd").drop_nulls()
        part = _crop(part, "frequency", min_frequency, max_frequency)
        values = part[f"{col}_psd"].to_numpy()
        # Zeros cannot be shown on a logarithmic scale and become gaps.
        values = np.where(values > 0, values, np.nan)
        _line(ax, part["frequency"].to_numpy(), values, color, col if overlay else None)
        ax.set_yscale("log")
        ax.set_ylabel("PSD (unit²/Hz)")
        ax.margins(x=0.01)
    if overlay and len(panels) > 1:
        _legend(panels[0][0])
    panels[-1][0].set_xlabel("Frequency (Hz)")


def _draw_map(
    figure: Figure,
    data: DataInterface,
    cols: list[str] | None,
    operation: str,
    limits: tuple[float | None, float | None],
    dynamic_range: float,
    log_frequency: bool,
) -> None:
    """
    Draw time-frequency results as a heatmap in dB relative to the maximum.

    Parameters
    ----------
    figure : Figure
    data : DataInterface
    cols : list[str] | None
    operation : str
        Operation that computed the results.
    limits : tuple[float | None, float | None]
        Frequency range in Hz.
    dynamic_range : float
    log_frequency : bool

    Raises
    ------
    ValueError
        If the dynamic range is not positive or there are too few results for a map.
    """
    if dynamic_range <= 0:
        raise ValueError(f"dynamic_range must be positive, got {dynamic_range}.")
    frame = _results(data.time_frequency_data, cols, operation, operation)
    cols = cols or []
    axes = _axes(figure, len(cols), height=3)
    for ax, col in zip(axes, cols, strict=True):
        part = frame.select("time", "frequency", f"{col}_{operation}").drop_nulls()
        part = _crop(part, "frequency", *limits).sort("time", "frequency")
        time = part["time"].unique().sort().to_numpy()
        frequency = part["frequency"].unique().sort().to_numpy()
        if time.size < 2 or frequency.size < 2 or part.height != time.size * frequency.size:
            raise ValueError(
                f"The '{operation}' results of '{col}' are not a grid of 2 x 2 or more.",
            )
        values = part[f"{col}_{operation}"].to_numpy().reshape(time.size, frequency.size)
        if time.size > MAX_BUCKETS:
            # Keep the maximum of neighbouring times, so that short events stay visible.
            starts = np.arange(0, time.size, -(-time.size // MAX_BUCKETS))
            values, time = np.maximum.reduceat(values, starts, axis=0), time[starts]
        top = values.max() or 1.0
        level = 20 * np.log10(np.maximum(values / top, 10 ** (-dynamic_range / 20)))
        mesh = ax.pcolormesh(
            time,
            frequency,
            level.T,
            cmap=SEQUENTIAL,
            vmin=-dynamic_range,
            vmax=0,
            shading="nearest",
            rasterized=True,
        )
        ax.grid(False)
        if log_frequency:
            ax.set_yscale("log")
            _label_log_axis(ax.yaxis)
        _title(ax, col)
        ax.set_ylabel("Frequency (Hz)")
        bar = figure.colorbar(mesh, ax=ax, pad=0.01)
        bar.set_label("dB relative to maximum", color=MUTED, fontsize=9)
        bar.ax.tick_params(colors=MUTED, labelsize=9, length=0)
        bar.outline.set_visible(False)  # ty: ignore[call-non-callable]
    axes[-1].set_xlabel("Time (s)")


def draw_spectrogram(
    figure: Figure,
    data: DataInterface,
    cols: list[str] | None,
    *,
    min_frequency: float | None = None,
    max_frequency: float | None = None,
    dynamic_range: Positive = 60,
) -> None:
    """
    Plot the short-time Fourier transform computed by ``stft``; darker is stronger.

    Parameters
    ----------
    min_frequency : float | None, optional
        Lowest frequency to show in Hz.
    max_frequency : float | None, optional
        Highest frequency to show in Hz.
    dynamic_range : float, optional
        Range of the color scale in dB below the maximum. Default is 60.
    """
    limits = (min_frequency, max_frequency)
    _draw_map(figure, data, cols, "stft", limits, dynamic_range, log_frequency=False)


def draw_scalogram(
    figure: Figure,
    data: DataInterface,
    cols: list[str] | None,
    *,
    min_frequency: float | None = None,
    max_frequency: float | None = None,
    dynamic_range: Positive = 40,
) -> None:
    """
    Plot the wavelet transform computed by ``cwt``; darker is stronger.

    Parameters
    ----------
    min_frequency : float | None, optional
        Lowest frequency to show in Hz.
    max_frequency : float | None, optional
        Highest frequency to show in Hz.
    dynamic_range : float, optional
        Range of the color scale in dB below the maximum. Default is 40.
    """
    limits = (min_frequency, max_frequency)
    _draw_map(figure, data, cols, "cwt", limits, dynamic_range, log_frequency=True)


def draw_bode(
    figure: Figure,
    data: DataInterface,
    cols: list[str] | None,
    *,
    min_frequency: float | None = None,
    max_frequency: float | None = None,
) -> None:
    """
    Plot gain, phase and coherence computed by ``bode``. The columns are the system outputs.

    Trust the gain and phase only where the coherence is close to 1.

    Parameters
    ----------
    min_frequency : float | None, optional
        Lowest frequency to show in Hz.
    max_frequency : float | None, optional
        Highest frequency to show in Hz.
    """
    frame = _results(data.frequency_data, cols, "gain_db", "bode")
    cols = cols or []
    if len(cols) > len(SERIES):
        raise ValueError(f"At most {len(SERIES)} outputs can be shown in one plot.")
    axes = _axes(figure, 3, height=2)
    for col, color in zip(cols, SERIES, strict=False):
        names = [f"{col}_gain_db", f"{col}_phase_deg", f"{col}_coherence"]
        part = frame.select("frequency", *names).drop_nulls().filter(pl.col("frequency") > 0)
        part = _crop(part, "frequency", min_frequency, max_frequency)
        frequency = part["frequency"].to_numpy()
        gain, phase, coherence = (part[name].to_numpy() for name in names)
        if np.isfinite(phase).all():
            phase = np.unwrap(phase, period=360)
        for ax, values in zip(axes, (gain, phase, coherence), strict=True):
            values = np.where(np.isfinite(values), values, np.nan)
            _line(ax, frequency, values, color, col)
    for ax, title in zip(axes, ("Gain (dB)", "Phase (°)", "Coherence"), strict=True):
        ax.set_xscale("log")
        ax.margins(x=0.01)
        _title(ax, title)
    axes[2].set_ylim(0, 1.05)
    _label_log_axis(axes[2].xaxis)
    axes[2].set_xlabel("Frequency (Hz)")
    if len(cols) > 1:
        _legend(axes[0])


def draw_histogram(
    figure: Figure,
    data: DataInterface,
    cols: list[str] | None,
    *,
    bins: Count = 50,
) -> None:
    """
    Plot how often each value occurs, with the mean marked.

    Parameters
    ----------
    bins : int, optional
        Number of bars. Default is 50.
    """
    cols = check_columns(data, cols)
    # Signals can have different units, so each has its own horizontal scale.
    axes = _axes(figure, len(cols), share_x=False)
    for ax, col in zip(axes, cols, strict=True):
        values = data.time_data[col].cast(pl.Float64).to_numpy()
        values = values[np.isfinite(values)]
        if values.size == 0:
            raise ValueError(f"Column '{col}' has no values to plot.")
        counts, edges = np.histogram(values, bins=bins)
        gap: dict[str, Any] = {"edgecolor": SURFACE, "linewidth": 0.75}
        ax.bar(edges[:-1], counts, np.diff(edges), align="edge", color=SERIES[0], **gap)
        mean = values.mean()
        ax.axvline(mean, color=MUTED, linewidth=1.1, dashes=(6, 4))
        ax.set_ylim(0, counts.max() * 1.18)
        ax.annotate(
            f"Mean {mean:,.3g}",
            (mean, 1),
            xycoords=("data", "axes fraction"),
            xytext=(5, -4),
            textcoords="offset points",
            va="top",
            fontsize=9,
            color=INK,
        )
        ax.grid(False, axis="x")
        ax.set_ylabel("Samples")
        _title(ax, col)
    axes[-1].set_xlabel("Value")
