"""
Shared building blocks for operations that process a DataInterface one column at a time.

The helpers validate input up front and raise on bad configuration, so that a pipeline never
carries on with data that was silently left unprocessed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from dsp_pipeline.data import DataInterface
from dsp_pipeline.instructions.parameters import SAMPLE_RATE_OPTION, Parameters, parameters_of
from dsp_pipeline.instructions.planning import SignalInfo, require_columns

TIME_COLUMN = "time"
SAMPLE_RATE_KEY = "sample_rate"


def check_columns(data: DataInterface, cols: list[str] | None) -> list[str]:
    """
    Check that columns were requested and that all of them exist in the time data.

    Parameters
    ----------
    data : DataInterface
    cols : list[str] | None

    Returns
    -------
    list[str]

    Raises
    ------
    ValueError
        If there is no time data, no columns were given, or a column is missing.
    """
    if data.time_data is None:
        raise ValueError(f"'{data.id}' has no time data.")
    if not cols:
        raise ValueError("No columns specified for the operation.")
    missing = [col for col in cols if col not in data.time_data.columns]
    if missing:
        raise ValueError(f"Columns {missing} not found in time data of '{data.id}'.")
    return cols


def as_signal(x: Any, name: str = "Signal", gaps: bool = False) -> np.ndarray:
    """
    Convert array-like data to a one-dimensional float array.

    Parameters
    ----------
    x : Any
        Array, list, or Pandas or Polars Series.
    name : str
        What to call the data in error messages.
    gaps : bool
        Accept null, NaN and infinite values.

    Returns
    -------
    np.ndarray

    Raises
    ------
    ValueError
        If the data is not one-dimensional, is empty, or contains null, NaN or infinite values.
        A single such value would otherwise spread through a whole filtered signal or spectrum.
    """
    if np.iscomplexobj(x):
        raise ValueError(f"{name} is complex; only real signals are supported.")
    values = np.asarray(x, dtype=float)
    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {values.shape}.")
    if values.size == 0:
        raise ValueError(f"{name} is empty.")
    bad = np.flatnonzero(~np.isfinite(values))
    if bad.size and not gaps:
        raise ValueError(
            f"{name} contains null, NaN or infinite values: {bad.size} of {values.size}, "
            f"the first at row {bad[0]}. The operation 'fill_gaps' can replace them.",
        )
    return values


def check_rate(value: Any) -> float:
    """
    Check a sample rate.

    Parameters
    ----------
    value : Any

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If it is not a positive, finite number.
    """
    rate = float(value)
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError(f"Sample rate must be positive, got {value}.")
    return rate


def column_values(data: DataInterface, col: str, gaps: bool = False) -> np.ndarray:
    """
    Get a time data column as a float array.

    Parameters
    ----------
    data : DataInterface
    col : str
    gaps : bool
        Accept null, NaN and infinite values.

    Returns
    -------
    np.ndarray

    Raises
    ------
    ValueError
        If the column is not numeric or not a valid signal, see ``as_signal``.
    """
    series = data.time_data[col]
    if not series.dtype.is_numeric():
        example = ""
        if series.dtype == pl.String:
            text = series.filter(series.cast(pl.Float64, strict=False).is_null()).drop_nulls()
            example = f"; it contains {text[0]!r}" if len(text) else ""
        raise ValueError(f"Column '{col}' is not numeric (dtype {series.dtype}){example}.")
    return as_signal(series.cast(pl.Float64).to_numpy(), f"Column '{col}'", gaps)


def time_in_seconds(data: DataInterface) -> np.ndarray:
    """
    Get the time column in seconds.

    Parameters
    ----------
    data : DataInterface

    Returns
    -------
    np.ndarray
        Numbers are taken as seconds. Dates and durations are counted from the first sample.

    Raises
    ------
    ValueError
        If the column does not contain numbers, dates or durations.
    """
    series = data.time_data[TIME_COLUMN]
    if series.dtype.is_numeric():
        return series.cast(pl.Float64).to_numpy()
    if series.dtype == pl.Date:
        series = series.cast(pl.Datetime("us"))
    if not isinstance(series.dtype, (pl.Datetime, pl.Duration)):
        raise ValueError(
            f"Column '{TIME_COLUMN}' has the type {series.dtype}; it must contain seconds, dates "
            "with times, or durations.",
        )
    # Counting from the first sample in integers keeps the full precision of dates.
    elapsed = (series - series.drop_nulls().first()).dt.total_nanoseconds()
    return elapsed.cast(pl.Float64).to_numpy() / 1e9


def _same_rate(first: float, second: float) -> bool:
    """
    Compare sample rates with a tolerance of 1 %.

    Parameters
    ----------
    first : float
    second : float

    Returns
    -------
    bool
    """
    return abs(first - second) <= 0.01 * second


def check_rate_matches_time(data: DataInterface, rate: float) -> None:
    """
    Check that a given sample rate does not contradict the time column.

    Irregular times are accepted if either the typical or the average step fits, which allows for
    jitter, gaps, and timestamps that are coarser than the sampling.

    Parameters
    ----------
    data : DataInterface
    rate : float
        Sample rate in Hz.

    Raises
    ------
    ValueError
        If it does.
    """
    if TIME_COLUMN not in data.time_data.columns:
        return
    try:
        time = time_in_seconds(data)
    except ValueError:
        return  # Not needed, because the rate is known.
    time = time[np.isfinite(time)]
    if time.size < 2:
        return
    average = (time[-1] - time[0]) / (time.size - 1)
    if average > 0 and _same_rate(1 / average, rate):
        return
    steps = np.diff(time)
    typical = float(np.median(steps))
    if typical > 0 and _same_rate(1 / typical, rate):
        return
    if typical == 0 and average > 0:
        # Several samples share a timestamp, so the duration is only known to one timestamp step.
        resolution = steps[steps > 0].min()
        if abs((time.size - 1) / rate - (time[-1] - time[0])) <= resolution:
            return

    step = typical if typical > 0 else average
    if step <= 0:
        raise ValueError(f"Column '{TIME_COLUMN}' is not increasing.")
    message = (
        f"The sample rate is given as {rate:g} Hz, but column '{TIME_COLUMN}' says {1 / step:g} Hz"
    )
    for unit, factor in (("ms", 1e3), ("us", 1e6), ("ns", 1e9)):
        if _same_rate(factor / step, rate):
            raise ValueError(f"{message}. The times look like {unit}; set time_unit='{unit}'.")
    raise ValueError(f"{message}. Correct one of them, or remove the '{TIME_COLUMN}' column.")


def check_step_rate(value: float, known: float) -> None:
    """
    Check that the sample rate given for a step is that of the data.

    Parameters
    ----------
    value : float
        Sample rate of the step in Hz.
    known : float
        Sample rate of the data in Hz.

    Raises
    ------
    ValueError
        If it is not.
    """
    if not _same_rate(check_rate(value), check_rate(known)):
        raise ValueError(
            f"The step sets a sample rate of {value:g} Hz, but the data has {known:g} Hz. "
            "Remove it from the step; the rate of the data is used automatically.",
        )


def resolve_sample_rate(data: DataInterface, value: float | None = None) -> float:
    """
    Find the sample rate and store it in ``metadata["sample_rate"]``.

    It is taken from the instruction, the metadata or the time column, which must agree.

    Parameters
    ----------
    data : DataInterface
    value : float | None
        Sample rate in Hz given in the instruction parameters.

    Returns
    -------
    float
        Sample rate in Hz.

    Raises
    ------
    ValueError
        If the rate is not positive, cannot be determined, is contradictory, or the time column is
        not uniform.
    """
    known = (data.metadata or {}).get(SAMPLE_RATE_KEY)
    if value is not None and known is not None:
        check_step_rate(value, known)
    if value is None:
        value = known
    if value is not None:
        rate = check_rate(value)
        check_rate_matches_time(data, rate)
    else:
        rate = _rate_from_time(data)
    # A new dict, because loaders may share one metadata dict between data sets.
    data.metadata = {**(data.metadata or {}), SAMPLE_RATE_KEY: rate}
    return rate


def _rate_from_time(data: DataInterface) -> float:
    """
    Calculate the sample rate from the time column.

    Parameters
    ----------
    data : DataInterface

    Returns
    -------
    float
        Sample rate in Hz.

    Raises
    ------
    ValueError
        If there is no time column or it is not uniform.
    """
    if TIME_COLUMN not in data.time_data.columns:
        raise ValueError(
            f"Unknown sample rate: set '{SAMPLE_RATE_KEY}' in Hz, or provide a '{TIME_COLUMN}' "
            f"column; available: {data.time_data.columns}. If one of them is the time, pass "
            "time_column='...' when reading the data.",
        )
    time = as_signal(time_in_seconds(data), f"Column '{TIME_COLUMN}'")
    if time.size < 2:
        raise ValueError("At least two samples are needed to determine the sample rate.")
    step = (time[-1] - time[0]) / (time.size - 1)
    steps = np.diff(time)
    if step <= 0 or not np.allclose(steps, step, rtol=1e-2, atol=0):
        typical = float(np.median(steps))
        row = int(np.argmax(np.abs(steps - typical) > 0.01 * abs(typical)))
        raise ValueError(
            f"Column '{TIME_COLUMN}' is not uniformly increasing: the step after row {row} is "
            f"{steps[row]:g} s, but {typical:g} s is typical. If the signal was sampled "
            f"evenly, set '{SAMPLE_RATE_KEY}' in Hz.",
        )
    # Times such as 0.001 have no exact binary form, which would give 1000.0000000000001 Hz.
    rate = float(1 / step)
    return float(round(rate)) if abs(rate - round(rate)) < 1e-9 * rate else rate


def time_origin(data: DataInterface) -> float:
    """
    Get the time of the first sample.

    Parameters
    ----------
    data : DataInterface

    Returns
    -------
    float
        First value of a numeric time column, otherwise 0.
    """
    frame = data.time_data
    if TIME_COLUMN in frame.columns and frame[TIME_COLUMN].dtype.is_numeric():
        return float(frame[TIME_COLUMN][0])
    return 0.0


def merge_results(
    existing: pl.DataFrame | None,
    new: pl.DataFrame,
    keys: list[str],
) -> pl.DataFrame:
    """
    Add new result columns to an existing result frame, matching rows on the key columns.

    Rows present on only one side are kept and filled with nulls, so results computed on different
    frequency grids can share a frame. Columns that are computed again are replaced.

    Parameters
    ----------
    existing : pl.DataFrame | None
    new : pl.DataFrame
    keys : list[str]

    Returns
    -------
    pl.DataFrame
    """
    if existing is None:
        return new
    kept = existing.drop([c for c in new.columns if c not in keys], strict=False)
    if kept.columns == keys:
        return new
    # Rows that only held the replaced columns would be left behind as all-null rows.
    kept = kept.filter(pl.any_horizontal(pl.exclude(keys).is_not_null()))
    if kept.select(keys).equals(new.select(keys)):
        # The usual case, several signals on one grid, does not need an expensive join.
        return kept.hstack(new.drop(keys))
    return kept.join(new, on=keys, how="full", coalesce=True).sort(keys)


class ColumnAnalysis:
    """
    Mixin for operations that derive a result table from each column of the time data.

    Subclasses implement ``_analyze``, which returns a frame holding the key columns and one or
    more value columns. Value columns are stored as ``<column>_<value>`` in ``result_attribute``.
    """

    result_attribute: str
    result_keys: list[str]
    needs_sample_rate = True

    def _analyze(self, *args: Any, **kwargs: Any) -> pl.DataFrame:
        """
        Analyze one column. Called as ``_analyze(x, sample_rate, start, **params)``.

        Parameters
        ----------
        args : Any
            Signal values, sample rate in Hz and time of the first sample.
        kwargs : Any
            Parameters from the instruction.

        Returns
        -------
        pl.DataFrame

        Raises
        ------
        NotImplementedError
            If not implemented by the subclass.
        """
        raise NotImplementedError("Subclasses must implement the _analyze method.")

    def check_signal(
        self,
        cols: list[str] | None,
        params: dict[str, Any],
        info: SignalInfo,
    ) -> SignalInfo:
        """
        Check that the operation can work on a signal, before anything is processed.

        Parameters
        ----------
        cols : list[str] | None
        params : dict[str, Any]
        info : SignalInfo

        Returns
        -------
        SignalInfo
        """
        require_columns(cols, info)
        return info

    def accepted_parameters(self) -> Parameters:
        """
        Read the parameters from the calculation.

        Returns
        -------
        Parameters
        """
        return parameters_of(self._analyze, skip=3) | SAMPLE_RATE_OPTION

    def execute(
        self,
        data: DataInterface,
        cols: list[str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> DataInterface:
        """
        Analyze the columns and store the results; the time data is left unchanged.

        Parameters
        ----------
        data : DataInterface
        cols : list[str] | None
        params : dict[str, Any] | None
            Parameters of the operation, plus an optional ``sample_rate`` in Hz.

        Returns
        -------
        DataInterface
        """
        cols = check_columns(data, cols)
        options = dict(params or {})
        rate = resolve_sample_rate(data, options.pop(SAMPLE_RATE_KEY, None))
        start = time_origin(data)

        result = getattr(data, self.result_attribute)
        for col in cols:
            table = self._analyze(column_values(data, col), rate, start, **options)
            table = table.rename(
                {c: f"{col}_{c}" for c in table.columns if c not in self.result_keys},
            )
            result = merge_results(result, table, self.result_keys)
        setattr(data, self.result_attribute, result)
        return data
