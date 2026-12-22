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


def as_signal(x: Any, name: str = "Signal") -> np.ndarray:
    """
    Convert array-like data to a one-dimensional float array.

    Parameters
    ----------
    x : Any
        Array, list, or Pandas or Polars Series.
    name : str
        What to call the data in error messages.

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
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains null, NaN or infinite values.")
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


def column_values(data: DataInterface, col: str) -> np.ndarray:
    """
    Get a time data column as a float array.

    Parameters
    ----------
    data : DataInterface
    col : str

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
        raise ValueError(f"Column '{col}' is not numeric (dtype {series.dtype}).")
    return as_signal(series.cast(pl.Float64).to_numpy(), f"Column '{col}'")


def resolve_sample_rate(data: DataInterface, value: float | None = None) -> float:
    """
    Find the sample rate: explicit value, then ``metadata["sample_rate"]``, then the time column.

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
        If the rate is not positive, cannot be determined, or the time column is not uniform.
    """
    if value is None:
        value = (data.metadata or {}).get(SAMPLE_RATE_KEY)
    if value is not None:
        return check_rate(value)

    if TIME_COLUMN not in data.time_data.columns:
        raise ValueError(
            f"Unknown sample rate: set '{SAMPLE_RATE_KEY}' in the instruction kwargs or the "
            f"metadata, or provide a '{TIME_COLUMN}' column in seconds.",
        )
    time = column_values(data, TIME_COLUMN)
    if time.size < 2:
        raise ValueError("At least two samples are needed to determine the sample rate.")
    step = (time[-1] - time[0]) / (time.size - 1)
    if step <= 0 or not np.allclose(np.diff(time), step, rtol=1e-2, atol=0):
        raise ValueError(f"Column '{TIME_COLUMN}' is not uniformly increasing; resample it first.")
    return float(1 / step)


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
