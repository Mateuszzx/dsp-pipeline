"""
This module contains the TimeSeriesOperation class for defining time series operations.
"""

from abc import abstractmethod
from dataclasses import replace
from typing import Any

import numpy as np
import polars as pl

from dsp_pipeline.data import DataInterface
from dsp_pipeline.instructions import InstructionType, Operation
from dsp_pipeline.instructions._columnwise import (
    SAMPLE_RATE_KEY,
    TIME_COLUMN,
    check_columns,
    column_values,
    resolve_sample_rate,
)
from dsp_pipeline.instructions.parameters import (
    SAMPLE_RATE_OPTION,
    SUFFIX_OPTION,
    Parameters,
    parameters_of,
)
from dsp_pipeline.instructions.planning import SignalInfo, require_columns
from dsp_pipeline.logger import LibraryLogger

log = LibraryLogger()
tag = __name__


class TimeSeriesOperation(Operation):
    """
    Foundation class for time series operations in Data Analysis.
    """

    instruction_type = InstructionType.TIMESERIES_OPERATION

    def __init__(self) -> None:
        """Foundation class for time series operations in the pipeline."""
        super().__init__()

    @abstractmethod
    def execute(
        self,
        data: Any,
        cols: list[str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        """Execute the time series operation.

        Parameters
        ----------
        data : Any
                The data to be processed.
        cols : list[str] | None
                The columns to apply the operation on.
        params : dict[str, Any] | None
                Additional parameters for the operation.

        Returns
        -------
        Any
            The processed data.
        """
        raise NotImplementedError("Subclasses must implement the execute method.")


class ColumnTransform(TimeSeriesOperation):
    """
    Base for operations that turn each column into a new column of the same length.

    Subclasses implement ``_transform``. Its keyword arguments are the parameters accepted in the
    configuration, so a misspelled parameter raises a TypeError.
    """

    needs_sample_rate: bool = False
    default_suffix: str = ""
    accepts_gaps: bool = False

    @abstractmethod
    def _transform(self, *args: Any, **kwargs: Any) -> np.ndarray:
        """
        Transform one column. Called as ``_transform(x, **params)``.

        Parameters
        ----------
        args : Any
            Signal values.
        kwargs : Any
            Parameters from the instruction, and ``sample_rate`` if ``needs_sample_rate`` is set.

        Returns
        -------
        np.ndarray
        """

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
        new = [f"{col}{params['suffix'] or ''}" for col in require_columns(cols, info)]
        if info.columns is None:
            return info
        return replace(info, columns=tuple(dict.fromkeys([*info.columns, *new])))

    def accepted_parameters(self) -> Parameters:
        """
        Read the parameters from the calculation.

        Returns
        -------
        Parameters
        """
        return parameters_of(self._transform, skip=1) | SAMPLE_RATE_OPTION | SUFFIX_OPTION

    def execute(
        self,
        data: DataInterface,
        cols: list[str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> DataInterface:
        """
        Transform the columns of the time data.

        Parameters
        ----------
        data : DataInterface
        cols : list[str] | None
        params : dict[str, Any] | None
            Parameters of the operation, plus optional ``sample_rate`` in Hz and ``suffix``.
            With a suffix the result goes to a new column instead of replacing the source.

        Returns
        -------
        DataInterface
        """
        cols = check_columns(data, cols)
        options = dict(params or {})
        suffix = options.pop("suffix", self.default_suffix)
        rate = options.pop(SAMPLE_RATE_KEY, None)
        if self.needs_sample_rate:
            options[SAMPLE_RATE_KEY] = resolve_sample_rate(data, rate)

        results = [
            pl.Series(
                col + suffix,
                self._transform(column_values(data, col, self.accepts_gaps), **options),
            )
            for col in cols
        ]
        data.time_data = data.time_data.with_columns(results)
        return data


def _new_time(old: pl.Series, size: int, rate: float) -> pl.Series:
    """
    Make a time column for a new sample rate, with the start and type of the old one.

    Parameters
    ----------
    old : pl.Series
    size : int
    rate : float
        New sample rate in Hz.

    Returns
    -------
    pl.Series

    Raises
    ------
    ValueError
        If the old column does not start with a time.
    """
    seconds = np.arange(size) / rate
    start = old[0]
    if start is None or old.dtype == pl.String:
        raise ValueError(f"Column '{TIME_COLUMN}' does not start with a valid time.")
    if old.dtype.is_numeric():
        return pl.Series(TIME_COLUMN, float(start) + seconds)
    first = old.head(1).cast(pl.Datetime("us")) if old.dtype == pl.Date else old.head(1)
    offsets = pl.Series(np.rint(seconds * 1e9).astype(np.int64)).cast(pl.Duration("ns"))
    if isinstance(first.dtype, pl.Datetime):
        first = first.cast(pl.Datetime("ns", first.dtype.time_zone))
    return (pl.Series(TIME_COLUMN, [first[0]] * size, dtype=first.dtype) + offsets).alias(
        TIME_COLUMN,
    )


class RateChange(TimeSeriesOperation):
    """
    Base for operations that change the sample rate, and with it the length of the time data.

    All columns of a frame share one length, so columns that are not processed are dropped. The
    time column is rebuilt and ``metadata["sample_rate"]`` is updated.
    """

    needs_sample_rate = True

    @abstractmethod
    def _change_rate(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, float]:
        """
        Resample one column. Called as ``_change_rate(x, sample_rate, **params)``.

        Parameters
        ----------
        args : Any
            Signal values and sample rate in Hz.
        kwargs : Any
            Parameters from the instruction.

        Returns
        -------
        tuple[np.ndarray, float]
            New values and new sample rate in Hz.
        """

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
        kept = require_columns(cols, info)
        if info.columns is not None:
            kept = [col for col in info.columns if col in kept or col == TIME_COLUMN]
        rate = size = None
        if info.sample_rate is not None:
            rate, size = self._new_rate_and_size(params, info.sample_rate, info.size)
        columns = None if info.columns is None else tuple(kept)
        return SignalInfo(columns, rate, size)

    def _new_rate_and_size(
        self,
        params: dict[str, Any],
        rate: float,
        size: int | None,
    ) -> tuple[float | None, int | None]:
        """
        Predict the sample rate and length after the operation. Unknown by default.

        Parameters
        ----------
        params : dict[str, Any]
        rate : float
        size : int | None
            None if unknown.

        Returns
        -------
        tuple[float | None, int | None]
        """
        return None, None

    def accepted_parameters(self) -> Parameters:
        """
        Read the parameters from the calculation.

        Returns
        -------
        Parameters
        """
        return parameters_of(self._change_rate, skip=2) | SAMPLE_RATE_OPTION

    def execute(
        self,
        data: DataInterface,
        cols: list[str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> DataInterface:
        """
        Change the sample rate of the columns.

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
        cols = [col for col in check_columns(data, cols) if col != TIME_COLUMN]
        if not cols:
            raise ValueError("No signal columns specified for the operation.")
        options = dict(params or {})
        rate = resolve_sample_rate(data, options.pop(SAMPLE_RATE_KEY, None))

        new_rate = rate
        results = []
        for col in cols:
            values, new_rate = self._change_rate(column_values(data, col), rate, **options)
            results.append(pl.Series(col, values))

        dropped = [c for c in data.time_data.columns if c not in cols and c != TIME_COLUMN]
        if dropped:
            log.warning(tag, f"'{self.instruction_name}' drops unprocessed columns: {dropped}")
        if TIME_COLUMN in data.time_data.columns:
            results.insert(0, _new_time(data.time_data[TIME_COLUMN], len(results[0]), new_rate))

        data.time_data = pl.DataFrame(results)
        # A new dict, because loaders may share one metadata dict between data sets.
        data.metadata = {**(data.metadata or {}), SAMPLE_RATE_KEY: new_rate}
        return data
