"""
This module contains the TimeSeriesOperation class for defining time series operations.
"""

from abc import abstractmethod
from typing import Any

import numpy as np
import polars as pl

from data_analysis.data import DataInterface
from data_analysis.instructions import InstructionType, Operation
from data_analysis.instructions._columnwise import (
    SAMPLE_RATE_KEY,
    TIME_COLUMN,
    check_columns,
    column_values,
    resolve_sample_rate,
)
from data_analysis.logger import LibraryLogger

log = LibraryLogger()
tag = __name__


class TimeSeriesOperation(Operation):
    """
    Foundation class for time series operations in Data Analysis.
    """

    instruction_type = InstructionType.TIMESERIES_OPERATION

    def __init__(self) -> None:
        """Foundation class for time series operations in ABB Data Analysis."""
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
            pl.Series(col + suffix, self._transform(column_values(data, col), **options))
            for col in cols
        ]
        data.time_data = data.time_data.with_columns(results)
        return data


class RateChange(TimeSeriesOperation):
    """
    Base for operations that change the sample rate, and with it the length of the time data.

    All columns of a frame share one length, so columns that are not processed are dropped. The
    time column is rebuilt and ``metadata["sample_rate"]`` is updated.
    """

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
            start = column_values(data, TIME_COLUMN)[0]
            time = start + np.arange(len(results[0])) / new_rate
            results.insert(0, pl.Series(TIME_COLUMN, time))

        data.time_data = pl.DataFrame(results)
        # A new dict, because loaders may share one metadata dict between data sets.
        data.metadata = {**(data.metadata or {}), SAMPLE_RATE_KEY: new_rate}
        return data
