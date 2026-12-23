"""
This module contains the StatisticsOperation class for defining statistics analysis operations.
"""

from abc import abstractmethod
from typing import Any

import polars as pl

from dsp_pipeline.data import DataInterface
from dsp_pipeline.instructions import InstructionType, Operation
from dsp_pipeline.instructions._columnwise import (
    SAMPLE_RATE_KEY,
    check_columns,
    column_values,
    merge_results,
    resolve_sample_rate,
)
from dsp_pipeline.instructions.parameters import SAMPLE_RATE_OPTION, Parameters, parameters_of
from dsp_pipeline.instructions.planning import SignalInfo, require_columns
from dsp_pipeline.logger import LibraryLogger

log = LibraryLogger()
tag = __name__


class StatisticsOperation(Operation):
    """
    Foundation interface for statistics analysis operations.
    """

    instruction_type = InstructionType.STATISTICS_ANALYSIS

    def __init__(self) -> None:
        """
        Foundation interface for statistics analysis operations.
        """
        super().__init__()

    @abstractmethod
    def execute(
        self,
        data: Any,
        cols: list[str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        """Execute the statistics operation.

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


class ColumnStatistic(StatisticsOperation):
    """
    Base for operations that reduce each column to a single number.

    Results are stored in the statistics data, with one row per signal in ``column`` and one
    column per statistic, named after the instruction.
    """

    needs_sample_rate: bool = False

    @abstractmethod
    def _reduce(self, *args: Any, **kwargs: Any) -> float:
        """
        Reduce one column. Called as ``_reduce(x, **params)``.

        Parameters
        ----------
        args : Any
            Signal values.
        kwargs : Any
            Parameters from the instruction.

        Returns
        -------
        float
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
        require_columns(cols, info)
        return info

    def accepted_parameters(self) -> Parameters:
        """
        Read the parameters from the calculation.

        Returns
        -------
        Parameters
        """
        return parameters_of(self._reduce, skip=1) | SAMPLE_RATE_OPTION

    def execute(
        self,
        data: DataInterface,
        cols: list[str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> DataInterface:
        """
        Compute the statistic for the columns and store it in the statistics data.

        Parameters
        ----------
        data : DataInterface
        cols : list[str] | None
        params : dict[str, Any] | None

        Returns
        -------
        DataInterface
        """
        cols = check_columns(data, cols)
        options = dict(params or {})
        rate = options.pop(SAMPLE_RATE_KEY, None)
        if self.needs_sample_rate:
            options[SAMPLE_RATE_KEY] = resolve_sample_rate(data, rate)
        values = [float(self._reduce(column_values(data, col), **options)) for col in cols]
        name = self.instruction_name
        existing = data.statistics_data
        if existing is not None and name in existing.columns:
            # Keep this statistic for signals that are not being recomputed.
            old = existing.filter(~pl.col("column").is_in(cols)).select("column", name).drop_nulls()
            cols = [*old["column"].to_list(), *cols]
            values = [*old[name].to_list(), *values]
        table = pl.DataFrame({"column": cols, name: values})
        data.statistics_data = merge_results(existing, table, ["column"])
        return data
