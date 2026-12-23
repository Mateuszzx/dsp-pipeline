"""
This module contains the Detrend class for detrending time series data.
"""

from typing import Any, Literal

import polars as pl
from scipy.signal import detrend as scipy_detrend

from dsp_pipeline.instructions import register_instruction
from dsp_pipeline.instructions.parameters import Parameters, parameters_of
from dsp_pipeline.instructions.planning import SignalInfo, require_columns
from dsp_pipeline.instructions.time_operations import TimeSeriesOperation
from dsp_pipeline.logger import LibraryLogger

log = LibraryLogger()
tag = __name__


def _parameters(*, type: Literal["linear", "constant"] = "linear", strict: bool = False) -> None:
    """Declare the parameters of the operation."""


@register_instruction
class Detrend(TimeSeriesOperation):
    """Detrend a time series in place

    Parameters
    ----------
    type : str, optional
            Type of detrending, "linear" or "constant". Default is "linear".
    strict : bool, optional
            Raise an error if a column cannot be detrended, instead of logging it and leaving the
            column unchanged. Default is False, but ``Pipeline`` sets it to True.
    """

    instruction_name = "detrend"

    def __init__(self):
        super().__init__()
        log.debug(
            tag,
            f"Initialized Detrend operation with instruction name '{self.instruction_name}' \
				and type '{self.instruction_type}'",
        )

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
        return parameters_of(_parameters)

    def execute(
        self,
        data,
        cols: list[str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        """
        Parameters
        ----------
        data : Any
        cols : list[str] | None
        params : dict[str | Any] | None

        Returns
        -------
        Any
            Data with detrended columns.
        """
        if cols is None:
            log.warning(tag, "No columns specified for detrending.")
            return

        if params is None:
            params = {}

        log.debug(tag, f"Executing detrend operation with parameters: {params} on columns: {cols}")

        for col in cols:
            try:
                log.debug(tag, f"Processing column '{col}' for detrending")
                if col not in data.time_data.columns:
                    log.warning(tag, f"Column '{col}' not found in time data. Skipping.")
                    continue
                array = data.time_data[col].to_numpy()
                detrended_array = scipy_detrend(array, type=params.get("type", "linear"))
                data.time_data = data.time_data.with_columns(pl.Series(detrended_array).alias(col))
            except Exception as e:
                if params.get("strict", False):
                    raise
                log.error(tag, f"Error checking column '{col}': {e}")
                continue

        return data
