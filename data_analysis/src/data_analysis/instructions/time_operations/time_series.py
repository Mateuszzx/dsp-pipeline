"""
This module contains the TimeSeriesOperation class for defining time series operations.
"""

from abc import abstractmethod
from typing import Any

from data_analysis.instructions import InstructionType, Operation
from data_analysis.logger import Logger

log = Logger()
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
