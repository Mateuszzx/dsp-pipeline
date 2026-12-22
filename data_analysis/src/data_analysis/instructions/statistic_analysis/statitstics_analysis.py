""" "
This module contains the StatisticsOperation class for defining statistics analysis operations.
"""

from abc import abstractmethod
from typing import Any

from data_analysis.instructions import InstructionType, Operation
from data_analysis.logger import Logger

log = Logger()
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
