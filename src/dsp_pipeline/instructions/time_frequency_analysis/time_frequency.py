"""
This module contains the TimeFrequencyOperation class for defining time frequency
analysis operations.
"""

from abc import abstractmethod
from typing import Any

from data_analysis.instructions import InstructionType, Operation
from data_analysis.logger import LibraryLogger

log = LibraryLogger()
tag = __name__


class TimeFrequencyOperation(Operation):
    """
    Foundation interface for time frequency analysis operations.
    """

    instruction_type = InstructionType.TIME_FREQUENCY_ANALYSIS

    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def execute(
        self,
        data: Any,
        cols: list[str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        """Execute the time frequency operation.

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
