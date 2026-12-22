"""
Interface for frequency analysis operations.
"""

from abc import abstractmethod
from typing import Any

from data_analysis.instructions import InstructionType, Operation
from data_analysis.logger import LibraryLogger

log = LibraryLogger()
tag = __name__


class FrequencyOperation(Operation):
    """
    Foundation interface for frequency analysis operations.
    """

    instruction_type = InstructionType.FREQUENCY_ANALYSIS

    def __init__(self) -> None:
        """
        Foundation interface for frequency analysis operations.
        """
        super().__init__()

    @abstractmethod
    def execute(
        self,
        data: Any,
        cols: list[str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        """Execute the frequency operation.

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
