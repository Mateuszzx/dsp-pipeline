"""
Exporter Interface Module, defining the base class for data export operations.
"""

from abc import abstractmethod
from typing import Any

from data_analysis.data.data_interface import DataInterface
from data_analysis.instructions import InstructionType, Operation
from data_analysis.logger import LibraryLogger

log = LibraryLogger()
tag = __name__


class ExportInterface(Operation):
    """
    ExportInterface is an abstract base class for export operations in data analysis.
    It defines the structure and behavior that all export operations must implement.
    """

    instruction_type = InstructionType.EXPORT

    def __init__(self) -> None:
        """Foundation class for export operations in Data Analysis."""
        super().__init__()

    def execute(
        self,
        data: DataInterface,
        cols: list[str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> DataInterface:
        """
        Execute the export operation. With the additional checks for the presence of the 'path'
        key in params and the cols list.

        Parameters
        ----------
        data : DataInterface
            Data Interface object containing the data to be exported.
        cols : list[str] | None
            List of columns to be exported.
        params : dict[str | Any] | None
            Additional parameters for the export operation.

        Returns
        -------
        DataInterface

        """
        if params is None or "path" not in params:
            log.error(tag, "Export path not provided in parameters.")
            return data
        if cols is None:
            log.error(tag, "Columns to export not provided.")
            return data

        self._export(data, cols, params)
        return data

    @abstractmethod
    def _export(self, data: DataInterface, cols: list[str], params: dict[str, Any]) -> None:
        """
        Abstract method to be implemented by subclasses for specific export operations.

        Parameters
        ----------
        data : DataInterface
            Data Interface object containing the data to be exported.
        cols : list[str]
            List of columns to be exported.
        params : dict[str | Any]
            Additional parameters for the export operation.

        Returns
        -------
        None

        """
        pass
