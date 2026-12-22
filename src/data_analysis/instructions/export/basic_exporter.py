"""
Basic Exporter Module, based on the polars io interface.
"""

from typing import Any

from data_analysis.data import DataInterface
from data_analysis.instructions import register_instruction
from data_analysis.logger import LibraryLogger

from .exporter import ExportInterface

log = LibraryLogger()
tag = __name__


@register_instruction
class BasicExporter(ExportInterface):
    """
    Basic Exporter Module, based on the polars io interface.

    """

    instruction_name = "basic_export"

    def _export(self, data: DataInterface, cols: list[str], params: dict[str, Any]) -> None:
        """
        Export the data to the specified path, with CSV format, using the polars io interface.

        Parameters
        ----------
        data : DataInterface
            The data to be exported.
        cols : list[str]
            Columns to be exported.
        params : dict[str | Any]
            Additional parameters for the export operation,
            including the 'path' key for the export destination.

        Returns
        -------
        None

        """
        path = params.get("path")
        data.time_data.write_csv(path)
