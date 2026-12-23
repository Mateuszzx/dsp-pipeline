"""
Basic Exporter Module, based on the polars io interface.
"""

from pathlib import Path
from typing import Any

from dsp_pipeline.data import DataInterface
from dsp_pipeline.instructions import register_instruction
from dsp_pipeline.instructions.parameters import Parameters, parameters_of
from dsp_pipeline.logger import LibraryLogger

from .exporter import ExportInterface

log = LibraryLogger()
tag = __name__


def _parameters(*, path: str | Path) -> None:
    """Declare the parameters of the operation."""


@register_instruction
class BasicExporter(ExportInterface):
    """
    Basic Exporter Module, based on the polars io interface.

    """

    instruction_name = "basic_export"

    def accepted_parameters(self) -> Parameters:
        """
        Read the parameters from the calculation.

        Returns
        -------
        Parameters
        """
        return parameters_of(_parameters)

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
