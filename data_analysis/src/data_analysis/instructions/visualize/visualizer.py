"""
This module contains the IVisualizer interface for data visualization instructions.
"""

from abc import abstractmethod
from typing import Any

import matplotlib.pyplot as plt

from data_analysis.data import DataInterface
from data_analysis.instructions.instruction import Operation, InstructionType


class IVisualizer(Operation):
    """
    IVisualizer is an abstract base class for visualization operations in data analysis.
    It defines the structure and behavior that all visualization operations must implement.
    """

    instruction_type: InstructionType = InstructionType.VISUALIZATION

    def __init__(self):
        super().__init__()

    def execute(
        self,
        data: DataInterface,
        cols: list[str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> DataInterface:
        """Main visualization interface

        Parameters
        ----------
        data : DataInterface
            Data Interface object containing the data to be visualized.
        cols : list[str] | None
            List of columns to be visualized.
        params : dict[str | Any] | None
            Additional parameters for the visualization operation.

        Returns
        -------
        DataInterface
            The same DataInterface object.

        """
        self._visualize(data, cols, params)
        if params and params.get("show_results", False):
            plt.show()

        return data

    @abstractmethod
    def _visualize(
        self,
        data: DataInterface,
        cols: list[str] | None,
        params: dict[str, Any] | None,
    ) -> None:
        """
        Private method to be implemented by subclasses for specific visualization logic.

        Parameters
        ----------
        data : DataInterface
            Data Interface object containing the data to be visualized.
        cols : list[str] | None
            List of columns to be visualized.
        params : dict[str | Any] | None
            Additional parameters for the visualization operation.

        Returns
        -------
        None

        Raises
        ------
        NotImplementedError
            If a certain condition is met.

        """
        raise NotImplementedError("Subclasses must implement this method")
