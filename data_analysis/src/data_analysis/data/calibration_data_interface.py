"""
Interface for handling calibration data.
"""

from typing import Any

from data_analysis.data import DataInterface


class CalibrationDataInterface(DataInterface):
    """Interface for calibration data handling."""

    def __init__(
        self,
        id: str,
        metadata: dict[str, Any],
    ) -> None:
        """
        Initialization of Calibration Data Interface

        Parameters
        ----------
        id : str
            The ID of the calibration data.
        metadata : dict[str, Any]
            The metadata associated with the calibration data.
        """
        super().__init__(id=id, metadata=metadata, calibration_data=True)
