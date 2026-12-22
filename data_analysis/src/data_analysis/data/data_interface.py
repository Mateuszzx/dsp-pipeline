"""
Base class for data interfaces in the Data Analysis framework.

This class provides a common structure for handling different types of data
within the analysis pipeline.

"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

import polars as pl


class DataInterface:
    def __init__(
        self,
        id: str,
        metadata: dict[str, Any],
        data: pl.DataFrame | None = None,
        calibration_data: bool = False,
    ) -> None:
        """
        Foundation class for data handling in Data Analysis.

        Parameters
        ----------
        id : str
        metadata : dict[str | Any]
            metadata : dict[str, Any]
            metadata associated with the data
        data : pl.DataFrame | None, optional
            default: None
        calibration_data : bool, optional
            default: False

        Returns
        -------
        None

        """

        super().__init__()

        # Project metadata
        self.metadata: dict[str, Any] = metadata
        self.id: str = id
        self.calibration_data: bool = calibration_data

        # DataFrames for storing different types of data
        self.time_data: pl.DataFrame | None = data
        self.frequency_data: pl.DataFrame | None = None
        self.time_frequency_data: pl.DataFrame | None = None
        self.statistics_data: pl.DataFrame | None = None

  
    ######################## Setters and Getters ########################

    @property
    def time_data(self) -> pl.DataFrame:
        """
        Time domain data.

        Returns
        -------
        pl.DataFrame

        """
        return self._time_data

    @time_data.setter
    def time_data(self, value: pl.DataFrame) -> None:
        """
        Sets the time domain data.

        Parameters
        ----------
        value : pl.DataFrame

        Returns
        -------
        None

        """
        self._time_data = value

    @property
    def frequency_data(self) -> pl.DataFrame | None:
        """
        Frequency domain data.

        Returns
        -------
        pl.DataFrame | None

        """
        return self._frequency_data

    @frequency_data.setter
    def frequency_data(self, value: pl.DataFrame | None) -> None:
        """
        Sets the frequency domain data.

        Parameters
        ----------
        value : pl.DataFrame | None

        Returns
        -------
        None

        """
        self._frequency_data = value

    @property
    def time_frequency_data(self) -> pl.DataFrame | None:
        """
        Time-Frequency domain data.

        Returns
        -------
        pl.DataFrame | None

        """
        return self._time_frequency_data

    @time_frequency_data.setter
    def time_frequency_data(self, value: pl.DataFrame | None) -> None:
        """
        Sets the time-Frequency domain data.

        Parameters
        ----------
        value : pl.DataFrame | None

        Returns
        -------
        None

        """
        self._time_frequency_data = value

    @property
    def statistics_data(self) -> pl.DataFrame | None:
        """
        Statistics data associated with the data interface.

        Returns
        -------
        pl.DataFrame | None

        """
        return self._statistics_data

    @statistics_data.setter
    def statistics_data(self, value: pl.DataFrame | None) -> None:
        """
        Sets the statistics data associated with the data interface.

        Parameters
        ----------
        value : pl.DataFrame | None

        Returns
        -------
        None

        """
        self._statistics_data = value

    @property
    def metadata(self) -> dict[str, Any]:
        """
        Metadata associated with the data.

        Returns
        -------
        dict[str | Any]

        """
        return self._metadata

    @metadata.setter
    def metadata(self, value: dict[str, Any]) -> None:
        """
        Sets the metadata associated with the data.

        Parameters
        ----------
        value : dict[str | Any]

        Returns
        -------
        None

        """
        self._metadata = value
