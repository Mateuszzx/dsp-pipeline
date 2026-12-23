"""
Savitzky-Golay smoothing of time series.
"""

from typing import Any

import numpy as np
from scipy import signal

from dsp_pipeline.instructions import register_instruction
from dsp_pipeline.instructions.parameters import Count, CountOrZero
from dsp_pipeline.instructions.time_operations.time_series import ColumnTransform


@register_instruction
class SavgolFilter(ColumnTransform):
    """
    Smooth a time series with a Savitzky-Golay filter.

    Parameters
    ----------
    window_length : int, optional
        Window length in samples. Default is 11.
    polyorder : int, optional
        Order of the fitted polynomial, less than window_length. Default is 3.
    """

    instruction_name = "savgol_filter"

    @staticmethod
    def check_combination(params: dict[str, Any]) -> None:
        """
        Check that the polynomial fits in the window.

        Parameters
        ----------
        params : dict[str, Any]

        Raises
        ------
        ValueError
            If they do not fit together.
        """
        if params["polyorder"] >= params["window_length"]:
            raise ValueError("'polyorder' should be less than 'window_length'")

    def _transform(
        self,
        x: np.ndarray,
        *,
        window_length: Count = 11,
        polyorder: CountOrZero = 3,
    ) -> np.ndarray:
        """
        Process one column.

        Parameters
        ----------
        x : np.ndarray
        window_length : int
        polyorder : int

        Returns
        -------
        np.ndarray
        """
        return signal.savgol_filter(x, window_length, polyorder)
