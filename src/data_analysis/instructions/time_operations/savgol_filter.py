"""
Savitzky-Golay smoothing of time series.
"""

import numpy as np
from scipy import signal

from data_analysis.instructions import register_instruction
from data_analysis.instructions.time_operations.time_series import ColumnTransform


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

    def _transform(
        self,
        x: np.ndarray,
        *,
        window_length: int = 11,
        polyorder: int = 3,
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
