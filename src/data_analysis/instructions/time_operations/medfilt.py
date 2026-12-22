"""
Median filtering of time series.
"""

import numpy as np
from scipy import signal

from data_analysis.instructions import register_instruction
from data_analysis.instructions.time_operations.time_series import ColumnTransform


@register_instruction
class MedianFilter(ColumnTransform):
    """
    Filter a time series with a running median. The signal is padded with zeros at the edges.

    Parameters
    ----------
    kernel_size : int, optional
        Window length in samples, must be odd. Default is 3.
    """

    instruction_name = "medfilt"

    def _transform(
        self,
        x: np.ndarray,
        *,
        kernel_size: int = 3,
    ) -> np.ndarray:
        """
        Process one column.

        Parameters
        ----------
        x : np.ndarray
        kernel_size : int

        Returns
        -------
        np.ndarray
        """
        return signal.medfilt(x, kernel_size)
