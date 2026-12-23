"""
Median filtering of time series.
"""

import numpy as np
from scipy import signal

from dsp_pipeline.instructions import register_instruction
from dsp_pipeline.instructions.parameters import OddCount
from dsp_pipeline.instructions.time_operations.time_series import ColumnTransform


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
        kernel_size: OddCount = 3,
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
