"""
Convolution of time series with a kernel.
"""

import numpy as np
from scipy import signal

from dsp_pipeline.instructions import register_instruction
from dsp_pipeline.instructions.parameters import Numbers
from dsp_pipeline.instructions.time_operations.time_series import ColumnTransform


@register_instruction
class Convolve(ColumnTransform):
    """
    Convolve a time series with a kernel, keeping the length of the signal.

    Parameters
    ----------
    kernel : list[float]
        Kernel coefficients.
    normalize : bool, optional
        Divide the kernel by its sum, e.g. for a moving average. Default is False.
    """

    instruction_name = "convolve"

    def _transform(
        self,
        x: np.ndarray,
        *,
        kernel: Numbers,
        normalize: bool = False,
    ) -> np.ndarray:
        """
        Process one column.

        Parameters
        ----------
        x : np.ndarray
        kernel : list[float]
        normalize : bool

        Returns
        -------
        np.ndarray
        """
        weights = np.asarray(kernel, dtype=float)
        if normalize:
            total = weights.sum()
            if np.isclose(total, 0):
                raise ValueError("A kernel that sums to zero cannot be normalized.")
            weights = weights / total
        return signal.convolve(x, weights, mode="same")
