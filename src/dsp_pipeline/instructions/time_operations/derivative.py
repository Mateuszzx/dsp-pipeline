"""
Numerical differentiation of time series.
"""

import numpy as np

from dsp_pipeline.instructions import register_instruction
from dsp_pipeline.instructions.parameters import Count
from dsp_pipeline.instructions.time_operations.time_series import ColumnTransform


@register_instruction
class Derivative(ColumnTransform):
    """
    Differentiate a time series with second order central differences.

    Parameters
    ----------
    order : int, optional
        How many times to differentiate. Default is 1.
    """

    instruction_name = "derivative"
    needs_sample_rate = True

    def _transform(
        self,
        x: np.ndarray,
        *,
        sample_rate: float,
        order: Count = 1,
    ) -> np.ndarray:
        """
        Process one column.

        Parameters
        ----------
        x : np.ndarray
        sample_rate : float
        order : int

        Returns
        -------
        np.ndarray
        """
        if order < 1:
            raise ValueError(f"Derivative order must be at least 1, got {order}.")
        for _ in range(order):
            x = np.gradient(x, 1 / sample_rate)
        return x
