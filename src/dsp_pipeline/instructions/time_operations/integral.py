"""
Numerical integration of time series.
"""

import numpy as np
from scipy.integrate import cumulative_trapezoid

from data_analysis.instructions import register_instruction
from data_analysis.instructions.time_operations.time_series import ColumnTransform


@register_instruction
class Integral(ColumnTransform):
    """
    Integrate a time series cumulatively with the trapezoidal rule.

    Parameters
    ----------
    initial : float, optional
        Value of the integral at the first sample. Default is 0.
    """

    instruction_name = "integral"
    needs_sample_rate = True

    def _transform(
        self,
        x: np.ndarray,
        *,
        sample_rate: float,
        initial: float = 0.0,
    ) -> np.ndarray:
        """
        Process one column.

        Parameters
        ----------
        x : np.ndarray
        sample_rate : float
        initial : float

        Returns
        -------
        np.ndarray
        """
        return initial + cumulative_trapezoid(x, dx=1 / sample_rate, initial=0)
