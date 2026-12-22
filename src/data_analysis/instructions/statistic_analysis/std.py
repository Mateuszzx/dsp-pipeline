"""
Standard deviation of time series.
"""

import numpy as np

from data_analysis.instructions import register_instruction
from data_analysis.instructions.statistic_analysis.statitstics_analysis import ColumnStatistic


@register_instruction
class Std(ColumnStatistic):
    """
    Compute the standard deviation.

    Parameters
    ----------
    ddof : int, optional
        Delta degrees of freedom; 1 gives the sample and 0 the population standard deviation.
        Default is 1.
    """

    instruction_name = "std"

    def _reduce(self, x: np.ndarray, *, ddof: int = 1) -> float:
        """
        Reduce one column.

        Parameters
        ----------
        x : np.ndarray
        ddof : int

        Returns
        -------
        float
        """
        if x.size <= ddof:
            raise ValueError(f"Standard deviation needs more than {ddof} samples, got {x.size}.")
        return float(np.std(x, ddof=ddof))
