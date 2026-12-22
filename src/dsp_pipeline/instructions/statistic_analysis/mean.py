"""
Mean value of time series.
"""

import numpy as np

from data_analysis.instructions import register_instruction
from data_analysis.instructions.statistic_analysis.statitstics_analysis import ColumnStatistic


@register_instruction
class Mean(ColumnStatistic):
    """
    Compute the arithmetic mean.
    """

    instruction_name = "mean"

    def _reduce(self, x: np.ndarray) -> float:
        """
        Reduce one column.

        Parameters
        ----------
        x : np.ndarray

        Returns
        -------
        float
        """
        return float(np.mean(x))
