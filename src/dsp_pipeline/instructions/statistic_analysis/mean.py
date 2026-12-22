"""
Mean value of time series.
"""

import numpy as np

from dsp_pipeline.instructions import register_instruction
from dsp_pipeline.instructions.statistic_analysis.statistics_operation import ColumnStatistic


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
