"""
Downsampling of time series by an integer factor.
"""

from typing import Literal

import numpy as np
from scipy import signal

from dsp_pipeline.instructions import register_instruction
from dsp_pipeline.instructions.parameters import Count
from dsp_pipeline.instructions.time_operations.time_series import RateChange


@register_instruction
class Decimate(RateChange):
    """
    Downsample time series by an integer factor after an anti-aliasing filter.

    Parameters
    ----------
    factor : int
        Downsampling factor; use several steps for factors above 13.
    ftype : str, optional
        Anti-aliasing filter, "iir" or "fir". Default is "iir".
    """

    instruction_name = "decimate"

    def _change_rate(
        self,
        x: np.ndarray,
        sample_rate: float,
        *,
        factor: Count,
        ftype: Literal["iir", "fir"] = "iir",
    ) -> tuple[np.ndarray, float]:
        """
        Process one column.

        Parameters
        ----------
        x : np.ndarray
        sample_rate : float
        factor : int
        ftype : str

        Returns
        -------
        tuple[np.ndarray, float]
        """
        if factor < 1:
            raise ValueError(f"Decimation factor must be at least 1, got {factor}.")
        if factor == 1:
            return x, sample_rate
        return signal.decimate(x, factor, ftype=ftype, zero_phase=True), sample_rate / factor
