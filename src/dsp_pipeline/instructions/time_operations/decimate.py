"""
Downsampling of time series by an integer factor.
"""

import math
from typing import Any, Literal

import numpy as np
from scipy import signal

from dsp_pipeline.instructions import register_instruction
from dsp_pipeline.instructions.parameters import Count
from dsp_pipeline.instructions.planning import SignalInfo, require_size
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

    def _new_rate_and_size(
        self,
        params: dict[str, Any],
        rate: float,
        size: int | None,
    ) -> tuple[float, int | None]:
        """
        Predict the sample rate and length after the operation.

        Parameters
        ----------
        params : dict[str, Any]
        rate : float
        size : int | None

        Returns
        -------
        tuple[float, int | None]
        """
        factor = params["factor"]
        if factor > 1 and params["ftype"] == "iir":
            require_size(SignalInfo(size=size), 28, "decimation")
        return rate / factor, None if size is None else math.ceil(size / factor)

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
