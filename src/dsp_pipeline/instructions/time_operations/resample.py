"""
Resampling of time series to a new sample rate.
"""

import math
from fractions import Fraction
from typing import Any

import numpy as np
from scipy import signal

from dsp_pipeline.instructions import register_instruction
from dsp_pipeline.instructions.parameters import Positive
from dsp_pipeline.instructions.time_operations.time_series import RateChange


@register_instruction
class Resample(RateChange):
    """
    Resample time series to a new rate with a polyphase anti-aliasing filter.

    Parameters
    ----------
    target_rate : float
        New sample rate in Hz. The ratio to the current rate is approximated by a fraction with a
        denominator up to 1000; the exact resulting rate is stored in the metadata.
    """

    instruction_name = "resample"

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
        ratio = self._ratio(rate, params["target_rate"])
        return float(rate * ratio), None if size is None else math.ceil(size * ratio)

    @staticmethod
    def _ratio(sample_rate: float, target_rate: float) -> Fraction:
        """
        Approximate the ratio of the sample rates.

        Parameters
        ----------
        sample_rate : float
        target_rate : float

        Returns
        -------
        Fraction

        Raises
        ------
        ValueError
            If the new rate is too low.
        """
        ratio = Fraction(target_rate / sample_rate).limit_denominator(1000)
        if ratio <= 0:
            raise ValueError(f"Cannot resample from {sample_rate} Hz to {target_rate} Hz.")
        return ratio

    def _change_rate(
        self,
        x: np.ndarray,
        sample_rate: float,
        *,
        target_rate: Positive,
    ) -> tuple[np.ndarray, float]:
        """
        Process one column.

        Parameters
        ----------
        x : np.ndarray
        sample_rate : float
        target_rate : float

        Returns
        -------
        tuple[np.ndarray, float]
        """
        ratio = self._ratio(sample_rate, target_rate)
        values = signal.resample_poly(x, ratio.numerator, ratio.denominator, padtype="line")
        return values, sample_rate * ratio.numerator / ratio.denominator
