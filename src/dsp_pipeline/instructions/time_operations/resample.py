"""
Resampling of time series to a new sample rate.
"""

from fractions import Fraction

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
        ratio = Fraction(target_rate / sample_rate).limit_denominator(1000)
        if ratio <= 0:
            raise ValueError(f"Cannot resample from {sample_rate} Hz to {target_rate} Hz.")
        values = signal.resample_poly(x, ratio.numerator, ratio.denominator, padtype="line")
        return values, sample_rate * ratio.numerator / ratio.denominator
