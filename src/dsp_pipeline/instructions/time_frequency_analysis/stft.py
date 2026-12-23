"""
Short-time Fourier transform of time series.
"""

import numpy as np
import polars as pl
from scipy import signal

from dsp_pipeline.instructions import register_instruction
from dsp_pipeline.instructions._columnwise import ColumnAnalysis
from dsp_pipeline.instructions.parameters import Count, CountOrZero, Window, check_segments
from dsp_pipeline.instructions.time_frequency_analysis.time_frequency import (
    TimeFrequencyOperation,
)


@register_instruction
class STFT(ColumnAnalysis, TimeFrequencyOperation):
    """
    Compute the magnitude of the short-time Fourier transform as ``<column>_stft``.

    The result has one row per time and frequency.

    Parameters
    ----------
    window : str, optional
        Window applied to each segment. Default is "hann".
    nperseg : int, optional
        Segment length in samples, limited to the signal length. Default is 256.
    noverlap : int | None, optional
        Overlap in samples. Default is half a segment.
    """

    instruction_name = "stft"
    result_attribute = "time_frequency_data"
    result_keys = ["time", "frequency"]
    check_combination = staticmethod(check_segments)

    def _analyze(
        self,
        x: np.ndarray,
        sample_rate: float,
        start: float = 0.0,
        *,
        window: Window = "hann",
        nperseg: Count = 256,
        noverlap: CountOrZero | None = None,
    ) -> pl.DataFrame:
        """
        Analyze one column.

        Parameters
        ----------
        x : np.ndarray
        sample_rate : float
        start : float
        window : str
        nperseg : int
        noverlap : int | None

        Returns
        -------
        pl.DataFrame
        """
        frequency, time, coefficients = signal.stft(
            x,
            fs=sample_rate,
            window=window,
            nperseg=min(nperseg, x.size),
            noverlap=noverlap,
        )
        return pl.DataFrame(
            {
                "time": start + np.repeat(time, frequency.size),
                "frequency": np.tile(frequency, time.size),
                "stft": np.abs(coefficients).T.ravel(),
            },
        )
