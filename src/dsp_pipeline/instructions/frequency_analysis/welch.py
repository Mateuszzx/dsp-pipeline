"""
Power spectral density of time series.
"""

import numpy as np
import polars as pl
from scipy import signal

from dsp_pipeline.instructions import register_instruction
from dsp_pipeline.instructions._columnwise import ColumnAnalysis
from dsp_pipeline.instructions.frequency_analysis.frequency import FrequencyOperation
from dsp_pipeline.instructions.parameters import Count, CountOrZero, Window, check_segments


@register_instruction
class Welch(ColumnAnalysis, FrequencyOperation):
    """
    Estimate the power spectral density with Welch's method as ``<column>_psd`` (unit²/Hz).

    Parameters
    ----------
    window : str, optional
        Window applied to each segment. Default is "hann".
    nperseg : int, optional
        Segment length in samples, limited to the signal length. Default is 256.
    noverlap : int | None, optional
        Overlap in samples. Default is half a segment.
    """

    instruction_name = "welch"
    result_attribute = "frequency_data"
    result_keys = ["frequency"]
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
        frequency, psd = signal.welch(
            x,
            fs=sample_rate,
            window=window,
            nperseg=min(nperseg, x.size),
            noverlap=noverlap,
        )
        return pl.DataFrame({"frequency": frequency, "psd": psd})
