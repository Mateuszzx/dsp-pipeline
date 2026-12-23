"""
Discrete wavelet transform of time series.
"""

import numpy as np
import polars as pl
import pywt

from dsp_pipeline.instructions import register_instruction
from dsp_pipeline.instructions._columnwise import ColumnAnalysis
from dsp_pipeline.instructions.parameters import CountOrZero, DiscreteWavelet
from dsp_pipeline.instructions.time_frequency_analysis.time_frequency import (
    TimeFrequencyOperation,
)


@register_instruction
class DWT(ColumnAnalysis, TimeFrequencyOperation):
    """
    Compute the multilevel discrete wavelet transform as ``<column>_dwt``.

    Each detail level is stored under the centre frequency of its wavelet, and the remaining
    approximation under frequency 0. Coefficient times are nominal: start + index * 2**level /
    sample_rate.

    Parameters
    ----------
    wavelet : str, optional
        Discrete wavelet from PyWavelets. Default is "db4".
    level : int | None, optional
        Number of levels. Default is the highest useful level for the signal length.
    """

    instruction_name = "dwt"
    result_attribute = "time_frequency_data"
    result_keys = ["time", "frequency"]

    def _analyze(
        self,
        x: np.ndarray,
        sample_rate: float,
        start: float = 0.0,
        *,
        wavelet: DiscreteWavelet = "db4",
        level: CountOrZero | None = None,
    ) -> pl.DataFrame:
        """
        Analyze one column.

        Parameters
        ----------
        x : np.ndarray
        sample_rate : float
        start : float
        wavelet : str
        level : int | None

        Returns
        -------
        pl.DataFrame
        """
        # Periodization yields ceil(n / 2) coefficients per level, which keeps times on a grid.
        approximation, *details = pywt.wavedec(x, wavelet, mode="periodization", level=level)
        levels = range(len(details), 0, -1)
        bands = [(0.0, len(details), approximation)]
        for number, detail in zip(levels, details, strict=True):
            centre = pywt.scale2frequency(wavelet, 2**number) * sample_rate
            bands.append((centre, number, detail))
        return pl.concat(
            pl.DataFrame(
                {
                    "time": start + np.arange(values.size) * 2**number / sample_rate,
                    "frequency": np.full(values.size, centre),
                    "dwt": values,
                },
            )
            for centre, number, values in bands
        ).sort("time", "frequency")
