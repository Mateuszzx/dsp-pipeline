"""
Continuous wavelet transform of time series.
"""

import numpy as np
import polars as pl
import pywt

from dsp_pipeline.instructions import register_instruction
from dsp_pipeline.instructions._columnwise import ColumnAnalysis
from dsp_pipeline.instructions.parameters import ContinuousWavelet, Count, Positive
from dsp_pipeline.instructions.time_frequency_analysis.time_frequency import (
    TimeFrequencyOperation,
)


@register_instruction
class CWT(ColumnAnalysis, TimeFrequencyOperation):
    """
    Compute the magnitude of the continuous wavelet transform as ``<column>_cwt``.

    The result has one row per sample and frequency, so it is n_frequencies times longer than the
    signal; decimate long signals first.

    Parameters
    ----------
    wavelet : str, optional
        Continuous wavelet from PyWavelets. Default is "cmor1.5-1.0" (complex Morlet).
    min_frequency : float | None, optional
        Lowest frequency in Hz. Default is four periods per signal length.
    max_frequency : float | None, optional
        Highest frequency in Hz. Default is 0.4 times the sample rate.
    n_frequencies : int, optional
        Number of logarithmically spaced frequencies. Default is 64.
    """

    instruction_name = "cwt"
    result_attribute = "time_frequency_data"
    result_keys = ["time", "frequency"]

    def _analyze(
        self,
        x: np.ndarray,
        sample_rate: float,
        start: float = 0.0,
        *,
        wavelet: ContinuousWavelet = "cmor1.5-1.0",
        min_frequency: Positive | None = None,
        max_frequency: Positive | None = None,
        n_frequencies: Count = 64,
    ) -> pl.DataFrame:
        """
        Analyze one column.

        Parameters
        ----------
        x : np.ndarray
        sample_rate : float
        start : float
        wavelet : str
        min_frequency : float | None
        max_frequency : float | None
        n_frequencies : int

        Returns
        -------
        pl.DataFrame
        """
        low = 4 * sample_rate / x.size if min_frequency is None else min_frequency
        high = 0.4 * sample_rate if max_frequency is None else max_frequency
        if not 0 < low < high <= sample_rate / 2:
            raise ValueError(f"Invalid CWT frequency range {low} - {high} Hz at {sample_rate} Hz.")
        frequency = np.geomspace(low, high, n_frequencies)
        scales = pywt.frequency2scale(wavelet, frequency / sample_rate)
        coefficients, _ = pywt.cwt(x, scales, wavelet, method="fft")
        return pl.DataFrame(
            {
                "time": np.repeat(start + np.arange(x.size) / sample_rate, n_frequencies),
                "frequency": np.tile(frequency, x.size),
                "cwt": np.abs(coefficients).T.ravel(),
            },
        )
