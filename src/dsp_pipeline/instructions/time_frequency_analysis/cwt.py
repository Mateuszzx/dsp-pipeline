"""
Continuous wavelet transform of time series.
"""

from typing import Any

import numpy as np
import polars as pl
import pywt

from dsp_pipeline.instructions import register_instruction
from dsp_pipeline.instructions._columnwise import ColumnAnalysis
from dsp_pipeline.instructions.parameters import ContinuousWavelet, Count, Positive
from dsp_pipeline.instructions.planning import SignalInfo
from dsp_pipeline.instructions.time_frequency_analysis.time_frequency import (
    TimeFrequencyOperation,
)


@register_instruction
class CWT(ColumnAnalysis, TimeFrequencyOperation):
    """
    Compute the magnitude of the continuous wavelet transform as ``<column>_cwt``.

    The result has one row per sample and frequency, so it is n_frequencies times longer than the
    signal; decimate long signals first.

    The values are not scaled to the amplitude of the signal, and grow towards low frequencies. Use
    them to see when a frequency occurs, not to compare how strong two frequencies are.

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

    def check_signal(
        self,
        cols: list[str] | None,
        params: dict[str, Any],
        info: SignalInfo,
    ) -> SignalInfo:
        """
        Check that the operation can work on a signal, before anything is processed.

        Parameters
        ----------
        cols : list[str] | None
        params : dict[str, Any]
        info : SignalInfo

        Returns
        -------
        SignalInfo
        """
        if info.sample_rate is not None:
            low, high = params["min_frequency"], params["max_frequency"]
            if low is not None or info.size is not None:
                self._frequency_range(low, high, info.sample_rate, info.size or 0)
            elif high is not None:
                self._frequency_range(high / 2, high, info.sample_rate, 0)
        return super().check_signal(cols, params, info)

    @staticmethod
    def _frequency_range(
        low: float | None,
        high: float | None,
        sample_rate: float,
        size: int,
    ) -> tuple[float, float]:
        """
        Fill in and check the frequency range.

        Parameters
        ----------
        low : float | None
        high : float | None
        sample_rate : float
        size : int
            Number of samples; only used if ``low`` is None.

        Returns
        -------
        tuple[float, float]

        Raises
        ------
        ValueError
            If the range is empty or exceeds half the sample rate.
        """
        low = 4 * sample_rate / size if low is None else low
        high = 0.4 * sample_rate if high is None else high
        if not 0 < low < high <= sample_rate / 2:
            raise ValueError(
                f"Invalid CWT frequency range {low:g} - {high:g} Hz at {sample_rate:g} Hz.",
            )
        return low, high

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
        low, high = self._frequency_range(min_frequency, max_frequency, sample_rate, x.size)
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
