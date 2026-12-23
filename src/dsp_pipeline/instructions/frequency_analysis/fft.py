"""
Amplitude and phase spectrum of time series.
"""

import numpy as np
import polars as pl
from scipy import signal

from dsp_pipeline.instructions import register_instruction
from dsp_pipeline.instructions._columnwise import ColumnAnalysis
from dsp_pipeline.instructions.frequency_analysis.frequency import FrequencyOperation
from dsp_pipeline.instructions.parameters import Window


@register_instruction
class FFT(ColumnAnalysis, FrequencyOperation):
    """
    Compute the one-sided spectrum as ``<column>_magnitude`` and ``<column>_phase`` (radians).

    The magnitude is scaled so that a sine of amplitude A gives a peak of height A.

    Parameters
    ----------
    window : str, optional
        Window applied before the transform, e.g. "hann". Default is "boxcar" (no window).
    """

    instruction_name = "fft"
    result_attribute = "frequency_data"
    result_keys = ["frequency"]

    def _analyze(
        self,
        x: np.ndarray,
        sample_rate: float,
        start: float = 0.0,
        *,
        window: Window = "boxcar",
    ) -> pl.DataFrame:
        """
        Analyze one column.

        Parameters
        ----------
        x : np.ndarray
        sample_rate : float
        start : float
        window : str

        Returns
        -------
        pl.DataFrame
        """
        weights = signal.get_window(window, x.size)
        spectrum = np.fft.rfft(x * weights)
        magnitude = np.abs(spectrum) / weights.sum()
        # Fold in the negative frequencies; DC and the Nyquist bin have no counterpart.
        magnitude[1 : (x.size + 1) // 2] *= 2
        return pl.DataFrame(
            {
                "frequency": np.fft.rfftfreq(x.size, 1 / sample_rate),
                "magnitude": magnitude,
                "phase": np.angle(spectrum),
            },
        )
