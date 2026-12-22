"""
Finite impulse response filtering of time series.
"""

import numpy as np
from scipy import signal

from data_analysis.instructions import register_instruction
from data_analysis.instructions.time_operations.time_series import ColumnTransform


@register_instruction
class FirFilter(ColumnTransform):
    """
    Filter a time series with a windowed FIR filter.

    Parameters
    ----------
    cutoff : float | list[float]
        Cutoff frequency in Hz, or two frequencies for bandpass and bandstop.
    btype : str, optional
        "lowpass", "highpass", "bandpass" or "bandstop". Default is "lowpass".
    numtaps : int, optional
        Filter length; must be odd for highpass and bandstop. Default is 101.
    window : str, optional
        Window used for the design. Default is "hamming".
    zero_phase : bool, optional
        Filter forwards and backwards, which removes the delay but applies the attenuation twice.
        Set to False for a causal filter. Default is True.
    """

    instruction_name = "fir_filter"
    needs_sample_rate = True

    def _transform(
        self,
        x: np.ndarray,
        *,
        sample_rate: float,
        cutoff: float | list[float],
        btype: str = "lowpass",
        numtaps: int = 101,
        window: str = "hamming",
        zero_phase: bool = True,
    ) -> np.ndarray:
        """
        Process one column.

        Parameters
        ----------
        x : np.ndarray
        sample_rate : float
        cutoff : float | list[float]
        btype : str
        numtaps : int
        window : str
        zero_phase : bool

        Returns
        -------
        np.ndarray
        """
        taps = signal.firwin(numtaps, cutoff, window=window, pass_zero=btype, fs=sample_rate)
        if zero_phase:
            return signal.filtfilt(taps, 1.0, x)
        return signal.lfilter(taps, 1.0, x)
