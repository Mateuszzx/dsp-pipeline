"""
Finite impulse response filtering of time series.
"""

from typing import Any

import numpy as np
from scipy import signal

from dsp_pipeline.instructions import register_instruction
from dsp_pipeline.instructions.parameters import Band, Count, Cutoff, Window, check_band
from dsp_pipeline.instructions.planning import SignalInfo, require_below_nyquist, require_size
from dsp_pipeline.instructions.time_operations.time_series import ColumnTransform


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

    @staticmethod
    def check_combination(params: dict[str, Any]) -> None:
        """
        Check the cutoff and the number of taps.

        Parameters
        ----------
        params : dict[str, Any]

        Raises
        ------
        ValueError
            If they do not fit together.
        """
        check_band(params)
        if params["btype"] in ("highpass", "bandstop") and params["numtaps"] % 2 == 0:
            raise ValueError(f"'numtaps' should be odd for btype '{params['btype']}'")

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
        require_below_nyquist("cutoff", params["cutoff"], info)
        if params["zero_phase"]:
            require_size(info, 3 * params["numtaps"] + 1, f"numtaps={params['numtaps']}")
        return super().check_signal(cols, params, info)

    def _transform(
        self,
        x: np.ndarray,
        *,
        sample_rate: float,
        cutoff: Cutoff,
        btype: Band = "lowpass",
        numtaps: Count = 101,
        window: Window = "hamming",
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
