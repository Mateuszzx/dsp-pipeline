"""
Infinite impulse response filtering of time series.
"""

from typing import Any, Literal

import numpy as np
from scipy import signal

from dsp_pipeline.instructions import register_instruction
from dsp_pipeline.instructions.parameters import Band, Count, Cutoff, Positive, check_band
from dsp_pipeline.instructions.planning import SignalInfo, require_below_nyquist, require_size
from dsp_pipeline.instructions.time_operations.time_series import ColumnTransform


@register_instruction
class IirFilter(ColumnTransform):
    """
    Filter a time series with an IIR filter in second order sections.

    Parameters
    ----------
    cutoff : float | list[float]
        Cutoff frequency in Hz, or two frequencies for bandpass and bandstop.
    btype : str, optional
        "lowpass", "highpass", "bandpass" or "bandstop". Default is "lowpass".
    order : int, optional
        Filter order. Default is 4.
    ftype : str, optional
        "butter", "cheby1", "cheby2", "ellip" or "bessel". Default is "butter".
    rp : float | None, optional
        Passband ripple in dB, required for "cheby1" and "ellip".
    rs : float | None, optional
        Stopband attenuation in dB, required for "cheby2" and "ellip".
    zero_phase : bool, optional
        Filter forwards and backwards, which removes the delay but applies the attenuation twice
        (-6 dB at a Butterworth cutoff). Set to False for a causal filter. Default is True.
    """

    instruction_name = "iir_filter"
    needs_sample_rate = True

    @staticmethod
    def check_combination(params: dict[str, Any]) -> None:
        """
        Check the cutoff, and the ripple that some filters need.

        Parameters
        ----------
        params : dict[str, Any]

        Raises
        ------
        ValueError
            If they do not fit together.
        """
        check_band(params)
        needed = {"cheby1": ["rp"], "cheby2": ["rs"], "ellip": ["rp", "rs"]}
        for name in needed.get(params["ftype"], []):
            if params[name] is None:
                raise ValueError(f"ftype '{params['ftype']}' also needs '{name}'")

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
        if params["zero_phase"] and info.sample_rate is not None:
            names = ("cutoff", "btype", "order", "ftype", "rp", "rs")
            sos = self._design(info.sample_rate, **{name: params[name] for name in names})
            # The signal is extended at both ends by this many samples, see scipy sosfiltfilt.
            zeros = min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum())
            require_size(info, 3 * (2 * len(sos) + 1 - int(zeros)) + 1, "this filter")
        return super().check_signal(cols, params, info)

    @staticmethod
    def _design(sample_rate: float, cutoff: float | list[float], **options: Any) -> np.ndarray:
        """
        Calculate the filter.

        Parameters
        ----------
        sample_rate : float
        cutoff : float | list[float]
        options : Any
            Other arguments of ``scipy.signal.iirfilter``, with ``order`` for ``N``.

        Returns
        -------
        np.ndarray
            Second order sections.
        """
        order = options.pop("order")
        return signal.iirfilter(order, cutoff, fs=sample_rate, output="sos", **options)

    def _transform(
        self,
        x: np.ndarray,
        *,
        sample_rate: float,
        cutoff: Cutoff,
        btype: Band = "lowpass",
        order: Count = 4,
        ftype: Literal["butter", "cheby1", "cheby2", "ellip", "bessel"] = "butter",
        rp: Positive | None = None,
        rs: Positive | None = None,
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
        order : int
        ftype : str
        rp : float | None
        rs : float | None
        zero_phase : bool

        Returns
        -------
        np.ndarray
        """
        sos = self._design(
            sample_rate,
            cutoff,
            order=order,
            btype=btype,
            ftype=ftype,
            rp=rp,
            rs=rs,
        )
        if zero_phase:
            return signal.sosfiltfilt(sos, x)
        return np.asarray(signal.sosfilt(sos, x))
