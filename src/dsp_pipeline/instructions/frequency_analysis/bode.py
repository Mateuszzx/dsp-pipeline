"""
Frequency response estimation from measured input and output signals.
"""

from typing import Any

import numpy as np
import polars as pl
from scipy import signal

from dsp_pipeline.data import DataInterface
from dsp_pipeline.instructions import register_instruction
from dsp_pipeline.instructions._columnwise import (
    SAMPLE_RATE_KEY,
    check_columns,
    column_values,
    merge_results,
    resolve_sample_rate,
)
from dsp_pipeline.instructions.frequency_analysis.frequency import FrequencyOperation
from dsp_pipeline.instructions.parameters import (
    SAMPLE_RATE_OPTION,
    Count,
    CountOrZero,
    Parameters,
    Window,
    check_segments,
    parameters_of,
)
from dsp_pipeline.instructions.planning import SignalInfo, require_columns, require_size


@register_instruction
class Bode(FrequencyOperation):
    """
    Estimate the frequency response between an input column and one or more output columns.

    The first column is the input, all others are outputs. For each output the H1 estimate is
    stored in the frequency data as ``<output>_gain_db``, ``<output>_phase_deg`` and
    ``<output>_coherence``. Values are only meaningful where the coherence is close to 1.

    Parameters
    ----------
    window : str, optional
        Window applied to each segment. Default is "hann".
    nperseg : int, optional
        Segment length in samples. The signal must hold more than one segment, otherwise the
        coherence is always 1. Default is 256.
    noverlap : int | None, optional
        Overlap in samples. Default is half a segment.
    """

    instruction_name = "bode"
    needs_sample_rate = True
    check_combination = staticmethod(check_segments)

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
        if len(require_columns(cols, info)) < 2:
            raise ValueError("Bode needs an input column and at least one output column.")
        require_size(info, params["nperseg"] + 1, f"nperseg={params['nperseg']}")
        return info

    def accepted_parameters(self) -> Parameters:
        """
        Read the parameters from the calculation.

        Returns
        -------
        Parameters
        """
        return parameters_of(self._response, skip=3) | SAMPLE_RATE_OPTION

    def execute(
        self,
        data: DataInterface,
        cols: list[str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> DataInterface:
        """
        Estimate the frequency response and store it in the frequency data.

        Parameters
        ----------
        data : DataInterface
        cols : list[str] | None
            Input column followed by the output columns.
        params : dict[str, Any] | None
            Parameters of the operation, plus an optional ``sample_rate`` in Hz.

        Returns
        -------
        DataInterface

        Raises
        ------
        ValueError
            If fewer than two columns are given.
        """
        source, *outputs = check_columns(data, cols)
        if not outputs:
            raise ValueError("Bode needs an input column and at least one output column.")
        options = dict(params or {})
        rate = resolve_sample_rate(data, options.pop(SAMPLE_RATE_KEY, None))
        x = column_values(data, source)

        result = data.frequency_data
        for col in outputs:
            table = self._response(x, column_values(data, col), rate, **options)
            table = table.rename({c: f"{col}_{c}" for c in table.columns if c != "frequency"})
            result = merge_results(result, table, ["frequency"])
        data.frequency_data = result
        return data

    def _response(
        self,
        x: np.ndarray,
        y: np.ndarray,
        sample_rate: float,
        *,
        window: Window = "hann",
        nperseg: Count = 256,
        noverlap: CountOrZero | None = None,
    ) -> pl.DataFrame:
        """
        Estimate the response of one output.

        Parameters
        ----------
        x : np.ndarray
        y : np.ndarray
        sample_rate : float
        window : str
        nperseg : int
        noverlap : int | None

        Returns
        -------
        pl.DataFrame

        Raises
        ------
        ValueError
            If the signal is not longer than one segment.
        """
        if x.size <= nperseg:
            raise ValueError(f"Bode needs more than nperseg={nperseg} samples, got {x.size}.")
        options = {"fs": sample_rate, "window": window, "nperseg": nperseg, "noverlap": noverlap}
        frequency, pxx = signal.welch(x, **options)
        _, pyy = signal.welch(y, **options)
        _, pxy = signal.csd(x, y, **options)
        # Bins without input or output power become NaN or infinite rather than an error.
        with np.errstate(divide="ignore", invalid="ignore"):
            response = pxy / pxx
            return pl.DataFrame(
                {
                    "frequency": frequency,
                    "gain_db": 20 * np.log10(np.abs(response)),
                    "phase_deg": np.angle(response, deg=True),
                    "coherence": np.abs(pxy) ** 2 / (pxx * pyy),
                },
            )
