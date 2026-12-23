"""
Hilbert transform of time series.
"""

from typing import Literal

import numpy as np
from scipy import signal

from dsp_pipeline.instructions import register_instruction
from dsp_pipeline.instructions.time_operations.time_series import ColumnTransform


@register_instruction
class Hilbert(ColumnTransform):
    """
    Compute a property of the analytic signal obtained with the Hilbert transform.

    Parameters
    ----------
    output : str, optional
        "envelope", "phase" (unwrapped, in radians) or "frequency" (instantaneous, in Hz).
        Default is "envelope".
    """

    instruction_name = "hilbert"
    needs_sample_rate = True

    def _transform(
        self,
        x: np.ndarray,
        *,
        sample_rate: float,
        output: Literal["envelope", "phase", "frequency"] = "envelope",
    ) -> np.ndarray:
        """
        Process one column.

        Parameters
        ----------
        x : np.ndarray
        sample_rate : float
        output : str

        Returns
        -------
        np.ndarray
        """
        analytic = signal.hilbert(x)
        if output == "envelope":
            return np.abs(analytic)
        phase = np.unwrap(np.angle(analytic))
        if output == "phase":
            return phase
        if output == "frequency":
            return np.gradient(phase, 1 / sample_rate) / (2 * np.pi)
        raise ValueError(f"Unknown Hilbert output '{output}'.")
