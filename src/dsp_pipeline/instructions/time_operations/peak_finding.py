"""
Peak detection in time series.
"""

import numpy as np
from scipy import signal

from data_analysis.instructions import register_instruction
from data_analysis.instructions.time_operations.time_series import ColumnTransform


@register_instruction
class PeakFinding(ColumnTransform):
    """
    Mark the local maxima of a time series in a boolean column named ``<column>_peak``.

    Parameters
    ----------
    height : float | None, optional
        Minimum height of a peak.
    threshold : float | None, optional
        Minimum vertical distance to the neighbouring samples.
    distance : float | None, optional
        Minimum distance between peaks in samples.
    prominence : float | None, optional
        Minimum prominence of a peak.
    width : float | None, optional
        Minimum width of a peak in samples.
    """

    instruction_name = "peak_finding"
    default_suffix = "_peak"

    def _transform(
        self,
        x: np.ndarray,
        *,
        height: float | None = None,
        threshold: float | None = None,
        distance: float | None = None,
        prominence: float | None = None,
        width: float | None = None,
    ) -> np.ndarray:
        """
        Process one column.

        Parameters
        ----------
        x : np.ndarray
        height : float | None
        threshold : float | None
        distance : float | None
        prominence : float | None
        width : float | None

        Returns
        -------
        np.ndarray
        """
        peaks, _ = signal.find_peaks(
            x,
            height=height,
            threshold=threshold,
            distance=distance,
            prominence=prominence,
            width=width,
        )
        mask = np.zeros(x.size, dtype=bool)
        mask[peaks] = True
        return mask
