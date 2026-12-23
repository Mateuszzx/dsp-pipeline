"""
Filling of missing samples in time series.
"""

from typing import Any, Literal

import numpy as np

from dsp_pipeline.data import DataInterface
from dsp_pipeline.instructions import register_instruction
from dsp_pipeline.instructions._columnwise import check_columns, column_values
from dsp_pipeline.instructions.parameters import Count
from dsp_pipeline.instructions.time_operations.time_series import ColumnTransform
from dsp_pipeline.logger import LibraryLogger

log = LibraryLogger()
tag = __name__


@register_instruction
class FillGaps(ColumnTransform):
    """
    Replace missing samples (null, NaN or infinite values), which other operations reject.

    Filled values are estimates, so a warning is logged. How many there are in each column is stored
    in ``metadata["filled_samples"]``.

    Parameters
    ----------
    method : str, optional
        "linear" draws a straight line between the samples around the gap; at the start and end of
        the signal the nearest sample is repeated. "zero" inserts zeros. "previous" repeats the
        last sample before the gap. "median" inserts the median of the whole signal. "neighbors"
        inserts the mean of the nearest samples in time, where closer ones count more.
        Default is "linear".
    max_gap : int | None, optional
        Longest gap to fill, in samples. A longer one is an error, because an estimate would be
        unreliable. None fills gaps of any length. Default is 10.
    neighbors : int, optional
        Number of samples used by "neighbors", from both sides together. Default is 4.
    """

    instruction_name = "fill_gaps"
    accepts_gaps = True

    def execute(
        self,
        data: DataInterface,
        cols: list[str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> DataInterface:
        """
        Fill the gaps in the columns, and store how many samples were filled.

        Parameters
        ----------
        data : DataInterface
        cols : list[str] | None
        params : dict[str, Any] | None

        Returns
        -------
        DataInterface
        """
        missing = {
            col: int((~np.isfinite(column_values(data, col, gaps=True))).sum())
            for col in check_columns(data, cols)
        }
        data = super().execute(data, cols, params)
        if any(missing.values()):
            method = (params or {}).get("method", "linear")
            counts = ", ".join(f"{count} in '{col}'" for col, count in missing.items() if count)
            log.warning(tag, f"'{data.id}': missing values were filled ({method}): {counts}")
        earlier = (data.metadata or {}).get("filled_samples", {})
        # A new dict, because loaders may share one metadata dict between data sets.
        data.metadata = {
            **(data.metadata or {}),
            "filled_samples": missing
            | {col: count + missing.get(col, 0) for col, count in earlier.items()},
        }
        return data

    def _transform(
        self,
        x: np.ndarray,
        *,
        method: Literal["linear", "zero", "previous", "median", "neighbors"] = "linear",
        max_gap: Count | None = 10,
        neighbors: Count = 4,
    ) -> np.ndarray:
        """
        Process one column.

        Parameters
        ----------
        x : np.ndarray
        method : str
        max_gap : int | None
        neighbors : int

        Returns
        -------
        np.ndarray

        Raises
        ------
        ValueError
            If there are no valid samples, a gap is too long, or "previous" has no earlier sample.
        """
        missing = ~np.isfinite(x)
        if not missing.any():
            return x
        gaps, known = np.flatnonzero(missing), np.flatnonzero(~missing)
        if known.size == 0:
            raise ValueError("There are only missing values, so the gaps cannot be filled.")

        edges = np.diff(missing.astype(int), prepend=0, append=0)
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        longest = np.argmax(ends - starts)
        length = ends[longest] - starts[longest]
        if max_gap is not None and length > max_gap:
            raise ValueError(
                f"The gap of {length} samples at row {starts[longest]} is longer than "
                f"max_gap={max_gap}. Set a higher max_gap, or None, to fill it anyway.",
            )

        filled = x.copy()
        if method == "linear":
            filled[gaps] = np.interp(gaps, known, x[known])
        elif method == "zero":
            filled[gaps] = 0
        elif method == "median":
            filled[gaps] = np.median(x[known])
        elif method == "neighbors":
            filled[gaps] = self._from_neighbors(x, gaps, known, neighbors)
        elif starts[0] == 0:
            raise ValueError("The signal starts with a gap, so there is no previous sample to use.")
        else:
            filled[gaps] = x[known[np.searchsorted(known, gaps) - 1]]
        return filled

    @staticmethod
    def _from_neighbors(
        x: np.ndarray,
        gaps: np.ndarray,
        known: np.ndarray,
        count: int,
    ) -> np.ndarray:
        """
        Average the nearest known samples, weighted by the inverse of their distance.

        Parameters
        ----------
        x : np.ndarray
        gaps : np.ndarray
            Rows to fill.
        known : np.ndarray
            Rows with a valid sample.
        count : int
            Number of samples to use; all if there are fewer.

        Returns
        -------
        np.ndarray
            One value for each gap row.
        """
        count = min(count, known.size)
        after = np.searchsorted(known, gaps)
        values = np.empty(gaps.size)
        # In blocks, so that many gaps with many neighbors do not need much memory.
        block = max(1, 1_000_000 // count)
        for i in range(0, gaps.size, block):
            rows = gaps[i : i + block, None]
            # The nearest ones are among the last `count` before the gap and the first after it.
            candidates = after[i : i + block, None] + np.arange(-count, count)
            outside = (candidates < 0) | (candidates >= known.size)
            candidates = known[np.clip(candidates, 0, known.size - 1)]
            distance = np.where(outside, np.inf, np.abs(candidates - rows))
            nearest = np.argsort(distance, axis=1, kind="stable")[:, :count]
            weights = 1 / np.take_along_axis(distance, nearest, axis=1)
            samples = x[np.take_along_axis(candidates, nearest, axis=1)]
            values[i : i + block] = (weights * samples).sum(axis=1) / weights.sum(axis=1)
        return values
