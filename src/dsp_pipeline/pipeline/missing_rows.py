"""
Restoring of rows that are missing from a recording, which show up as jumps in the time column.

Calculations assume evenly spaced samples, so a missing row would shift everything after it.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from dsp_pipeline.data import DataInterface
from dsp_pipeline.instructions._columnwise import TIME_COLUMN, time_in_seconds

MAX_GAP = 10
"""Most rows in a row that are restored."""
MAX_SHARE = 0.05
"""Largest part of the recording that may be missing, except for a single row."""
RESTORED_KEY = "restored_rows"


def restore_missing_rows(data: DataInterface, rate: float | None, required: bool) -> str | None:
    """
    Insert the missing rows, if there are few.

    The numbers in them lie on a straight line between the rows around the gap; other values are
    null. The positions of the new rows are stored in ``metadata["restored_rows"]``.

    Parameters
    ----------
    data : DataInterface
        Gets a new table if rows are missing.
    rate : float | None
        Sample rate in Hz, if it was given. It must fit the time column.
    required : bool
        Whether the calculation relies on evenly spaced samples. If not, a recording with many
        missing rows is left as it is.

    Returns
    -------
    str | None
        Description of what was done or found, or None if no rows are missing.

    Raises
    ------
    ValueError
        If too many rows are missing.
    """
    if data.time_data is None or TIME_COLUMN not in data.time_data.columns:
        return None
    try:
        time = time_in_seconds(data)
    except ValueError:
        return None  # Operations that need the time explain the problem.
    if time.size < 3 or not np.isfinite(time).all():
        return None
    counts = _count_steps(time, rate)
    if counts is None:
        if rate is not None:
            _check_duration(time, rate)
        return None

    missing = int(counts.sum()) - counts.size
    if missing == 0:
        return None
    longest = int(np.argmax(counts))
    share = missing / (time.size + missing)
    if counts[longest] - 1 > MAX_GAP or (missing > 1 and share > MAX_SHARE):
        problem = (
            f"{missing} rows ({share:.1%}) are missing according to the column '{TIME_COLUMN}'; "
            f"the longest gap has {counts[longest] - 1} rows and follows row {longest}. "
            f"At most {MAX_GAP} rows in one gap and {MAX_SHARE:.0%} in total are restored"
        )
        if required:
            raise ValueError(
                f"{problem}. Split the recording at the "
                "gaps with split_at_gaps(data) or read(..., split_gaps=True).",
            )
        return f"{problem}, so the data was left as it is."

    data.time_data, rows = _insert_rows(data.time_data, counts)
    data.metadata = {**(data.metadata or {}), RESTORED_KEY: rows.tolist()}
    amount = "1 missing row" if missing == 1 else f"{missing} missing rows"
    return f"{amount} ({share:.2%}) restored by interpolation, the first at row {rows[0]}"


def _count_steps(time: np.ndarray, rate: float | None) -> np.ndarray | None:
    """
    Count how many sampling intervals lie between each row and the next.

    Parameters
    ----------
    time : np.ndarray
    rate : float | None
        Sample rate in Hz, if known. Then more jitter is accepted.

    Returns
    -------
    np.ndarray | None
        All ones if no rows are missing. None if the times do not follow a regular pattern.
    """
    steps = np.diff(time)
    typical = float(np.median(steps))
    if typical <= 0 or steps.min() <= 0:
        return None
    single = steps < 1.5 * typical
    interval = float(steps[single].mean())
    if rate is not None and abs(interval * rate - 1) > 0.01:
        return None
    counts = np.where(single, 1, np.rint(steps / interval)).astype(np.int64)
    error = np.abs(steps / interval - counts)
    if rate is None:
        regular = bool((error <= 0.01 * counts).all())
    else:
        # Jitter is harmless, but jumps must be whole intervals, or they are not missing rows.
        regular = bool((error[~single] <= np.maximum(0.25, 0.01 * counts[~single])).all())
    return counts if regular else None


def _check_duration(time: np.ndarray, rate: float) -> None:
    """
    Check that irregular times cover about as long as the samples should take.

    Parameters
    ----------
    time : np.ndarray
    rate : float

    Raises
    ------
    ValueError
        If they do not.
    """
    expected = (time.size - 1) / rate
    actual = float(time[-1] - time[0])
    allowed = max(MAX_GAP, MAX_SHARE * time.size)
    steps = np.diff(time)
    if (steps == 0).any() and (steps > 0).any():
        # Several samples share a timestamp, so the duration is only known to one timestamp step.
        allowed += float(steps[steps > 0].min()) * rate
    if abs(actual - expected) * rate > allowed:
        raise ValueError(
            f"{time.size} samples at {rate:g} Hz take {expected:g} s, but the column "
            f"'{TIME_COLUMN}' covers {actual:g} s. Rows are missing, or the sample rate is wrong.",
        )


def _insert_rows(frame: pl.DataFrame, counts: np.ndarray) -> tuple[pl.DataFrame, np.ndarray]:
    """
    Insert interpolated rows.

    Parameters
    ----------
    frame : pl.DataFrame
    counts : np.ndarray
        Number of intervals from each row to the next.

    Returns
    -------
    tuple[pl.DataFrame, np.ndarray]
        The new table and the positions of the new rows in it.
    """
    positions = np.concatenate([[0], np.cumsum(counts)])
    new = np.ones(positions[-1] + 1, dtype=bool)
    new[positions] = False
    rows = np.flatnonzero(new)
    before = np.searchsorted(positions, np.arange(new.size), side="right") - 1
    left = before[rows]
    part = (rows - positions[left]) / counts[left]
    is_new = pl.Series(new)

    columns = []
    for series in frame.get_columns():
        stretched = series.gather(before)
        numeric = series.dtype.is_numeric()
        if numeric or series.name == TIME_COLUMN:
            # Dates are interpolated as whole numbers, relative to the row before the gap.
            values = series if numeric else series.to_physical()
            start, end = values.gather(left), values.gather(left + 1)
            if numeric:
                start, end = start.cast(pl.Float64), end.cast(pl.Float64)
                stretched = stretched.cast(pl.Float64)
                inserted = start + (end - start) * pl.Series(part)
            else:
                shift = ((end - start).cast(pl.Float64) * pl.Series(part)).round()
                inserted = (start + shift.cast(start.dtype)).cast(series.dtype)
            stretched = stretched.scatter(rows, inserted)
        else:
            stretched = stretched.zip_with(~is_new, pl.Series([None], dtype=series.dtype))
        columns.append(stretched.alias(series.name))
    return pl.DataFrame(columns), rows
