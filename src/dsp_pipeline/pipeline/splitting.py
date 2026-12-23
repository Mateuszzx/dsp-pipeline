"""
Splitting of recordings at long gaps, so that each part can be processed by itself.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from dsp_pipeline.data import DataInterface
from dsp_pipeline.files import to_data
from dsp_pipeline.instructions._columnwise import TIME_COLUMN, time_in_seconds
from dsp_pipeline.logger import LibraryLogger
from dsp_pipeline.pipeline.missing_rows import MAX_GAP

log = LibraryLogger()
tag = __name__


def split_at_gaps(data: Any, min_samples: int = 2) -> list[DataInterface]:
    """
    Split a recording where rows are missing or the time jumps back.

    Gaps of up to 10 rows are kept, because ``Pipeline`` restores them. The parts are called
    ``<id>_part1``, ``<id>_part2`` and so on. ``metadata["first_row"]`` is the row of the original
    data where a part begins, and ``metadata["source_id"]`` is the original id.

    Parameters
    ----------
    data : Any
        Result of ``read_data``, DataFrame, or mapping with a ``time`` column. It is not modified.
    min_samples : int
        Parts with fewer rows are left out, and a warning is logged.

    Returns
    -------
    list[DataInterface]
        The parts in their original order. Data without long gaps is one part and keeps its id.

    Raises
    ------
    ValueError
        If the times are missing or irregular, or all parts are too short.
    """
    data = to_data(data)
    if min_samples < 1:
        raise ValueError(f"min_samples must be at least 1, got {min_samples}.")
    if data.time_data is None or TIME_COLUMN not in data.time_data.columns:
        raise ValueError(f"Splitting '{data.id}' needs a '{TIME_COLUMN}' column.")
    time = time_in_seconds(data)
    if not np.isfinite(time).all():
        raise ValueError(f"Column '{TIME_COLUMN}' of '{data.id}' has missing values.")

    steps = np.diff(time)
    typical = float(np.median(steps)) if steps.size else 0.0
    if steps.size and typical <= 0:
        raise ValueError(f"Column '{TIME_COLUMN}' of '{data.id}' has no regular step.")
    # Half a step more than the longest gap that is restored, which leaves room for jitter.
    breaks = np.flatnonzero((steps <= 0) | (steps > (MAX_GAP + 1.5) * typical)) + 1
    if breaks.size > max(1, 0.1 * time.size):
        raise ValueError(
            f"Column '{TIME_COLUMN}' of '{data.id}' is too irregular to split: it jumps "
            f"{breaks.size} times in {time.size} rows.",
        )
    starts, ends = [0, *breaks.tolist()], [*breaks.tolist(), time.size]
    kept = [(a, b) for a, b in zip(starts, ends, strict=True) if b - a >= min_samples]
    if not kept:
        raise ValueError(f"No part of '{data.id}' has at least {min_samples} samples.")
    if len(starts) == 1:
        return [data]

    left_out = len(starts) - len(kept)
    if left_out:
        rows = time.size - sum(b - a for a, b in kept)
        log.warning(
            tag,
            f"'{data.id}': {left_out} parts with fewer than {min_samples} samples were left out "
            f"({rows} rows)",
        )
    log.info(tag, f"'{data.id}': split into {len(kept)} parts")
    width = len(str(len(kept)))
    return [
        DataInterface(
            id=f"{data.id}_part{number:0{width}}",
            metadata={**data.metadata, "source_id": data.id, "first_row": start},
            data=data.time_data.slice(start, end - start),
        )
        for number, (start, end) in enumerate(kept, start=1)
    ]
