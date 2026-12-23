"""
What is known about a signal before an operation runs.

A pipeline passes this from step to step before it processes anything, so that a step that cannot
work, such as a filter with a cutoff that is too high after ``decimate``, is found at the start.
"""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class SignalInfo:
    """Properties of the time data; None stands for unknown."""

    columns: tuple[str, ...] | None = None
    sample_rate: float | None = None
    """In Hz."""
    size: int | None = None
    """Number of samples."""


def require_columns(cols: Sequence[str] | None, info: SignalInfo) -> list[str]:
    """
    Check that columns are given and exist.

    Parameters
    ----------
    cols : Sequence[str] | None
    info : SignalInfo

    Returns
    -------
    list[str]
        The columns.

    Raises
    ------
    ValueError
        If they are not given or do not exist.
    """
    if not cols:
        known = "" if info.columns is None else f"; available: {list(info.columns)}"
        raise ValueError(f"no columns given{known}")
    missing = [col for col in cols if info.columns is not None and col not in info.columns]
    if missing:
        raise ValueError(f"columns {missing} not found; available: {list(info.columns or ())}")
    return list(cols)


def require_size(info: SignalInfo, minimum: int, reason: str) -> None:
    """
    Check that the signal is long enough.

    Parameters
    ----------
    info : SignalInfo
    minimum : int
    reason : str
        What needs this length.

    Raises
    ------
    ValueError
        If it is known to be shorter.
    """
    if info.size is not None and info.size < minimum:
        raise ValueError(f"{reason} needs at least {minimum} samples, got {info.size}")


def require_below_nyquist(name: str, value: float | list[float] | None, info: SignalInfo) -> None:
    """
    Check that filter frequencies are below half the sample rate.

    Parameters
    ----------
    name : str
        Name of the parameter.
    value : float | list[float] | None
    info : SignalInfo

    Raises
    ------
    ValueError
        If they are known to be too high.
    """
    if value is None or info.sample_rate is None:
        return
    highest = max(value) if isinstance(value, list) else value
    if highest >= info.sample_rate / 2:
        raise ValueError(
            f"'{name}' should be below half the sample rate ({info.sample_rate / 2:g} Hz), "
            f"got {highest:g} Hz",
        )
