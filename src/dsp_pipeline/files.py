"""
Functions for reading signals from files and saving analysis results.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl

from dsp_pipeline.data import DataInterface
from dsp_pipeline.instructions._columnwise import TIME_COLUMN
from dsp_pipeline.load import read_file

TimeUnit = Literal["s", "ms", "us", "ns"]
_PER_SECOND: dict[str, float] = {"s": 1, "ms": 1e3, "us": 1e6, "ns": 1e9}
RESULT_KINDS = ("time", "frequency", "time_frequency", "statistics")


def read_data(
    path: str | Path,
    sample_rate: float | None = None,
    columns: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    time_unit: TimeUnit = "s",
    time_column: str | None = None,
    missing_values: list[float] | None = None,
) -> DataInterface:
    """
    Read one CSV or NPY file.

    Parameters
    ----------
    path : str | Path
    sample_rate : float | None
        Sample rate in Hz. Not needed if the file has a ``time`` column.
    columns : list[str] | None
        Column names, for files that do not contain them: NPY, and CSV without a header row.
    metadata : dict[str, Any] | None
        Any extra information to keep with the data.
    time_unit : str
        Unit of a numeric ``time`` column: "s", "ms", "us" or "ns". It is converted to seconds.
    time_column : str | None
        Name of the column with the time, if it is not ``time``. It is renamed to ``time``.
    missing_values : list[float] | None
        Numbers that stand for a missing value in this file, such as -999. They become null.

    Returns
    -------
    DataInterface
        The data, with the file name without extension as its id.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Data file '{path}' does not exist.")

    options: dict[str, Any] = {}
    if path.suffix.lower() == ".csv" and columns:
        options = {"has_header": False, "new_columns": columns}
    description = {"columns": columns, "has_header": not columns}
    frame = read_file(path, metadata=description, **options)

    frame = _rename_time(frame, time_column)
    if missing_values:
        numbers = pl.selectors.numeric() - pl.selectors.by_name(TIME_COLUMN, require_all=False)
        missing = numbers.cast(pl.Float64).is_in([float(value) for value in missing_values])
        frame = frame.with_columns(pl.when(~missing).then(numbers).name.keep())

    info = dict(metadata or {})
    if sample_rate is not None:
        info["sample_rate"] = sample_rate
    return DataInterface(id=path.stem, metadata=info, data=_convert_time(frame, time_unit))


def _rename_time(frame: pl.DataFrame, column: str | None) -> pl.DataFrame:
    """
    Give the time column its usual name.

    Parameters
    ----------
    frame : pl.DataFrame
    column : str | None
        Current name. None if it is right already.

    Returns
    -------
    pl.DataFrame

    Raises
    ------
    ValueError
        If the column does not exist, or there is another one called ``time``.
    """
    if column is None or column == TIME_COLUMN:
        return frame
    if column not in frame.columns:
        raise ValueError(f"time_column '{column}' not found; available: {frame.columns}.")
    if TIME_COLUMN in frame.columns:
        raise ValueError(f"There is a column '{TIME_COLUMN}' besides time_column '{column}'.")
    return frame.rename({column: TIME_COLUMN})


def _convert_time(frame: pl.DataFrame, unit: TimeUnit) -> pl.DataFrame:
    """
    Convert a numeric time column to seconds, and dates written as text to real dates.

    Parameters
    ----------
    frame : pl.DataFrame
    unit : str

    Returns
    -------
    pl.DataFrame

    Raises
    ------
    ValueError
        If the unit is unknown or there is no numeric time column to apply it to.
    """
    if unit not in _PER_SECOND:
        raise ValueError(f"Unknown time_unit '{unit}'; use one of {list(_PER_SECOND)}.")
    dtype = frame.schema.get(TIME_COLUMN)
    if unit != "s":
        if dtype is None or not dtype.is_numeric():
            raise ValueError(f"time_unit='{unit}' needs a '{TIME_COLUMN}' column with numbers.")
        return frame.with_columns(pl.col(TIME_COLUMN).cast(pl.Float64) / _PER_SECOND[unit])
    if dtype == pl.String:
        try:
            return frame.with_columns(pl.col(TIME_COLUMN).str.to_datetime())
        except pl.exceptions.PolarsError:
            return frame  # Operations that need the time explain the problem.
    return frame


def to_data(
    data: Any,
    sample_rate: float | None = None,
    time_unit: TimeUnit = "s",
    time_column: str | None = None,
) -> DataInterface:
    """
    Wrap data that is already in memory.

    Parameters
    ----------
    data : Any
        DataInterface, Polars or Pandas DataFrame, mapping of column names to values, or a
        one-dimensional array or list, which becomes the column ``x``.
    sample_rate : float | None
        Sample rate in Hz. Not needed if there is a ``time`` column.
    time_unit : str
        Unit of a numeric ``time`` column: "s", "ms", "us" or "ns". It is converted to seconds.
    time_column : str | None
        Name of the column with the time, if it is not ``time``.

    Returns
    -------
    DataInterface
        A new object; the input is not modified.

    Raises
    ------
    TypeError
        If the data cannot be converted.
    """
    if isinstance(data, DataInterface):
        result = copy.copy(data)
        result.metadata = dict(data.metadata or {})
    else:
        if isinstance(data, pl.DataFrame):
            frame = data
        elif isinstance(data, Mapping):
            frame = pl.DataFrame(dict(data))
        elif hasattr(data, "columns") and hasattr(data, "to_numpy"):  # Pandas, without needing it
            frame = pl.DataFrame({str(name): data[name].to_numpy() for name in data.columns})
        elif np.ndim(data) == 1:
            frame = pl.DataFrame({"x": np.asarray(data)})
        else:
            raise TypeError(
                f"Cannot use {type(data).__name__} as data; pass a DataFrame, a mapping of column "
                "names to values, or a one-dimensional array.",
            )
        result = DataInterface(id="data", metadata={}, data=frame)
    if result.time_data is not None:
        frame = _rename_time(result.time_data, time_column)
        result.time_data = _convert_time(frame, time_unit)
    if sample_rate is not None:
        result.metadata["sample_rate"] = sample_rate
    return result


def find_files(pattern: str | Path) -> list[Path]:
    """
    Find data files matching a path or a glob pattern such as ``data/*.csv``.

    Parameters
    ----------
    pattern : str | Path

    Returns
    -------
    list[Path]
        Matching files in alphabetical order.

    Raises
    ------
    FileNotFoundError
        If nothing matches.
    """
    path = Path(pattern)
    if path.is_file():
        return [path]
    root = Path(path.anchor)
    relative = path.relative_to(root)
    files = sorted(p for p in root.glob(str(relative)) if p.is_file()) if relative.parts else []
    if not files:
        raise FileNotFoundError(f"No data files match '{pattern}'.")
    return files


def save_results(
    results: DataInterface | Iterable[DataInterface],
    folder: str | Path,
) -> list[Path]:
    """
    Save results as CSV files named ``<id>_<kind>.csv``, replacing files from earlier runs.

    Parameters
    ----------
    results : DataInterface | Iterable[DataInterface]
    folder : str | Path
        Created if it does not exist.

    Returns
    -------
    list[Path]
        The files that were written.

    Raises
    ------
    ValueError
        If two results have the same id and would overwrite each other.
    """
    results = [results] if isinstance(results, DataInterface) else list(results)
    ids = [data.id for data in results]
    repeated = sorted({i for i in ids if ids.count(i) > 1})
    if repeated:
        raise ValueError(f"Several results share the ids {repeated}; rename the source files.")

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for data in results:
        for kind in RESULT_KINDS:
            frame = getattr(data, f"{kind}_data")
            if frame is not None:
                path = folder / f"{data.id}_{kind}.csv"
                # An interrupted run must not leave half a file that looks complete.
                unfinished = path.with_name(f"{path.name}.tmp")
                frame.write_csv(unfinished)
                unfinished.replace(path)
                written.append(path)
    return written
