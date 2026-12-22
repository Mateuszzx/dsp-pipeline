"""
Functions for reading signals from files and saving analysis results.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from data_analysis.data import DataInterface
from data_analysis.load import read_file

RESULT_KINDS = ("time", "frequency", "time_frequency", "statistics")


def read_data(
    path: str | Path,
    sample_rate: float | None = None,
    columns: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> DataInterface:
    """
    Read one CSV or NPY file.

    Parameters
    ----------
    path : str | Path
    sample_rate : float | None
        Sample rate in Hz. Not needed if the file has a ``time`` column in seconds.
    columns : list[str] | None
        Column names, for files that do not contain them: NPY, and CSV without a header row.
    metadata : dict[str, Any] | None
        Any extra information to keep with the data.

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

    info = dict(metadata or {})
    if sample_rate is not None:
        info["sample_rate"] = sample_rate
    return DataInterface(id=path.stem, metadata=info, data=frame)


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
    results: DataInterface | Iterable[DataInterface], folder: str | Path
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
                frame.write_csv(path)
                written.append(path)
    return written
