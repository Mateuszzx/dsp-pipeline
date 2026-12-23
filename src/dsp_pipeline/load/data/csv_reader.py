"""
Interface for loading data from CSV files into a Polars DataFrame. This module defines
the CSVFileReader class, which implements the IFileReader interface for reading CSV files.
"""

import re
from io import BytesIO
from typing import Any
from pathlib import Path

import polars as pl

from dsp_pipeline.load.file_reader import IFileReader, register_reader
from dsp_pipeline.logger import LibraryLogger

log = LibraryLogger()
tag = __name__

_DECIMAL_COMMA = re.compile(r"[+-]?\d*,\d+([eE][+-]?\d+)?")
_DECIMAL_POINT = re.compile(r"[+-]?\d*\.\d+([eE][+-]?\d+)?")
_UTF16_MARKS = (b"\xff\xfe", b"\xfe\xff")


def _detect_format(head: str) -> dict[str, Any]:
    """
    Recognize files that separate columns with semicolons or tabs, with or without decimal commas.

    Parameters
    ----------
    head : str
        Beginning of the file.

    Returns
    -------
    dict[str, Any]
        Options for ``polars.read_csv``. Empty for files separated by commas.
    """
    lines = [line for line in head.splitlines() if line.strip()][:100]
    if not lines:
        return {}
    for separator in (";", "\t"):
        first = _fields(lines[0], separator)
        # A comma in the first line is a separator, unless it is part of every number there.
        if len(first) > 1 and (
            "," not in lines[0] or all(_DECIMAL_COMMA.fullmatch(f) or f.isdigit() for f in first)
        ):
            fields = [field for line in lines for field in _fields(line, separator)]
            comma = any(_DECIMAL_COMMA.fullmatch(field) for field in fields)
            point = any(_DECIMAL_POINT.fullmatch(field) for field in fields)
            return {"separator": separator, "decimal_comma": comma and not point}
    return {}


def _fields(line: str, separator: str) -> list[str]:
    """
    Split a line into fields without quotes and spaces around them.

    Parameters
    ----------
    line : str
    separator : str

    Returns
    -------
    list[str]
    """
    return [field.strip().strip('"') for field in line.split(separator)]


def _tidy(frame: pl.DataFrame) -> pl.DataFrame:
    """
    Remove spaces around column names, and empty lines at the end.

    Parameters
    ----------
    frame : pl.DataFrame

    Returns
    -------
    pl.DataFrame
    """
    names = [name.strip() for name in frame.columns]
    if len(set(names)) == len(names):
        frame.columns = names
    if frame.height and all(value is None for value in frame.row(-1)):
        filled = frame.select(pl.any_horizontal(pl.all().is_not_null())).to_series().arg_true()
        frame = frame.head(filled[-1] + 1 if len(filled) else 0)
    return frame


@register_reader
class CSVFileReader(IFileReader):
    """
    Concrete implementation of IFileReader for CSV files.

    Semicolons or tabs between columns, decimal commas and UTF-16 are recognized, unless
    ``separator`` or ``decimal_comma`` is given.
    """

    suffix = ".csv"

    def read(
        self,
        file_path: str | Path,
        metadata: dict[str, Any] | None = None,
        **options,
    ) -> pl.DataFrame:
        """Read a CSV file and return a DataFrame.

        Parameters
        ----------
        file_path : str | Path
            Path to the CSV file to read.
        metadata : dict[str, Any] | None
            Metadata dictionary, by default None.
        **options : Any
            Keyword arguments passed to polars.read_csv.

        Returns
        -------
        pl.DataFrame
            DataFrame with the CSV contents.
        """

        if not metadata or (not metadata.get("columns") and not metadata.get("has_header", False)):
            msg = "Metadata must contain a 'columns' key with a list of column names."
            log.error(tag, msg)
            raise ValueError(msg)

        with open(file_path, "rb") as file:
            head = file.read(65536)
        source: str | Path | BytesIO = file_path
        if head.startswith(_UTF16_MARKS):
            text = Path(file_path).read_text(encoding="utf-16")
            source, head = BytesIO(text.encode()), text[:65536].encode()
        if not {"separator", "decimal_comma"} & set(options):
            options = _detect_format(head.decode("utf-8-sig", errors="replace")) | options
            log.debug(tag, f"Reading '{file_path}' with {options}")
        try:
            frame = pl.read_csv(source, **options)
        except pl.exceptions.ComputeError:
            if "infer_schema_length" in options:
                raise
            # The types are guessed from the first rows. Decimals or text may follow later.
            if isinstance(source, BytesIO):
                source.seek(0)
            frame = pl.read_csv(source, infer_schema_length=None, **options)
        return _tidy(frame)
