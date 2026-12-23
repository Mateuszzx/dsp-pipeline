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
_MISSING = ("", "NA", "N/A", "NaN", "nan", "null", "NULL", "None")
_TYPE_OPTIONS = {"schema", "schema_overrides", "dtypes", "infer_schema"}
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
    lines = [line for line in head.splitlines() if line.strip() and line.lstrip()[0] != "#"][:100]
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


def _skip_comments(head: str, options: dict[str, Any]) -> dict[str, Any]:
    """
    Skip lines at the top that start with ``#``.

    If the last of them has the column names, as in ``# time, x``, these are used.

    Parameters
    ----------
    head : str
        Beginning of the file.
    options : dict[str, Any]
        Options for ``polars.read_csv``.

    Returns
    -------
    dict[str, Any]
        More options. Empty if there are no such lines.
    """
    lines = head.splitlines()
    count = 0
    while count < len(lines) and lines[count].lstrip().startswith("#"):
        count += 1
    if count in (0, len(lines)):
        return {}
    result: dict[str, Any] = {"skip_rows": count}
    separator = options.get("separator", ",")
    names = _fields(lines[count - 1].lstrip().lstrip("#"), separator)
    first = _fields(lines[count], separator)
    if (
        options.get("has_header", True)
        and len(names) == len(first)
        and any(re.fullmatch(r"[+-]?[\d.,]+([eE][+-]?\d+)?", field) for field in first)
    ):
        result |= {"has_header": False, "new_columns": names}
    return result


def _numbers(series: pl.Series, decimal_comma: bool) -> pl.Series:
    """
    Convert text to numbers, if it contains only numbers and marks for missing values.

    Parameters
    ----------
    series : pl.Series
    decimal_comma : bool

    Returns
    -------
    pl.Series
        The same series if it contains anything else.
    """
    text = series.str.strip_chars()
    text = text.set(text.is_in(_MISSING), None)
    if decimal_comma:
        text = text.str.replace(",", ".", literal=True)
    values = text.cast(pl.Float64, strict=False)
    converted = values.null_count() == text.null_count() < len(text)
    return values if converted else series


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


def _tidy(frame: pl.DataFrame, options: dict[str, Any]) -> pl.DataFrame:
    """
    Remove spaces around names and numbers, and empty lines at the end.

    Parameters
    ----------
    frame : pl.DataFrame
    options : dict[str, Any]
        Options that the file was read with.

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
    if not _TYPE_OPTIONS & set(options):
        comma = options.get("decimal_comma", False)
        frame = frame.with_columns(
            [_numbers(s, comma) for s in frame.get_columns() if s.dtype == pl.String],
        )
    return frame


@register_reader
class CSVFileReader(IFileReader):
    """
    Concrete implementation of IFileReader for CSV files.

    Semicolons or tabs between columns, decimal commas and UTF-16 are recognized, unless
    ``separator`` or ``decimal_comma`` is given. Lines at the top that start with ``#`` are skipped,
    unless ``skip_rows`` or ``comment_prefix`` is given.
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
        text_head = head.decode("utf-8-sig", errors="replace")
        if not {"separator", "decimal_comma"} & set(options):
            options = _detect_format(text_head) | options
        if not {"skip_rows", "comment_prefix"} & set(options):
            options |= _skip_comments(text_head, options)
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
        return _tidy(frame, options)
