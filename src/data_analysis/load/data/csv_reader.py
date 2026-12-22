"""
Interface for loading data from Numpy files (.npy) into a Polars DataFrame. This module defines
the NPYFileReader class, which implements the IFileReader interface for reading NPY files.
"""

from typing import Any
from pathlib import Path

import polars as pl

from data_analysis.load.file_reader import IFileReader, register_reader
from data_analysis.logger import LibraryLogger

log = LibraryLogger()
tag = __name__


@register_reader
class CSVFileReader(IFileReader):
    """Concrete implementation of IFileReader for CSV files."""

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

        return pl.read_csv(file_path, **options)
