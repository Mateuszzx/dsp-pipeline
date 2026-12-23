"""
Interface for loading data from Numpy files (.npy) into a Polars DataFrame. This module defines
the NPYFileReader class, which implements the IFileReader interface for reading NPY files.
"""

from typing import Any
from pathlib import Path

import polars as pl
import numpy as np

from dsp_pipeline.load.file_reader import IFileReader, register_reader
from dsp_pipeline.logger import LibraryLogger

log = LibraryLogger()
tag = __name__


@register_reader
class NPYFileReader(IFileReader):
    """Concrete implementation of IFileReader for NPY files."""

    suffix = ".npy"

    def read(
        self,
        file_path: str | Path,
        metadata: dict[str, Any] | None = None,
        **options,
    ) -> pl.DataFrame:
        """Read an NPY file and return a DataFrame.

        Parameters
        ----------
        file_path : str | Path
            Path to the NPY file to read.
        metadata : dict[str, Any] | None
            Metadata dictionary containing column names, by default None.
        **options : Any
            Keyword arguments passed to numpy.load.

        Returns
        -------
        pl.DataFrame
            DataFrame with the NPY contents.

        Raises
        ------
        ValueError
            If metadata is None or column names not provided.
        Exception
            If error occurs reading the NPY file.
        """
        log.debug(tag, f"Reading NPY file: {file_path} with options: {options}")
        try:
            data = np.load(file_path, **options)
            if metadata is None:
                error_msg = "No metadata provided; using default column names."
                log.error(tag, error_msg)
                raise ValueError(error_msg)
            else:
                log.debug(tag, f"Metadata provided: {metadata}")
                columns = metadata.get("columns", None)
                if columns is None or not columns:
                    error_msg = "Column names not provided: NPY files need columns=[...]"
                    log.error(tag, error_msg)
                    raise ValueError(error_msg)

            found = data.shape[1] if data.ndim == 2 else 1
            if data.ndim not in (1, 2) or found != len(columns):
                raise ValueError(
                    f"The array has shape {data.shape}, which does not fit the {len(columns)} "
                    f"column names {list(columns)}. It needs one row per sample.",
                )

            df = pl.DataFrame(
                {col: data[:, i] if data.ndim > 1 else data for i, col in enumerate(columns)},
            )
            return df
        except Exception as e:
            log.error(tag, f"Error reading NPY file {file_path}: {e}")
            raise
