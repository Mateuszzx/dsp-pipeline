"""
File reader module for data analysis. This module provides an interface for reading different
file formats and returning the data as a DataFrame
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from data_analysis.logger import LibraryLogger

log = LibraryLogger()
tag = __name__


READERS = {}


def register_reader(cls) -> object:
    """
    Class decorator to register a file reader based on its declared suffix.

    Parameters
    ----------
    cls :
        The class to register.

    Returns
    -------
    type
        The registered class.
    """
    suffix = cls.suffix.lower()

    if not suffix.startswith("."):
        msg = f"Suffix '{suffix}' must start with a dot (e.g., '.csv')."
        log.error(tag, msg)
        raise ValueError(msg)

    READERS[suffix] = cls
    return cls


def read_file(
    file_path: str | Path,
    metadata: dict[str, Any] | None = None,
    **options,
) -> pl.DataFrame:
    """
    Read a file and return a DataFrame. That function automatically selects the appropriate reader
    based on the file suffix.

    Parameters
    ----------
    file_path : str | Path
        Path to the file to read.
    metadata : dict[str, Any] | None
        Metadata dictionary, by default None.
    **options : Any
        Keyword arguments passed to the reader.

    Returns
    -------
    pl.DataFrame
        DataFrame with the file contents.

    Raises
    ------
    ValueError
        If no reader is registered for the file format.
    """
    suffix = Path(file_path).suffix.lower()

    reader_cls = READERS.get(suffix)
    if not reader_cls:
        error_msg = f"No reader registered for format: {suffix}"
        log.error(tag, error_msg)
        raise ValueError(error_msg)

    reader = reader_cls()

    log.debug(tag, f"Using {reader_cls.__name__} to read file: {file_path} with options: {options}")
    return reader.read(file_path, metadata=metadata, **options)


class IFileReader(ABC):
    """
    Abstract base class for file readers.

    """

    suffix: str

    def __init__(self) -> None:
        """Initialize the file reader."""
        return

    @abstractmethod
    def read(
        self,
        file_path: str | Path,
        metadata: dict[str, Any] | None = None,
        **options,
    ) -> pl.DataFrame:
        """Read a file and return a DataFrame.

        Parameters
        ----------
        file_path : str | Path
            Path to the file to read.
        metadata : dict[str, Any] | None
            Metadata dictionary, by default None.
        **options : Any
            Keyword arguments passed to the reader.

        Returns
        -------
        pl.DataFrame
            DataFrame with the file contents.

        Raises
        ------
        NotImplementedError
            If read method is not implemented by subclass.
        """
        raise NotImplementedError("read method must be implemented by subclasses.")
