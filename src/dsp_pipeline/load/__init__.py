"""
Reading of data files. New formats are added with ``register_reader``.
"""

from __future__ import annotations

from .file_reader import IFileReader, read_file, register_reader
from .data import CSVFileReader, NPYFileReader

__all__ = [
    "CSVFileReader",
    "IFileReader",
    "NPYFileReader",
    "read_file",
    "register_reader",
]
