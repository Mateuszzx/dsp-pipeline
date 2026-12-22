"""
Submodule for data analysis data loading interfaces baseline.
"""

from __future__ import annotations

from .file_reader import read_file
from .loader import ILoader
from .data_loader import IDataLoader
from .instruction_loader import InstructionLoader
from .data import CSVFileReader, NPYFileReader

__all__ = [
    "read_file",
    "ILoader",
    "IDataLoader",
    "InstructionLoader",
]
