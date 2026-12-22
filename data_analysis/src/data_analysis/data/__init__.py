"""
Submodule for data analysis data interfaces baseline.
"""

from __future__ import annotations

from .data_interface import DataInterface
from .calibration_data_interface import CalibrationDataInterface

__all__ = [
    "DataInterface",
    "CalibrationDataInterface",
]
