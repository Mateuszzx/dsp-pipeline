"""
Subpackage for data analysis instructions.
"""

from .instruction import (
    Instruction,
    InstructionType,
    Operation,
    execute_instruction,
    register_instruction,
)

# Importing the subpackages also registers the operations they contain.
from .time_operations import TimeSeriesOperation
from .frequency_analysis import FrequencyOperation
from .time_frequency_analysis import TimeFrequencyOperation
from .statistic_analysis import StatisticsOperation
from .export import ExportInterface

# Visualization Interfaces
from .visualize.visualizer import IVisualizer

__all__ = [
    "Instruction",
    "InstructionType",
    "register_instruction",
    "Operation",
    "execute_instruction",
    "IVisualizer",
    "ExportInterface",
    "TimeSeriesOperation",
    "FrequencyOperation",
    "TimeFrequencyOperation",
    "StatisticsOperation",
]
