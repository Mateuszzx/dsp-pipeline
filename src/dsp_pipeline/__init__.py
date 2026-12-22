"""
Tools for building signal analysis pipelines.

Start with ``Pipeline``; ``list_operations`` and ``describe_operation`` show what it can do.
"""

from ._singleton import SingletonABCMeta
from .data import DataInterface
from .files import read_data, save_results
from .pipeline import Pipeline, PipelineError, describe_operation, list_operations

__all__ = [
    "DataInterface",
    "Pipeline",
    "PipelineError",
    "SingletonABCMeta",
    "describe_operation",
    "list_operations",
    "read_data",
    "save_results",
]
