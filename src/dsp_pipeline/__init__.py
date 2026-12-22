"""
Tools for building signal analysis pipelines.

Use ``dsp`` for single operations on arrays and ``Pipeline`` for sequences of operations.
``list_operations`` and ``describe_operation`` show what a pipeline can do,
and ``algorithm`` adds your own functions to it.
"""

from . import dsp
from ._singleton import SingletonABCMeta
from .custom import algorithm, load_algorithms
from .data import DataInterface
from .files import read_data, save_results
from .pipeline import Pipeline, PipelineError, describe_operation, list_operations

__all__ = [
    "DataInterface",
    "Pipeline",
    "PipelineError",
    "SingletonABCMeta",
    "dsp",
    "algorithm",
    "describe_operation",
    "list_operations",
    "load_algorithms",
    "read_data",
    "save_results",
]
