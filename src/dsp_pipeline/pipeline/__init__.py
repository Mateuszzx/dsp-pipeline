"""
Data analysis pipeline module.
"""

from __future__ import annotations

from .pipeline import IPipeline
from .builder import IPipelineBuilder
from .director import PipelineDirector
from .simple_pipeline import Failure, Pipeline, PipelineError, describe_operation, list_operations

__all__ = [
    "IPipeline",
    "PipelineDirector",
    "IPipelineBuilder",
    "Failure",
    "Pipeline",
    "PipelineError",
    "describe_operation",
    "list_operations",
]
