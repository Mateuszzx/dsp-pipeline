"""
Data analysis pipeline module.
"""

from __future__ import annotations

from .pipeline import IPipeline
from .simple_pipeline import Failure, Pipeline, PipelineError, describe_operation, list_operations

__all__ = [
    "IPipeline",
    "Failure",
    "Pipeline",
    "PipelineError",
    "describe_operation",
    "list_operations",
]
