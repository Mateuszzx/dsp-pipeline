"""
Data analysis pipeline module.
"""

from __future__ import annotations

from .pipeline import IPipeline
from .simple_pipeline import Failure, Pipeline, PipelineError, describe_operation, list_operations
from .splitting import split_at_gaps

__all__ = [
    "IPipeline",
    "Failure",
    "Pipeline",
    "PipelineError",
    "describe_operation",
    "list_operations",
    "split_at_gaps",
]
