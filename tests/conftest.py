"""Fixtures for all tests."""

import logging

import pytest

from dsp_pipeline._singleton import SingletonMeta
from dsp_pipeline.logger import Logger


@pytest.fixture(autouse=True)
def reset_logger():
    """Remove the console and file handlers that a test attached by creating a Logger."""
    yield
    SingletonMeta._instances.pop(Logger, None)
    logger = logging.getLogger(Logger.__module__)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(logging.NOTSET)
