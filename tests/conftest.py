"""Fixtures for all tests."""

import logging

import pytest

from dsp_pipeline._singleton import SingletonMeta
from dsp_pipeline.instructions.instruction import INSTRUCTION_REGISTER
from dsp_pipeline.load.file_reader import READERS
from dsp_pipeline.logger import Logger

# What the package registers by itself, before any test adds or replaces something.
REGISTERS = [(register, dict(register)) for register in (INSTRUCTION_REGISTER, READERS)]


@pytest.fixture(autouse=True)
def reset_registers():
    """Start every test with the original operations and file readers, whatever ran before."""
    for register, original in REGISTERS:
        register.clear()
        register.update(original)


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
