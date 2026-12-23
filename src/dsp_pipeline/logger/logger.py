"""
This module contains the Logger class for logging messages.
"""

from __future__ import annotations

import copy
import logging
import time
from abc import abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from dsp_pipeline._singleton import SingletonABCMeta, SingletonMeta

CLI_LOG_LEVEL = logging.INFO


# ANSI color codes
RESET = "\033[0m"
COLORS = {
    "DEBUG": "\033[36m",  # Cyan
    "INFO": "\033[32m",  # Green
    "WARNING": "\033[33m",  # Yellow
    "ERROR": "\033[31m",  # Red
    "CRITICAL": "\033[35m",  # Magenta
}


class ColorFormatter(logging.Formatter):
    """
    ColorFormatter is a custom logging formatter that adds color to log messages
    based on their severity level.

    """

    def format(self, record):
        """
        Formats the log record with color based on its severity level.

        Parameters
        ----------
        record : Any
            The log record to be formatted.

        """
        # Other handlers get the same record, so only a copy may be colored.
        record = copy.copy(record)
        levelname = record.levelname
        color = COLORS.get(levelname, "")
        record.levelname = f"{color}{levelname}{RESET}"
        record.msg = f"{color}{record.getMessage()}{RESET}"

        # Rebuild the message so it uses our colored msg
        record.message = record.msg
        return super().format(record)


# BaseLogger is an abstract class with the SingletonABCMeta metaclass.
class BaseLogger(metaclass=SingletonABCMeta):
    """
    Base class for the logger implementation.

    Parameters
    ----------
    metaclass : _type_, optional
        The metaclass to use for the logger class, by default SingletonABCMeta.
    """

    @abstractmethod
    def debug(cls, tag: str, message: str):
        """
        Parameters
        ----------
        tag : str
        message : str

        """
        pass

    @abstractmethod
    def info(cls, tag: str, message: str):
        """
        Parameters
        ----------
        tag : str
        message : str

        """
        pass

    @abstractmethod
    def warning(cls, tag: str, message: str):
        """
        Parameters
        ----------
        tag : str
        message : str

        """
        pass

    @abstractmethod
    def error(cls, tag: str, message: str):
        """
        Parameters
        ----------
        tag : str
        message : str

        """
        pass

    @abstractmethod
    def critical(cls, tag: str, message: str):
        """
        Parameters
        ----------
        tag : str
        message : str

        """
        pass


class Logger(BaseLogger):
    """Logger implementation using Python's built-in logging module.

    Parameters
    ----------
    BaseLogger : _type_
    Inherits from BaseLogger which uses SingletonABCMeta metaclass.
    """

    def __init__(self, log_level: int = logging.DEBUG):
        """
        Parameters
        ----------
        log_level : int, optional
            default: logging.DEBUG

        """

        self._logger = logging.getLogger(__name__)
        # Set the logging level to DEBUG.
        self._logger.setLevel(log_level)

        # Create a file handler to log messages to a file.
        log_filename = f"process_{int(time.time())}.log"
        log_dir = Path("logs")
        if not log_dir.exists():
            log_dir.mkdir()
        log_path = log_dir / log_filename
        print(f"<Logger init> log file path: {log_path}")
        file_handler = logging.FileHandler(log_path)
        # Set the file handler logging level to DEBUG.
        file_handler.setLevel(logging.DEBUG)

        # Create a console handler to log messages to the console.
        console_handler = logging.StreamHandler()
        # Set the console handler logging level to the specified log level.
        console_handler.setLevel(log_level)

        # Define the log message format.
        formatter = logging.Formatter(
            "%(asctime)s - %(threadName)s - %(levelname)s - %(message)s",
        )

        formatter_cli = ColorFormatter(
            "%(levelname)s - %(message)s",
        )
        # Set the formatter for both the file and console handlers.
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter_cli)

        # Add the file and console handlers to the logger.
        self._logger.addHandler(file_handler)
        self._logger.addHandler(console_handler)

    def debug(self, tag: str, message: str):
        """
        Log a debug message.

        Parameters
        ----------
        tag : str
            Filename or module name where the log is generated.
        message : str
            Log message to be logged.

        """
        self._logger.debug(f"[{tag}] {message}")

    def info(self, tag: str, message: str):
        """
        Log an info message.

        Parameters
        ----------
        tag : str
            Filename or module name where the log is generated.
        message : str
            Log message to be logged.

        """
        self._logger.info(f"[{tag}] {message}")

    def warning(self, tag: str, message: str):
        """
        Log a warning message.

        Parameters
        ----------
        tag : str
            Filename or module name where the log is generated.
        message : str
            Log message to be logged.

        """
        self._logger.warning(f"[{tag}] {message}")

    def error(self, tag: str, message: str):
        """
        Log an error message.

        Parameters
        ----------
        tag : str
            Filename or module name where the log is generated.
        message : str
            Log message to be logged.

        """
        self._logger.error(f"[{tag}] {message}")

    def critical(self, tag: str, message: str):
        """
        Log a critical message.

        Parameters
        ----------
        tag : str
            Filename or module name where the log is generated.
        message : str
            Log message to be logged.

        """
        self._logger.critical(f"[{tag}] {message}")


class LibraryLogger:
    """
    Logger used inside the package. It only forwards messages and has no side effects.

    Nothing is written to disk until an application creates a ``Logger``, which attaches the file
    and console handlers. Before that, only warnings and errors are shown on the console.
    """

    def __init__(self) -> None:
        """Connect to the logger that ``Logger`` configures."""
        self._logger = logging.getLogger(__name__)

    def debug(self, tag: str, message: str) -> None:
        """
        Forward a message with debug level.

        Parameters
        ----------
        tag : str
        message : str
        """
        self._logger.debug(f"[{tag}] {message}")

    def info(self, tag: str, message: str) -> None:
        """
        Forward a message with info level.

        Parameters
        ----------
        tag : str
        message : str
        """
        self._logger.info(f"[{tag}] {message}")

    def warning(self, tag: str, message: str) -> None:
        """
        Forward a message with warning level.

        Parameters
        ----------
        tag : str
        message : str
        """
        self._logger.warning(f"[{tag}] {message}")

    def error(self, tag: str, message: str) -> None:
        """
        Forward a message with error level.

        Parameters
        ----------
        tag : str
        message : str
        """
        self._logger.error(f"[{tag}] {message}")

    def critical(self, tag: str, message: str) -> None:
        """
        Forward a message with critical level.

        Parameters
        ----------
        tag : str
        message : str
        """
        self._logger.critical(f"[{tag}] {message}")

    @property
    def level(self) -> int:
        """
        Lowest level of messages that are shown.

        Returns
        -------
        int
        """
        return self._logger.getEffectiveLevel()

    def repeat(self, messages: list[tuple[int, str]]) -> None:
        """
        Forward messages that were collected in another process.

        Parameters
        ----------
        messages : list[tuple[int, str]]
            Level and text, from ``collect_messages``.
        """
        for level, message in messages:
            self._logger.log(level, "%s", message)


class _Collector(logging.Handler):
    """Handler that keeps messages in a list."""

    def __init__(self) -> None:
        """Start with an empty list."""
        super().__init__()
        self.messages: list[tuple[int, str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        """
        Keep a message.

        Parameters
        ----------
        record : logging.LogRecord
        """
        self.messages.append((record.levelno, record.getMessage()))


@contextmanager
def collect_messages(level: int) -> Iterator[list[tuple[int, str]]]:
    """
    Collect messages instead of showing them, for worker processes that have no log file.

    Parameters
    ----------
    level : int
        Lowest level to collect.

    Returns
    -------
    Iterator[list[tuple[int, str]]]
        Level and text of each message.
    """
    logger = logging.getLogger(__name__)
    collector = _Collector()
    before = (logger.handlers, logger.propagate, logger.level)
    handlers: list[logging.Handler] = [collector]
    logger.handlers, logger.propagate = handlers, False
    logger.setLevel(level)
    try:
        yield collector.messages
    finally:
        logger.handlers, logger.propagate = before[:2]
        logger.setLevel(before[2])
