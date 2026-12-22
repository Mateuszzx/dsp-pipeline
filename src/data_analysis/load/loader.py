"""
Loader module for data loading.
This module defines the ILoader interface for data loaders. It provides a blueprint for
implementing data loading classes that can read configuration from a YAML file and execute
the loading logic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import yaml

from data_analysis.logger import LibraryLogger

log = LibraryLogger()
tag = __name__


class ILoader(ABC):
    """Interface for data loaders.

    Parameters
    ----------
    source : str | Path
        The source from which to load data. This can be a file path, directory path, or any other
        source that subclasses will define.
    """

    def __init__(self, source: str | Path | None):
        """
        Parameters
        ----------
        source : str | Path

        Raises
        ------
            Re-Raised from Exception
        """
        if source is None:
            error_msg = "Source path is None."
            log.error(tag, error_msg)
            raise ValueError(error_msg)
        self._source: str | Path = source

        try:
            self._config: dict[str, Any] = self._pull_yaml(self._source)
            log.debug(tag, f"Successfully loaded config from {self._source}")
        except Exception as e:
            error_message = f"Error loading config from {self._source}: {e}"
            log.error(tag, error_message)
            raise Exception(error_message) from e

    def load_data(self) -> Any:
        """
        Load data from the specified source.

        Returns
        -------
        Any
            The loaded data.

        Raises
        ------
        Exception
            Re-Raised from Exception
        """
        try:
            return self._execute_loader_logic()
        except Exception as e:
            error_message = f"Error executing loader logic: {e}"
            log.error(tag, error_message)
            raise Exception(error_message) from e

    def _pull_yaml(self, source: str | Path) -> dict[str, Any]:
        """

        Pull YAML data from the specified source.

        Parameters
        ----------
        source : str | Path
            Path to the YAML file.

        Returns
        -------
        dict[str, Any]
            The loaded YAML data.

        Raises
        ------
        Exception
            Re-Raised from Exception

        """
        try:
            with open(source) as file:
                data = yaml.safe_load(file)
            return data
        except Exception as e:
            log.error(tag, f"Error reading YAML file {source}: {e}")
            raise Exception(e) from e

    @abstractmethod
    def _execute_loader_logic(self):
        """
        Execute the loader logic on the provided data.

        Raises
        ------
        NotImplementedError
            If a certain condition is met.

        """
        raise NotImplementedError("Subclasses must implement this method.")
