"""
This module provides the IDataLoader class, which is an abstract implementation of the ILoader
interface for loading data. It defines the structure and methods that subclasses must implement
to load data from various sources. The IDataLoader class includes methods for checking configuration
validity, verifying data paths, retrieving matching files, and loading metadata.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Generator
from pathlib import Path
from typing import Any

import yaml

from data_analysis.data import DataInterface
from data_analysis.load import ILoader
from data_analysis.logger import LibraryLogger

log = LibraryLogger()
tag = __name__


class IDataLoader(ILoader, ABC):
    """
        Abstract implementation of the ILoader interface for loading data.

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
        source : Any

        """
        super().__init__(source)
        self._check_config()

    @abstractmethod
    def _execute_loader_logic(self) -> Generator[DataInterface]:
        """
        Implement the loader logic using the loaded configuration.

        Returns
        -------
        Generator[DataInterface]

        Raises
        ------
        NotImplementedError
            If a certain condition is met.
        """
        log.warning(tag, "Executing loader logic in IDataLoader base class.")
        raise NotImplementedError("Loader logic must be implemented by subclasses.")

        # Example implementation (to be replaced by actual logic in subclasses):

        # data_path = self._config.get("source", None)
        # data_path = Path(data_path) if data_path else None
        # self._check_data_path(data_path)

        # matching_files = self._get_matching_files(data_path)
        # metadata = self._config.get("metadata", {})
        # for file in matching_files:
        #     data = read_file(
        #                     file,
        #                     **self._config.get("options", {}),
        #                 )
        #     yield DataInterface(id=file.stem,
        #                       metadata=metadata,
        #                       data=data,
        #                       calibration_data=False)

    def _check_config(self) -> None:
        """
        Check if the loaded configuration is valid.

        Returns
        -------
        None

        Raises
        ------
        Exception
            If self._config is None
        """
        if self._config is None:
            log.error(tag, "Configuration not loaded.")
            raise Exception("Configuration not loaded.")
        # Add more checks as needed

    def _check_data_path(self, path: str | Path | None) -> None:
        """
        Check if the data path exists.

        Parameters
        ----------
        path : str | Path
            Path to the data directory.

        Returns
        -------
        None

        Raises
        ------
        Exception
            If not data_path.exists()
        """
        if path is None:
            msg = "Data path is None."
            log.error(tag, msg)
            raise Exception(msg)

        data_path = Path(path)
        if not data_path.exists():
            log.error(tag, f"Data path {data_path} does not exist.")
            raise Exception(f"Data path {data_path} does not exist.")

    def _get_matching_files(self, data_path: Path | None) -> list[Path]:
        """
        Get a list of files matching the given pattern in the data path.

        Parameters
        ----------
        data_path : Path | None
            Path to the data directory.

        Returns
        -------
        list[Path]

        Raises
        ------
            If not matching_files
        """
        if data_path is None:
            msg = "Data path is None."
            log.error(tag, msg)
            raise Exception(msg)
            
        self._check_config()
 

        prefix = self._config.get("prefix", "data_")
        file_format = self._config.get("format", "csv")
        filename_pattern = prefix + "*." + file_format

        try:
            self._check_data_path(data_path)
        except Exception as e:
            msg = f"Error occurred while checking data path: {e}"
            log.error(tag, msg)
            raise Exception(msg) from e

        file_pattern = data_path / filename_pattern
        log.debug(tag, f"Looking for files with pattern: {file_pattern}")
        matching_files = list(file_pattern.parent.glob(file_pattern.name))
        if not matching_files:
            log.error(tag, f"No files found matching pattern: {file_pattern}")
            raise Exception(f"No files found matching pattern: {file_pattern}")

        log.debug(tag, f"Found {len(matching_files)} files matching pattern: {file_pattern}")

        return matching_files

    def _load_metadata(self, data_path: Path | None, metadata_src: str) -> dict[str, Any]:
        """
        Load metadata from a YAML file located at the specified data path.

        Parameters
        ----------
        data_path : Path | None
            Path to the data directory.
        metadata_src : str
            Name of the metadata file.

        Returns
        -------
        dict[str, Any]

        """
        if data_path is None:
            msg = "Data path is None."
            log.error(tag, msg)
            raise Exception(msg)

        metadata_file = data_path / metadata_src
        with open(metadata_file) as f:
            metadata = yaml.safe_load(f)

        log.debug(tag, f"Loaded metadata from {metadata_file}: {metadata}")
        return metadata
