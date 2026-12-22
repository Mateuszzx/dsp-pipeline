"""
Pipeline builder module for creating and configuring data processing pipelines.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import yaml

from data_analysis.load import IDataLoader, InstructionLoader
from data_analysis.logger import LibraryLogger
from data_analysis.pipeline import IPipeline

log = LibraryLogger()
tag = __name__


class IPipelineBuilder(ABC):
    """
    Abstract base class for building data processing pipelines.

    Parameters
    ----------
    main_config_path : str | Path | None, optional
        Path to the main configuration file, by default "config/main.yaml"

    """

    def __init__(self, main_config_path: str | Path | None = "config/main.yaml"):
        """
        Initialize the pipeline builder.

        Parameters
        ----------
        main_config_path : str | Path | None, optional
            Path to the main configuration file, by default "config/main.yaml"
        """
        self._data_loader: IDataLoader | None = None
        self._instruction_loader: InstructionLoader | None = None
        self._pipeline: IPipeline | None = None

        if main_config_path is None:
            error_msg = "Main configuration path is None."
            log.error(tag, error_msg)
            raise ValueError(error_msg)

        try:
            with open(main_config_path) as f:
                self.config = yaml.safe_load(f)
        except Exception as e:
            log.error(tag, f"Failed to load main configuration: {e}")
            raise e

        log.debug(tag, f"Main configuration loaded from {main_config_path} with success.")

    @abstractmethod
    def build_new_pipeline(self) -> None:
        """
        Build a new pipeline instance.

        Returns
        -------
        None
        """
        pass

    def build_loader_set(self):
        """
        Build the loader set for the pipeline.

        Returns
        -------
        None
        """
        log.debug(tag, "Building loader set...")

        self._configure_data_loader()
        self._configure_instruction_loader()

    def build_instruction_set(self) -> None:
        """
        Build the instruction set for the pipeline.

        Returns
        -------
        None

        Raises
        ------
        Exception
            If self._instruction_loader is None
        """
        log.debug(tag, "Building instruction set...")
        if self._instruction_loader is None:
            log.error(tag, "Instruction loader is not configured.")
            raise Exception("Instruction loader is not configured.")

        if self._pipeline is None:
            log.error(tag, "Pipeline is not initialized.")
            raise Exception("Pipeline is not initialized.")

        self._pipeline.instruction_set = self._instruction_loader.load_data()

    def build_data_generator(self) -> None:
        """
        Build the data generator for the pipeline.

        Returns
        -------
        None

        """
        log.debug(tag, "Building data generator...")
        if self._pipeline is None:
            log.error(tag, "Pipeline is not initialized.")
            raise Exception("Pipeline is not initialized.")
        self._pipeline.data_generator = self._data_loader

    @property
    def pipeline(self) -> IPipeline | None:
        """
        Get the current pipeline instance.


        Returns
        -------
        IPipeline | None

        """
        return self._pipeline

    @pipeline.setter
    def pipeline(self, value: IPipeline | None) -> None:
        """
        Set the current pipeline instance.

        Parameters
        ----------
        value : IPipeline | None
            The new pipeline instance to set.

        Returns
        -------
        None

        """
        self._pipeline = value

    @abstractmethod
    def _configure_data_loader(self) -> None:
        """Configure the data loader based on the provided configuration.
        Raises
        ------
        NotImplementedError
            If a certain condition is met.
        """
        raise NotImplementedError("Subclasses must implement the _configure_data_loader method.")

    def _configure_instruction_loader(self) -> None:
        """
            Configure the instruction loader based on the provided configuration.

        Returns
        -------
        None
        """
        instruction_config_path = self.config.get("instruction", "config/instruction.yaml")
        log.debug(tag, f"Instruction configuration path: {instruction_config_path}")
        self._instruction_loader = InstructionLoader(instruction_config_path)
