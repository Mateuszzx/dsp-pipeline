"""
Data analysis pipeline interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from data_analysis.logger import LibraryLogger
from data_analysis.data import DataInterface

log = LibraryLogger()
tag = __name__


class IPipeline(ABC):
    """
    Interface for data analysis pipelines.
    """

    def __init__(self):
        """
        Initialize the pipeline.
        """
        self._data_generator = None
        self._instruction_set = None

    @property
    def data_generator(self):
        """
        Return the Data Generator

        Returns
        -------
        _type_
            _description_
        """
        return self._data_generator

    @data_generator.setter
    def data_generator(self, data_generator):
        """
        Setup new data generator for the pipeline.

        Parameters
        ----------
        data_generator : Any

        """
        self._data_generator = data_generator

    @property
    def instruction_set(self):
        """
        Return instruction_set

        Returns
        -------
        _type_
            _description_
        """
        return self._instruction_set

    @instruction_set.setter
    def instruction_set(self, instruction_set):
        """
        Setup new instruction set for the pipeline.

        Parameters
        ----------
        instruction_set : Any

        """
        self._instruction_set = instruction_set

    @abstractmethod
    def run(self):
        """
        Run the pipeline abstract method. Subclasses must implement this method to define the
        specific behavior of the pipeline.

        Raises
        ------
        NotImplementedError
            If a certain condition is met.
        """
        log.error(tag, "Pipeline run method not implemented.")
        raise NotImplementedError("Subclasses must implement the run method.")
