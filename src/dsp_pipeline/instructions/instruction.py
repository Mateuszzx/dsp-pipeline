"""
This module contains classes and functions for defining and executing instructions for
data analysis operations.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any

from dsp_pipeline.instructions.parameters import Parameters
from dsp_pipeline.instructions.planning import SignalInfo
from dsp_pipeline.logger import LibraryLogger

log = LibraryLogger()
tag = __name__

INSTRUCTION_REGISTER: dict[str, "Operation"] = {}


class InstructionType(Enum):
    """
    Class representing different types of instructions for data analysis operations.

    Parameters
    ----------
    Enum : _type_
        InstructionType
    """

    TIMESERIES_OPERATION = "timeseries_operation"
    FREQUENCY_ANALYSIS = "frequency_analysis"
    TIME_FREQUENCY_ANALYSIS = "time_frequency_analysis"
    STATISTICS_ANALYSIS = "statistics_analysis"
    VISUALIZATION = "visualization"
    EXPORT = "export"


@dataclass
class Instruction:
    """
    Class representing an instruction for data analysis operations.

    Parameters
    ----------
    type : InstructionType
        The type of instruction.
    operation : str
        The name of the operation to be performed.
    parameters : dict
        A dictionary of parameters for the operation.
    columns : list[str] | None, optional
        A list of columns to apply the operation on, by default None.

    """

    type: InstructionType
    operation: str
    parameters: dict
    columns: list[str] | None = None

    def __repr__(self):
        """
        String representation of the Instruction class
        """
        return f"Instruction:\n\r\
                \ttype={self.type},\n\r\
                \toperation={self.operation},\n\r\
                \tparameters={self.parameters})"


def register_instruction(cls):
    """
    Class decorator to register an instruction based on its declared type.

    Raises
    ------
    ValueError
        If instruction_name in INSTRUCTION_REGISTER

    ValueError
        If not isinstance(instruction_type, InstructionType)

    """
    instruction_type = cls.instruction_type
    instruction_name = cls.instruction_name
    if not isinstance(instruction_type, InstructionType):
        error_msg = (
            f"Instruction class {cls.__name__} has invalid InstructionType: {instruction_type}"
        )
        log.error(tag, error_msg)
        raise ValueError(error_msg)

    if instruction_name in INSTRUCTION_REGISTER:
        error_msg = f"Instruction '{instruction_name}' is already registered \
			by class {INSTRUCTION_REGISTER[instruction_name]}."
        log.error(tag, error_msg)
        raise ValueError(error_msg)

    INSTRUCTION_REGISTER[instruction_name] = cls()
    return cls


def execute_instruction(instruction: Instruction, data):
    """
    Execute the given instruction on the provided data.

    Parameters
    ----------
    instruction : Instruction
        The instruction to execute on the provided data.
    data : Any
        The data to process.

    Raises
    ------
    ValueError
        If instruction_cls is None
    """
    instruction_cls = INSTRUCTION_REGISTER.get(instruction.operation)
    if instruction_cls is None:
        error_msg = f"Instruction '{instruction.operation}' is not registered."
        log.error(tag, error_msg)
        raise ValueError(f"{error_msg}")

    return instruction_cls.execute(data, instruction.columns, instruction.parameters)


class Operation(ABC):
    """
    Abstract base class for data analysis operations.

    It defines the instruction_name and instruction_type attributes,
    and requires subclasses to implement the execute method.
    """

    instruction_name: str
    instruction_type: InstructionType
    needs_sample_rate: bool = False

    @abstractmethod
    def __init__(self):
        pass

    def accepted_parameters(self) -> Parameters | None:
        """
        Declare the parameters, so that mistakes are found before any data is processed.

        Returns
        -------
        Parameters | None
            None to accept all parameters unchecked.
        """
        return None

    @staticmethod  # noqa: B027
    def check_combination(params: dict[str, Any]) -> None:
        """
        Check parameters that depend on each other. Does nothing by default.

        Parameters
        ----------
        params : dict[str, Any]
            All parameters, including defaults. Each one is valid by itself.
        """

    def check_signal(
        self,
        cols: list[str] | None,
        params: dict[str, Any],
        info: SignalInfo,
    ) -> SignalInfo:
        """
        Check that the operation can work on a signal, before anything is processed.

        Only called if ``accepted_parameters`` declares the parameters.

        Parameters
        ----------
        cols : list[str] | None
        params : dict[str, Any]
            All parameters, including defaults.
        info : SignalInfo
            What is known about the signal. Raise a ValueError if the operation cannot work on it.

        Returns
        -------
        SignalInfo
            The same for the signal after the operation.
        """
        return info

    @abstractmethod
    def execute(
        self,
        data,
        cols: list[str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        """
        Execute the operation on the provided data.

        Parameters
        ----------
        data : Any
            Some data to be processed.
        cols : list[str] | None = None
            The columns to apply the operation on.
        params : dict[str, Any] | None = None
            Additional parameters for the operation.

        Returns
        -------
        Any

        Raises
        ------
        NotImplementedError
            If a certain condition is met.
        """
        raise NotImplementedError("Subclasses must implement this method")
