"""
This module provides the InstructionLoader class, which is responsible for loading and
processing instructions from a given configuration. It implements the ILoader interface
and provides methods for loading and processing
"""

from __future__ import annotations

from data_analysis.instructions import Instruction, InstructionType
from data_analysis.load import ILoader
from data_analysis.logger import LibraryLogger

log = LibraryLogger()
tag = __name__


class InstructionLoader(ILoader):
    """
    InstructionLoader is a class responsible for loading and processing instructions
    from a given configuration. It implements the ILoader interface and provides methods
    for loading and processing instructions.
    """

    def _execute_loader_logic(self):
        """
        Execute the loader logic on the provided data.

        Raises
        ------
        Exception
            If not instructions
        Exception
            Re-Raised from Exception
        """
        try:
            instructions = self._config.get("instructions", [])
            if not instructions:
                log.error(tag, "No instructions found in the config.")
                raise Exception("No instructions found in the config.")

            instructions = [_load_instruction(instr) for instr in instructions]

            return instructions

        except Exception as e:
            error_message = f"Error processing instructions: {e}"
            log.error(tag, error_message)
            raise Exception(error_message) from e


def _load_instruction(instruction_data: dict) -> Instruction:
    """
    Convert raw instruction data into an Instruction object.

    Parameters
    ----------
    instruction_data : dict

    Returns
    -------
    Instruction

    Raises
    ------
    Exception
        Re-Raised from Exception
    """
    try:
        instruction = Instruction(
            type=InstructionType(instruction_data["type"]),
            operation=instruction_data["operation"],
            columns=instruction_data.get("columns"),
            parameters=instruction_data.get("kwargs", {}),
        )
        log.debug(tag, f"Converted instruction: \n\r{instruction}")
        return instruction
    except Exception as e:
        error_message = f"Error converting instructions: {e}"
        log.error(tag, error_message)
        raise Exception(error_message) from e
