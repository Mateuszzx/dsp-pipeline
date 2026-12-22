"""
Pytest test suite for instructions module.

This module contains comprehensive unit tests for the Instruction, InstructionType,
Operation, register_instruction, and execute_instruction components.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from dataclasses import dataclass
from enum import Enum

from data_analysis.instructions.instruction import (
    Instruction,
    InstructionType,
    Operation,
    register_instruction,
    execute_instruction,
    INSTRUCTION_REGISTER,
)


# Test Classes for Operations
class MockOperation(Operation):
    """Mock operation for testing."""

    instruction_name = "mock_operation"
    instruction_type = InstructionType.TIMESERIES_OPERATION

    def __init__(self):
        pass

    def execute(self, data, cols=None, params=None):
        """Mock execute method."""
        return {"data": data, "columns": cols, "parameters": params}


class AnotherMockOperation(Operation):
    """Another mock operation for testing."""

    instruction_name = "another_operation"
    instruction_type = InstructionType.FREQUENCY_ANALYSIS

    def __init__(self):
        pass

    def execute(self, data, cols=None, params=None):
        """Mock execute method."""
        return {"result": "processed", "data": data}


@pytest.fixture(autouse=True)
def clear_instruction_register():
    """Clear the instruction register before each test."""
    INSTRUCTION_REGISTER.clear()
    yield
    INSTRUCTION_REGISTER.clear()


class TestInstructionType:
    """Tests for InstructionType enum."""

    def test_instruction_type_has_timeseries_operation(self):
        """Test that InstructionType has TIMESERIES_OPERATION."""
        assert hasattr(InstructionType, 'TIMESERIES_OPERATION')
        assert InstructionType.TIMESERIES_OPERATION.value == "timeseries_operation"

    def test_instruction_type_has_frequency_analysis(self):
        """Test that InstructionType has FREQUENCY_ANALYSIS."""
        assert hasattr(InstructionType, 'FREQUENCY_ANALYSIS')
        assert InstructionType.FREQUENCY_ANALYSIS.value == "frequency_analysis"

    def test_instruction_type_has_time_frequency_analysis(self):
        """Test that InstructionType has TIME_FREQUENCY_ANALYSIS."""
        assert hasattr(InstructionType, 'TIME_FREQUENCY_ANALYSIS')
        assert InstructionType.TIME_FREQUENCY_ANALYSIS.value == "time_frequency_analysis"

    def test_instruction_type_has_statistics_analysis(self):
        """Test that InstructionType has STATISTICS_ANALYSIS."""
        assert hasattr(InstructionType, 'STATISTICS_ANALYSIS')
        assert InstructionType.STATISTICS_ANALYSIS.value == "statistics_analysis"

    def test_instruction_type_has_visualization(self):
        """Test that InstructionType has VISUALIZATION."""
        assert hasattr(InstructionType, 'VISUALIZATION')
        assert InstructionType.VISUALIZATION.value == "visualization"

    def test_instruction_type_has_export(self):
        """Test that InstructionType has EXPORT."""
        assert hasattr(InstructionType, 'EXPORT')
        assert InstructionType.EXPORT.value == "export"

    def test_instruction_type_is_enum(self):
        """Test that InstructionType is an Enum."""
        assert isinstance(InstructionType.TIMESERIES_OPERATION, Enum)


class TestInstructionDataclass:
    """Tests for Instruction dataclass."""

    def test_instruction_creation_basic(self):
        """Test basic Instruction creation."""
        instruction = Instruction(
            type=InstructionType.TIMESERIES_OPERATION,
            operation="detrend",
            parameters={"method": "linear"},
        )

        assert instruction.type == InstructionType.TIMESERIES_OPERATION
        assert instruction.operation == "detrend"
        assert instruction.parameters == {"method": "linear"}
        assert instruction.columns is None

    def test_instruction_creation_with_columns(self):
        """Test Instruction creation with columns."""
        instruction = Instruction(
            type=InstructionType.TIMESERIES_OPERATION,
            operation="detrend",
            parameters={"method": "linear"},
            columns=["col1", "col2"],
        )

        assert instruction.columns == ["col1", "col2"]

    def test_instruction_type_attribute(self):
        """Test that instruction has type attribute."""
        instruction = Instruction(
            type=InstructionType.FREQUENCY_ANALYSIS,
            operation="fft",
            parameters={},
        )

        assert hasattr(instruction, 'type')
        assert instruction.type == InstructionType.FREQUENCY_ANALYSIS

    def test_instruction_operation_attribute(self):
        """Test that instruction has operation attribute."""
        instruction = Instruction(
            type=InstructionType.VISUALIZATION,
            operation="plot",
            parameters={},
        )

        assert hasattr(instruction, 'operation')
        assert instruction.operation == "plot"

    def test_instruction_parameters_attribute(self):
        """Test that instruction has parameters attribute."""
        params = {"x": 10, "y": 20}
        instruction = Instruction(
            type=InstructionType.EXPORT,
            operation="save",
            parameters=params,
        )

        assert hasattr(instruction, 'parameters')
        assert instruction.parameters == params

    def test_instruction_columns_attribute(self):
        """Test that instruction has columns attribute."""
        columns = ["a", "b", "c"]
        instruction = Instruction(
            type=InstructionType.STATISTICS_ANALYSIS,
            operation="mean",
            parameters={},
            columns=columns,
        )

        assert hasattr(instruction, 'columns')
        assert instruction.columns == columns

    def test_instruction_repr(self):
        """Test Instruction string representation."""
        instruction = Instruction(
            type=InstructionType.TIMESERIES_OPERATION,
            operation="test_op",
            parameters={"key": "value"},
        )

        repr_str = repr(instruction)
        assert "Instruction:" in repr_str
        assert "test_op" in repr_str


class TestOperationAbstractClass:
    """Tests for Operation abstract base class."""

    def test_operation_is_abstract(self):
        """Test that Operation is abstract."""
        # Cannot instantiate abstract class directly
        with pytest.raises(TypeError):
            Operation()

    def test_operation_requires_init(self):
        """Test that Operation requires __init__ implementation."""
        class BadOperation(Operation):
            instruction_name = "bad"
            instruction_type = InstructionType.TIMESERIES_OPERATION

        with pytest.raises(TypeError):
            BadOperation()

    def test_operation_requires_execute(self):
        """Test that Operation requires execute implementation."""
        class IncompleteOperation(Operation):
            instruction_name = "incomplete"
            instruction_type = InstructionType.TIMESERIES_OPERATION

            def __init__(self):
                pass

        with pytest.raises(TypeError):
            IncompleteOperation()

    def test_operation_concrete_implementation(self):
        """Test that concrete Operation can be instantiated."""
        operation = MockOperation()

        assert operation is not None
        assert operation.instruction_name == "mock_operation"
        assert operation.instruction_type == InstructionType.TIMESERIES_OPERATION

    def test_operation_execute_method(self):
        """Test that Operation has execute method."""
        operation = MockOperation()

        assert hasattr(operation, 'execute')
        assert callable(operation.execute)


class TestRegisterInstructionDecorator:
    """Tests for register_instruction decorator."""

    def test_register_instruction_basic(self):
        """Test basic instruction registration."""
        @register_instruction
        class TestOp(Operation):
            instruction_name = "test_op"
            instruction_type = InstructionType.TIMESERIES_OPERATION

            def __init__(self):
                pass

            def execute(self, data, cols=None, params=None):
                return data

        assert "test_op" in INSTRUCTION_REGISTER
        assert isinstance(INSTRUCTION_REGISTER["test_op"], TestOp)

    def test_register_multiple_instructions(self):
        """Test registering multiple instructions."""
        @register_instruction
        class Op1(Operation):
            instruction_name = "op1"
            instruction_type = InstructionType.TIMESERIES_OPERATION

            def __init__(self):
                pass

            def execute(self, data, cols=None, params=None):
                return data

        @register_instruction
        class Op2(Operation):
            instruction_name = "op2"
            instruction_type = InstructionType.FREQUENCY_ANALYSIS

            def __init__(self):
                pass

            def execute(self, data, cols=None, params=None):
                return data

        assert "op1" in INSTRUCTION_REGISTER
        assert "op2" in INSTRUCTION_REGISTER
        assert len(INSTRUCTION_REGISTER) == 2

    def test_register_duplicate_instruction_raises_error(self):
        """Test that registering duplicate instruction raises ValueError."""
        @register_instruction
        class FirstOp(Operation):
            instruction_name = "duplicate"
            instruction_type = InstructionType.TIMESERIES_OPERATION

            def __init__(self):
                pass

            def execute(self, data, cols=None, params=None):
                return data

        with pytest.raises(ValueError, match="already registered"):
            @register_instruction
            class SecondOp(Operation):
                instruction_name = "duplicate"
                instruction_type = InstructionType.FREQUENCY_ANALYSIS

                def __init__(self):
                    pass

                def execute(self, data, cols=None, params=None):
                    return data

    def test_register_invalid_instruction_type_raises_error(self):
        """Test that invalid InstructionType raises ValueError."""
        with pytest.raises(ValueError, match="invalid InstructionType"):
            @register_instruction
            class BadTypeOp(Operation):
                instruction_name = "bad_type"
                instruction_type = "not_an_enum"

                def __init__(self):
                    pass

                def execute(self, data, cols=None, params=None):
                    return data

    def test_register_instruction_returns_class(self):
        """Test that decorator returns the class."""
        @register_instruction
        class DecoratedOp(Operation):
            instruction_name = "decorated"
            instruction_type = InstructionType.TIMESERIES_OPERATION

            def __init__(self):
                pass

            def execute(self, data, cols=None, params=None):
                return data

        assert DecoratedOp is not None
        assert DecoratedOp.__name__ == "DecoratedOp"


class TestExecuteInstructionFunction:
    """Tests for execute_instruction function."""

    def test_execute_registered_instruction(self):
        """Test executing a registered instruction."""
        @register_instruction
        class TestExecuteOp(Operation):
            instruction_name = "test_execute"
            instruction_type = InstructionType.TIMESERIES_OPERATION

            def __init__(self):
                pass

            def execute(self, data, cols=None, params=None):
                return {"processed": data, "cols": cols, "params": params}

        instruction = Instruction(
            type=InstructionType.TIMESERIES_OPERATION,
            operation="test_execute",
            parameters={"key": "value"},
            columns=["col1"],
        )

        test_data = [1, 2, 3]
        result = execute_instruction(instruction, test_data)

        assert result["processed"] == test_data
        assert result["cols"] == ["col1"]
        assert result["params"] == {"key": "value"}

    def test_execute_unregistered_instruction_raises_error(self):
        """Test that executing unregistered instruction raises ValueError."""
        instruction = Instruction(
            type=InstructionType.TIMESERIES_OPERATION,
            operation="nonexistent",
            parameters={},
        )

        with pytest.raises(ValueError, match="not registered"):
            execute_instruction(instruction, [1, 2, 3])

    def test_execute_instruction_with_data(self):
        """Test execute_instruction passes data correctly."""
        @register_instruction
        class DataCheckOp(Operation):
            instruction_name = "data_check"
            instruction_type = InstructionType.TIMESERIES_OPERATION

            def __init__(self):
                pass

            def execute(self, data, cols=None, params=None):
                return len(data)

        instruction = Instruction(
            type=InstructionType.TIMESERIES_OPERATION,
            operation="data_check",
            parameters={},
        )

        test_data = [1, 2, 3, 4, 5]
        result = execute_instruction(instruction, test_data)

        assert result == 5

    def test_execute_instruction_with_columns(self):
        """Test execute_instruction passes columns correctly."""
        @register_instruction
        class ColCheckOp(Operation):
            instruction_name = "col_check"
            instruction_type = InstructionType.TIMESERIES_OPERATION

            def __init__(self):
                pass

            def execute(self, data, cols=None, params=None):
                return cols

        instruction = Instruction(
            type=InstructionType.TIMESERIES_OPERATION,
            operation="col_check",
            parameters={},
            columns=["a", "b", "c"],
        )

        result = execute_instruction(instruction, None)

        assert result == ["a", "b", "c"]

    def test_execute_instruction_with_parameters(self):
        """Test execute_instruction passes parameters correctly."""
        @register_instruction
        class ParamCheckOp(Operation):
            instruction_name = "param_check"
            instruction_type = InstructionType.TIMESERIES_OPERATION

            def __init__(self):
                pass

            def execute(self, data, cols=None, params=None):
                return params

        instruction = Instruction(
            type=InstructionType.TIMESERIES_OPERATION,
            operation="param_check",
            parameters={"method": "linear", "order": 2},
        )

        result = execute_instruction(instruction, None)

        assert result == {"method": "linear", "order": 2}

    def test_execute_instruction_none_columns(self):
        """Test execute_instruction with None columns."""
        @register_instruction
        class NoneColOp(Operation):
            instruction_name = "none_col"
            instruction_type = InstructionType.TIMESERIES_OPERATION

            def __init__(self):
                pass

            def execute(self, data, cols=None, params=None):
                return cols is None

        instruction = Instruction(
            type=InstructionType.TIMESERIES_OPERATION,
            operation="none_col",
            parameters={},
        )

        result = execute_instruction(instruction, None)

        assert result is True

    def test_execute_instruction_none_parameters(self):
        """Test execute_instruction with None parameters."""
        @register_instruction
        class NoneParamOp(Operation):
            instruction_name = "none_param"
            instruction_type = InstructionType.TIMESERIES_OPERATION

            def __init__(self):
                pass

            def execute(self, data, cols=None, params=None):
                return params is None or not params

        instruction = Instruction(
            type=InstructionType.TIMESERIES_OPERATION,
            operation="none_param",
            parameters={},
        )

        result = execute_instruction(instruction, None)

        assert result is True


class TestInstructionIntegration:
    """Integration tests for Instruction system."""

    def test_full_instruction_workflow(self):
        """Test complete instruction registration and execution."""
        @register_instruction
        class ProcessOp(Operation):
            instruction_name = "process_data"
            instruction_type = InstructionType.TIMESERIES_OPERATION

            def __init__(self):
                self.call_count = 0

            def execute(self, data, cols=None, params=None):
                self.call_count += 1
                return {
                    "data": data,
                    "columns": cols,
                    "parameters": params,
                    "calls": self.call_count,
                }

        # Create instruction
        instruction = Instruction(
            type=InstructionType.TIMESERIES_OPERATION,
            operation="process_data",
            parameters={"threshold": 0.5},
            columns=["x", "y", "z"],
        )

        # Execute instruction
        test_data = {"values": [1, 2, 3]}
        result = execute_instruction(instruction, test_data)

        assert result["data"] == test_data
        assert result["columns"] == ["x", "y", "z"]
        assert result["parameters"] == {"threshold": 0.5}

    def test_multiple_instruction_types(self):
        """Test registering multiple instruction types."""
        @register_instruction
        class TimeOp(Operation):
            instruction_name = "timeseries"
            instruction_type = InstructionType.TIMESERIES_OPERATION

            def __init__(self):
                pass

            def execute(self, data, cols=None, params=None):
                return "timeseries_result"

        @register_instruction
        class FreqOp(Operation):
            instruction_name = "frequency"
            instruction_type = InstructionType.FREQUENCY_ANALYSIS

            def __init__(self):
                pass

            def execute(self, data, cols=None, params=None):
                return "frequency_result"

        @register_instruction
        class VisOp(Operation):
            instruction_name = "visualization"
            instruction_type = InstructionType.VISUALIZATION

            def __init__(self):
                pass

            def execute(self, data, cols=None, params=None):
                return "visualization_result"

        # Execute each instruction
        instr1 = Instruction(InstructionType.TIMESERIES_OPERATION, "timeseries", {})
        instr2 = Instruction(InstructionType.FREQUENCY_ANALYSIS, "frequency", {})
        instr3 = Instruction(InstructionType.VISUALIZATION, "visualization", {})

        result1 = execute_instruction(instr1, None)
        result2 = execute_instruction(instr2, None)
        result3 = execute_instruction(instr3, None)

        assert result1 == "timeseries_result"
        assert result2 == "frequency_result"
        assert result3 == "visualization_result"

    def test_instruction_with_complex_parameters(self):
        """Test instruction with complex nested parameters."""
        @register_instruction
        class ComplexOp(Operation):
            instruction_name = "complex"
            instruction_type = InstructionType.STATISTICS_ANALYSIS

            def __init__(self):
                pass

            def execute(self, data, cols=None, params=None):
                return params

        complex_params = {
            "method": "advanced",
            "config": {
                "level1": {
                    "level2": ["value1", "value2"],
                },
            },
            "options": [1, 2, 3],
        }

        instruction = Instruction(
            type=InstructionType.STATISTICS_ANALYSIS,
            operation="complex",
            parameters=complex_params,
        )

        result = execute_instruction(instruction, None)

        assert result == complex_params
        assert result["config"]["level1"]["level2"] == ["value1", "value2"]
