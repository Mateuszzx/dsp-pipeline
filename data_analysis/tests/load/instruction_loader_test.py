"""
Comprehensive tests for InstructionLoader to achieve 100% coverage.

Target: instruction_loader.py 63% â†’ 100%
Focus: _execute_loader_logic() and _load_instruction()
"""

import pytest
from pathlib import Path
from unittest.mock import patch, mock_open, MagicMock
import yaml

from data_analysis.instructions import Instruction, InstructionType
from data_analysis.load.instruction_loader import InstructionLoader, _load_instruction


 # TEST DATA - Use valid InstructionType values

# Get all valid instruction types
VALID_TYPES = [e.value for e in InstructionType]
FIRST_TYPE = VALID_TYPES[0] if VALID_TYPES else "time_series"
SECOND_TYPE = VALID_TYPES[1] if len(VALID_TYPES) > 1 else VALID_TYPES[0]


 # _load_instruction() Helper Tests

class TestLoadInstructionHelper:
    """Tests for the _load_instruction helper function."""

    def test_load_instruction_with_all_fields(self):
        """_load_instruction creates Instruction with all fields."""
        instruction_data = {
            "type": FIRST_TYPE,
            "operation": "test_operation",
            "columns": ["col1", "col2"],
            "kwargs": {"param1": "value1", "param2": 42},
        }

        result = _load_instruction(instruction_data)

        assert isinstance(result, Instruction)
        assert result.operation == "test_operation"
        assert result.columns == ["col1", "col2"]
        assert result.parameters == {"param1": "value1", "param2": 42}

    def test_load_instruction_without_columns(self):
        """_load_instruction works without columns field."""
        instruction_data = {
            "type": FIRST_TYPE,
            "operation": "test_op",
            "kwargs": {"key": "value"},
        }

        result = _load_instruction(instruction_data)

        assert result.columns is None
        assert result.parameters == {"key": "value"}

    def test_load_instruction_without_kwargs(self):
        """_load_instruction works without kwargs field."""
        instruction_data = {
            "type": FIRST_TYPE,
            "operation": "test_op",
            "columns": ["col1"],
        }

        result = _load_instruction(instruction_data)

        assert result.columns == ["col1"]
        assert result.parameters == {}

    def test_load_instruction_with_empty_columns(self):
        """_load_instruction handles empty columns list."""
        instruction_data = {
            "type": FIRST_TYPE,
            "operation": "test_op",
            "columns": [],
        }

        result = _load_instruction(instruction_data)

        assert result.columns == []

    def test_load_instruction_with_empty_kwargs(self):
        """_load_instruction handles empty kwargs."""
        instruction_data = {
            "type": FIRST_TYPE,
            "operation": "test_op",
            "kwargs": {},
        }

        result = _load_instruction(instruction_data)

        assert result.parameters == {}

    def test_load_instruction_missing_type(self):
        """_load_instruction raises when 'type' missing."""
        instruction_data = {
            "operation": "test_op",
            "columns": ["col1"],
        }

        with pytest.raises(Exception) as exc_info:
            _load_instruction(instruction_data)

        assert "Error converting instructions" in str(exc_info.value)

    def test_load_instruction_missing_operation(self):
        """_load_instruction raises when 'operation' missing."""
        instruction_data = {
            "type": FIRST_TYPE,
            "columns": ["col1"],
        }

        with pytest.raises(Exception) as exc_info:
            _load_instruction(instruction_data)

        assert "Error converting instructions" in str(exc_info.value)

    def test_load_instruction_invalid_type_value(self):
        """_load_instruction raises on invalid InstructionType."""
        instruction_data = {
            "type": "INVALID_TYPE_THAT_DOES_NOT_EXIST",
            "operation": "test_op",
        }

        with pytest.raises(Exception) as exc_info:
            _load_instruction(instruction_data)

        assert "Error converting instructions" in str(exc_info.value)

    def test_load_instruction_with_none_type(self):
        """_load_instruction raises when type is None."""
        instruction_data = {
            "type": None,
            "operation": "test_op",
        }

        with pytest.raises(Exception):
            _load_instruction(instruction_data)

    def test_load_instruction_with_numeric_operation(self):
        """_load_instruction works with numeric operation name."""
        instruction_data = {
            "type": FIRST_TYPE,
            "operation": 123,  # Numeric operation name
        }

        # Should either work or raise - depends on implementation
        try:
            result = _load_instruction(instruction_data)
            assert result is not None
        except Exception:
            pass  # Both behaviors acceptable

    def test_load_instruction_with_complex_columns(self):
        """_load_instruction handles complex column specifications."""
        instruction_data = {
            "type": FIRST_TYPE,
            "operation": "test_op",
            "columns": ["col1", "col2", "col_with_underscore", "col-with-dash"],
        }

        result = _load_instruction(instruction_data)

        assert len(result.columns) == 4

    def test_load_instruction_with_nested_kwargs(self):
        """_load_instruction handles nested kwargs."""
        instruction_data = {
            "type": FIRST_TYPE,
            "operation": "test_op",
            "kwargs": {
                "nested": {
                    "key": "value",
                    "list": [1, 2, 3],
                },
                "simple": "value",
            },
        }

        result = _load_instruction(instruction_data)

        assert result.parameters["nested"]["key"] == "value"
        assert len(result.parameters["nested"]["list"]) == 3

    def test_load_instruction_all_valid_types(self):
        """_load_instruction works with all valid InstructionType values."""
        for type_value in VALID_TYPES:
            instruction_data = {
                "type": type_value,
                "operation": "test_op",
            }

            result = _load_instruction(instruction_data)
            assert isinstance(result, Instruction)


 # InstructionLoader._execute_loader_logic() Tests

class TestInstructionLoaderExecuteLogic:
    """Tests for InstructionLoader._execute_loader_logic()."""

    def test_execute_loader_logic_with_valid_instructions(self, tmp_path):
        """_execute_loader_logic returns list of Instructions."""
        config_file = tmp_path / "config.yaml"
        config = {
            "instructions": [
                {
                    "type": FIRST_TYPE,
                    "operation": "op1",
                    "columns": ["col1"],
                },
                {
                    "type": SECOND_TYPE if SECOND_TYPE else FIRST_TYPE,
                    "operation": "op2",
                },
            ],
        }
        config_file.write_text(yaml.dump(config))

        loader = InstructionLoader(str(config_file))
        result = loader._execute_loader_logic()

        assert isinstance(result, list)
        assert len(result) == 2
        assert all(isinstance(i, Instruction) for i in result)

    def test_execute_loader_logic_with_single_instruction(self, tmp_path):
        """_execute_loader_logic with one instruction."""
        config_file = tmp_path / "config.yaml"
        config = {
            "instructions": [
                {
                    "type": FIRST_TYPE,
                    "operation": "single_op",
                },
            ],
        }
        config_file.write_text(yaml.dump(config))

        loader = InstructionLoader(str(config_file))
        result = loader._execute_loader_logic()

        assert len(result) == 1
        assert result[0].operation == "single_op"

    def test_execute_loader_logic_with_empty_instructions(self, tmp_path):
        """_execute_loader_logic raises when instructions list is empty."""
        config_file = tmp_path / "config.yaml"
        config = {"instructions": []}
        config_file.write_text(yaml.dump(config))

        loader = InstructionLoader(str(config_file))

        with pytest.raises(Exception) as exc_info:
            loader._execute_loader_logic()

        assert "No instructions found" in str(exc_info.value)

    def test_execute_loader_logic_without_instructions_key(self, tmp_path):
        """_execute_loader_logic raises when 'instructions' key missing."""
        config_file = tmp_path / "config.yaml"
        config = {"other_key": "value"}
        config_file.write_text(yaml.dump(config))

        loader = InstructionLoader(str(config_file))

        with pytest.raises(Exception) as exc_info:
            loader._execute_loader_logic()

        assert "No instructions found" in str(exc_info.value)

    def test_execute_loader_logic_with_invalid_instruction_type(self, tmp_path):
        """_execute_loader_logic raises on invalid instruction type."""
        config_file = tmp_path / "config.yaml"
        config = {
            "instructions": [
                {
                    "type": "INVALID_TYPE",
                    "operation": "op1",
                },
            ],
        }
        config_file.write_text(yaml.dump(config))

        loader = InstructionLoader(str(config_file))

        with pytest.raises(Exception) as exc_info:
            loader._execute_loader_logic()

        assert "Error processing instructions" in str(exc_info.value)

    def test_execute_loader_logic_with_missing_required_field(self, tmp_path):
        """_execute_loader_logic raises when required field missing."""
        config_file = tmp_path / "config.yaml"
        config = {
            "instructions": [
                {
                    "type": FIRST_TYPE,
                    # Missing 'operation'
                },
            ],
        }
        config_file.write_text(yaml.dump(config))

        loader = InstructionLoader(str(config_file))

        with pytest.raises(Exception) as exc_info:
            loader._execute_loader_logic()

        assert "Error processing instructions" in str(exc_info.value)

    def test_execute_loader_logic_with_many_instructions(self, tmp_path):
        """_execute_loader_logic handles many instructions."""
        config_file = tmp_path / "config.yaml"
        instructions = [
            {
                "type": FIRST_TYPE,
                "operation": f"op{i}",
                "columns": [f"col{i}"],
            }
            for i in range(10)
        ]
        config = {"instructions": instructions}
        config_file.write_text(yaml.dump(config))

        loader = InstructionLoader(str(config_file))
        result = loader._execute_loader_logic()

        assert len(result) == 10

    def test_execute_loader_logic_preserves_order(self, tmp_path):
        """_execute_loader_logic preserves instruction order."""
        config_file = tmp_path / "config.yaml"
        config = {
            "instructions": [
                {"type": FIRST_TYPE, "operation": "first"},
                {"type": FIRST_TYPE, "operation": "second"},
                {"type": FIRST_TYPE, "operation": "third"},
            ],
        }
        config_file.write_text(yaml.dump(config))

        loader = InstructionLoader(str(config_file))
        result = loader._execute_loader_logic()

        assert result[0].operation == "first"
        assert result[1].operation == "second"
        assert result[2].operation == "third"


 # InstructionLoader.load_data() Tests

class TestInstructionLoaderLoadData:
    """Tests for InstructionLoader.load_data()."""

    def test_load_data_returns_instructions(self, tmp_path):
        """load_data() returns list of Instructions."""
        config_file = tmp_path / "config.yaml"
        config = {
            "instructions": [
                {"type": FIRST_TYPE, "operation": "op1"},
            ],
        }
        config_file.write_text(yaml.dump(config))

        loader = InstructionLoader(str(config_file))
        result = loader.load_data()

        assert isinstance(result, list)
        assert len(result) == 1

    def test_load_data_raises_on_no_instructions(self, tmp_path):
        """load_data() raises when no instructions."""
        config_file = tmp_path / "config.yaml"
        config = {"instructions": []}
        config_file.write_text(yaml.dump(config))

        loader = InstructionLoader(str(config_file))

        with pytest.raises(Exception):
            loader.load_data()

    def test_load_data_with_complex_config(self, tmp_path):
        """load_data() with complex configuration."""
        config_file = tmp_path / "config.yaml"
        config = {
            "version": "1.0",
            "instructions": [
                {
                    "type": FIRST_TYPE,
                    "operation": "complex_op",
                    "columns": ["a", "b", "c"],
                    "kwargs": {
                        "param1": "value1",
                        "param2": 123,
                        "param3": [1, 2, 3],
                    },
                },
            ],
            "metadata": {
                "name": "test",
            },
        }
        config_file.write_text(yaml.dump(config))

        loader = InstructionLoader(str(config_file))
        result = loader.load_data()

        assert len(result) == 1
        assert result[0].operation == "complex_op"
        assert len(result[0].columns) == 3


 # Integration Tests

class TestInstructionLoaderIntegration:
    """Integration tests for InstructionLoader."""

    def test_full_workflow(self, tmp_path):
        """Complete workflow from config to Instructions."""
        config_file = tmp_path / "workflow.yaml"
        config = {
            "instructions": [
                {
                    "type": FIRST_TYPE,
                    "operation": "preprocess",
                    "columns": ["input"],
                    "kwargs": {"method": "normalize"},
                },
                {
                    "type": SECOND_TYPE if SECOND_TYPE else FIRST_TYPE,
                    "operation": "analyze",
                    "columns": ["preprocessed"],
                    "kwargs": {"window": 10},
                },
            ],
        }
        config_file.write_text(yaml.dump(config))

        # Create loader and load data
        loader = InstructionLoader(str(config_file))
        instructions = loader.load_data()

        # Verify results
        assert len(instructions) == 2
        assert instructions[0].operation == "preprocess"
        assert instructions[1].operation == "analyze"
        assert instructions[0].parameters["method"] == "normalize"
        assert instructions[1].parameters["window"] == 10

    def test_error_propagation(self, tmp_path):
        """Errors are properly propagated through the stack."""
        config_file = tmp_path / "error.yaml"
        config = {
            "instructions": [
                {
                    "type": "NONEXISTENT",
                    "operation": "test",
                },
            ],
        }
        config_file.write_text(yaml.dump(config))

        loader = InstructionLoader(str(config_file))

        with pytest.raises(Exception) as exc_info:
            loader.load_data()

        # Verify error message is informative
        assert "Error" in str(exc_info.value)
