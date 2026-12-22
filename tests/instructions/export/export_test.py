"""
Pytest test suite for exporter.py module (ExportInterface).

This module contains comprehensive unit tests for the ExportInterface abstract base class,
testing all methods for correct behavior, error handling, and interface compliance.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock, call
from typing import Any
import tempfile
import os
from pathlib import Path

from dsp_pipeline.instructions.export.exporter import ExportInterface
from dsp_pipeline.data import DataInterface
from dsp_pipeline.instructions.instruction import InstructionType


# Concrete implementations for testing
class ConcreteExporter(ExportInterface):
    """Concrete implementation of ExportInterface for testing."""

    instruction_name = "test_exporter"

    def __init__(self):
        super().__init__()
        self.export_called = False
        self.last_data = None
        self.last_cols = None
        self.last_params = None
        self.export_count = 0

    def _export(self, data: DataInterface, cols: list[str], params: dict[str, Any]) -> None:
        """Implementation of abstract _export method."""
        self.export_called = True
        self.export_count += 1
        self.last_data = data
        self.last_cols = cols
        self.last_params = params


class FileExporter(ExportInterface):
    """Simulates a file-based exporter."""

    instruction_name = "file_exporter"

    def __init__(self):
        super().__init__()
        self.files_created = []

    def _export(self, data: DataInterface, cols: list[str], params: dict[str, Any]) -> None:
        """Export to file."""
        if "path" in params:
            path = params["path"]
            self.files_created.append(path)
            # Simulate file creation
            Path(path).parent.mkdir(parents=True, exist_ok=True)


class MultiFormatExporter(ExportInterface):
    """Supports multiple export formats."""

    instruction_name = "multi_format_exporter"

    def __init__(self):
        super().__init__()
        self.format_used = None

    def _export(self, data: DataInterface, cols: list[str], params: dict[str, Any]) -> None:
        """Export with format selection."""
        self.format_used = params.get("format", "csv")


@pytest.fixture
def sample_data_interface():
    """Create a sample DataInterface object."""
    data = {
        "col1": [1, 2, 3, 4, 5],
        "col2": [10, 20, 30, 40, 50],
        "col3": ["a", "b", "c", "d", "e"],
    }
    return DataInterface(
        id="test_export_data",
        metadata={"source": "test", "version": "1.0"},
        data=data,
        calibration_data=False,
    )


@pytest.fixture
def exporter():
    """Create a concrete exporter instance."""
    return ConcreteExporter()


@pytest.fixture
def file_exporter():
    """Create a file exporter instance."""
    return FileExporter()


@pytest.fixture
def multi_format_exporter():
    """Create a multi-format exporter instance."""
    return MultiFormatExporter()


@pytest.fixture
def temp_dir():
    """Create a temporary directory for file exports."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


class TestExportInterfaceBasics:
    """Tests for ExportInterface basic properties."""

    def test_export_interface_is_abstract(self):
        """Test that ExportInterface cannot be instantiated directly."""
        with pytest.raises(TypeError):
            ExportInterface()

    def test_export_interface_requires_export_method(self):
        """Test that ExportInterface requires _export implementation."""
        class IncompleteExporter(ExportInterface):
            instruction_name = "incomplete"

            def __init__(self):
                super().__init__()

        with pytest.raises(TypeError):
            IncompleteExporter()

    def test_concrete_exporter_can_be_instantiated(self):
        """Test that concrete implementation can be instantiated."""
        exporter = ConcreteExporter()
        assert exporter is not None
        assert isinstance(exporter, ExportInterface)

    def test_export_interface_inherits_from_operation(self):
        """Test that ExportInterface inherits from Operation."""
        from dsp_pipeline.instructions.instruction import Operation
        assert issubclass(ExportInterface, Operation)


class TestExportInstructionType:
    """Tests for ExportInterface instruction type."""

    def test_instruction_type_is_export(self, exporter):
        """Test that instruction_type is EXPORT."""
        assert exporter.instruction_type == InstructionType.EXPORT

    def test_instruction_type_class_level(self):
        """Test instruction_type at class level."""
        assert ExportInterface.instruction_type == InstructionType.EXPORT

    def test_instruction_name_attribute(self, exporter):
        """Test that instruction_name is defined."""
        assert hasattr(exporter, 'instruction_name')
        assert exporter.instruction_name == "test_exporter"


class TestExportExecuteMethod:
    """Tests for execute method basic functionality."""

    def test_execute_returns_data_interface(self, exporter, sample_data_interface):
        """Test that execute returns DataInterface."""
        params = {"path": "/test/path"}
        cols = ["col1", "col2"]
        result = exporter.execute(sample_data_interface, cols=cols, params=params)

        assert isinstance(result, DataInterface)
        assert result == sample_data_interface

    def test_execute_calls_export(self, exporter, sample_data_interface):
        """Test that execute calls _export."""
        params = {"path": "/test/path"}
        cols = ["col1"]
        exporter.execute(sample_data_interface, cols=cols, params=params)

        assert exporter.export_called is True

    def test_execute_passes_data_to_export(self, exporter, sample_data_interface):
        """Test that execute passes data to _export."""
        params = {"path": "/test/path"}
        cols = ["col1"]
        exporter.execute(sample_data_interface, cols=cols, params=params)

        assert exporter.last_data == sample_data_interface

    def test_execute_passes_columns_to_export(self, exporter, sample_data_interface):
        """Test that execute passes columns to _export."""
        cols = ["col1", "col2", "col3"]
        params = {"path": "/test/path"}
        exporter.execute(sample_data_interface, cols=cols, params=params)

        assert exporter.last_cols == cols

    def test_execute_passes_parameters_to_export(self, exporter, sample_data_interface):
        """Test that execute passes parameters to _export."""
        params = {"path": "/test/path", "format": "csv", "encoding": "utf-8"}
        cols = ["col1"]
        exporter.execute(sample_data_interface, cols=cols, params=params)

        assert exporter.last_params == params


class TestExportPathValidation:
    """Tests for path parameter validation."""

    def test_execute_with_missing_path_returns_data(self, exporter, sample_data_interface):
        """Test that missing path in params returns data without exporting."""
        params = {"format": "csv"}  # No path key
        cols = ["col1"]

        result = exporter.execute(sample_data_interface, cols=cols, params=params)

        assert result == sample_data_interface
        assert exporter.export_called is False

    def test_execute_with_none_params_returns_data(self, exporter, sample_data_interface):
        """Test that None params returns data without exporting."""
        cols = ["col1"]

        result = exporter.execute(sample_data_interface, cols=cols, params=None)

        assert result == sample_data_interface
        assert exporter.export_called is False

    def test_execute_with_empty_params_returns_data(self, exporter, sample_data_interface):
        """Test that empty params returns data without exporting."""
        params = {}  # No path key
        cols = ["col1"]

        result = exporter.execute(sample_data_interface, cols=cols, params=params)

        assert result == sample_data_interface
        assert exporter.export_called is False

    def test_execute_with_path_key_none_value_returns_data(self, exporter, sample_data_interface):
        """Test that path=None still triggers export (key exists)."""
        params = {"path": None}  # Key exists but value is None
        cols = ["col1"]

        result = exporter.execute(sample_data_interface, cols=cols, params=params)

        # Should export because 'path' key is present
        assert result == sample_data_interface
        assert exporter.export_called is True


class TestExportColumnsValidation:
    """Tests for columns parameter validation."""

    def test_execute_with_missing_columns_returns_data(self, exporter, sample_data_interface):
        """Test that missing cols returns data without exporting."""
        params = {"path": "/test/path"}

        result = exporter.execute(sample_data_interface, cols=None, params=params)

        assert result == sample_data_interface
        assert exporter.export_called is False

    def test_execute_with_empty_columns_returns_data(self, exporter, sample_data_interface):
        """Test that empty cols list returns data without exporting."""
        params = {"path": "/test/path"}
        cols = []

        result = exporter.execute(sample_data_interface, cols=cols, params=params)

        assert result == sample_data_interface

    def test_execute_with_single_column(self, exporter, sample_data_interface):
        """Test export with single column."""
        params = {"path": "/test/path"}
        cols = ["col1"]

        result = exporter.execute(sample_data_interface, cols=cols, params=params)

        assert exporter.export_called is True
        assert exporter.last_cols == cols

    def test_execute_with_multiple_columns(self, exporter, sample_data_interface):
        """Test export with multiple columns."""
        params = {"path": "/test/path"}
        cols = ["col1", "col2", "col3"]

        result = exporter.execute(sample_data_interface, cols=cols, params=params)

        assert exporter.export_called is True
        assert exporter.last_cols == cols


class TestExportParameterHandling:
    """Tests for parameter handling in export."""

    def test_execute_with_additional_parameters(self, exporter, sample_data_interface):
        """Test export with additional parameters beyond path."""
        params = {
            "path": "/test/path",
            "format": "csv",
            "encoding": "utf-8",
            "delimiter": ",",
            "include_header": True,
        }
        cols = ["col1"]

        exporter.execute(sample_data_interface, cols=cols, params=params)

        assert exporter.last_params == params

    def test_execute_with_nested_parameters(self, exporter, sample_data_interface):
        """Test export with nested parameter structures."""
        params = {
            "path": "/test/path",
            "options": {
                "compression": "gzip",
                "index": False,
                "columns": ["col1", "col2"],
            },
        }
        cols = ["col1"]

        exporter.execute(sample_data_interface, cols=cols, params=params)

        assert exporter.last_params == params
        assert exporter.last_params["options"]["compression"] == "gzip"

    def test_execute_with_special_characters_in_path(self, exporter, sample_data_interface):
        """Test export with special characters in path."""
        params = {
            "path": "/test/path with spaces/file-name_2024.csv",
            "format": "csv",
        }
        cols = ["col1"]

        exporter.execute(sample_data_interface, cols=cols, params=params)

        assert exporter.export_called is True
        assert "/path with spaces/" in exporter.last_params["path"]


class TestExportDataInterfaceHandling:
    """Tests for DataInterface handling."""

    def test_execute_preserves_data_interface(self, exporter, sample_data_interface):
        """Test that DataInterface is preserved after export."""
        original_id = sample_data_interface.id
        original_metadata = sample_data_interface.metadata
        original_data = sample_data_interface.time_data

        params = {"path": "/test/path"}
        cols = ["col1"]

        result = exporter.execute(sample_data_interface, cols=cols, params=params)

        assert result.id == original_id
        assert result.metadata == original_metadata
        assert result.time_data == original_data

    def test_execute_returns_same_object(self, exporter, sample_data_interface):
        """Test that same DataInterface object is returned."""
        params = {"path": "/test/path"}
        cols = ["col1"]

        result = exporter.execute(sample_data_interface, cols=cols, params=params)

        assert result is sample_data_interface

    def test_execute_with_empty_data_interface(self, exporter):
        """Test export with minimal DataInterface."""
        data = DataInterface(
            id="empty",
            metadata={},
            data={},
            calibration_data=False,
        )

        params = {"path": "/test/path"}
        cols = ["col1"]

        result = exporter.execute(data, cols=cols, params=params)

        assert isinstance(result, DataInterface)


class TestExportLogging:
    """Tests for logging behavior."""

    @patch('dsp_pipeline.instructions.export.exporter.log')
    def test_logs_error_when_path_missing(self, mock_log, exporter, sample_data_interface):
        """Test that error is logged when path is missing."""
        cols = ["col1"]
        params = {"format": "csv"}

        exporter.execute(sample_data_interface, cols=cols, params=params)

        mock_log.error.assert_called()
        error_call = mock_log.error.call_args
        assert "path" in error_call[0][1].lower() or "path" in str(error_call).lower()

    @patch('dsp_pipeline.instructions.export.exporter.log')
    def test_logs_error_when_columns_missing(self, mock_log, exporter, sample_data_interface):
        """Test that error is logged when columns are missing."""
        params = {"path": "/test/path"}

        exporter.execute(sample_data_interface, cols=None, params=params)

        mock_log.error.assert_called()
        error_call = mock_log.error.call_args
        assert "column" in error_call[0][1].lower() or "column" in str(error_call).lower()


class TestExportMultipleCalls:
    """Tests for multiple export calls."""

    def test_execute_called_multiple_times(self, exporter, sample_data_interface):
        """Test that execute can be called multiple times."""
        params = {"path": "/test/path"}
        cols = ["col1"]

        exporter.execute(sample_data_interface, cols=cols, params=params)
        exporter.execute(sample_data_interface, cols=cols, params=params)
        exporter.execute(sample_data_interface, cols=cols, params=params)

        assert exporter.export_count == 3

    def test_multiple_exports_with_different_paths(self, exporter, sample_data_interface):
        """Test exporting to different paths."""
        cols = ["col1"]

        params1 = {"path": "/path1"}
        exporter.execute(sample_data_interface, cols=cols, params=params1)

        params2 = {"path": "/path2"}
        exporter.execute(sample_data_interface, cols=cols, params=params2)

        assert exporter.export_count == 2
        assert exporter.last_params["path"] == "/path2"


class TestExportWithFileCreation:
    """Tests for file exporter functionality."""

    def test_file_exporter_creates_files(self, file_exporter, sample_data_interface, temp_dir):
        """Test that file exporter tracks file creation."""
        file_path = os.path.join(temp_dir, "export.csv")
        params = {"path": file_path}
        cols = ["col1", "col2"]

        file_exporter.execute(sample_data_interface, cols=cols, params=params)

        assert file_path in file_exporter.files_created

    def test_file_exporter_creates_subdirectories(self, file_exporter, sample_data_interface, temp_dir):
        """Test that file exporter creates subdirectories."""
        subdir_path = os.path.join(temp_dir, "subdir", "export.csv")
        params = {"path": subdir_path}
        cols = ["col1"]

        file_exporter.execute(sample_data_interface, cols=cols, params=params)

        assert subdir_path in file_exporter.files_created


class TestExportMultiFormat:
    """Tests for multi-format exporter."""

    def test_exports_with_format_selection(self, multi_format_exporter, sample_data_interface):
        """Test export with different format selections."""
        cols = ["col1"]

        # CSV export
        params_csv = {"path": "/test/data.csv", "format": "csv"}
        multi_format_exporter.execute(sample_data_interface, cols=cols, params=params_csv)
        assert multi_format_exporter.format_used == "csv"

        # JSON export
        params_json = {"path": "/test/data.json", "format": "json"}
        multi_format_exporter.execute(sample_data_interface, cols=cols, params=params_json)
        assert multi_format_exporter.format_used == "json"

    def test_default_format_when_not_specified(self, multi_format_exporter, sample_data_interface):
        """Test default format when format not specified."""
        cols = ["col1"]
        params = {"path": "/test/data"}

        multi_format_exporter.execute(sample_data_interface, cols=cols, params=params)

        assert multi_format_exporter.format_used == "csv"


class TestExportEdgeCases:
    """Tests for edge cases."""

    def test_execute_with_unicode_in_columns(self, exporter, sample_data_interface):
        """Test with unicode column names."""
        cols = ["tempÃ©rature", "æ—¥æ™‚", "Î±Î²Î³"]
        params = {"path": "/test/path"}

        exporter.execute(sample_data_interface, cols=cols, params=params)

        assert exporter.last_cols == cols

    def test_execute_with_unicode_in_path(self, exporter, sample_data_interface):
        """Test with unicode in path."""
        cols = ["col1"]
        params = {"path": "/test/è·¯å¾„/Ñ„Ð°Ð¹Ð».csv"}

        exporter.execute(sample_data_interface, cols=cols, params=params)

        assert exporter.export_called is True

    def test_execute_with_many_columns(self, exporter, sample_data_interface):
        """Test with many columns."""
        cols = [f"col_{i}" for i in range(1000)]
        params = {"path": "/test/path"}

        exporter.execute(sample_data_interface, cols=cols, params=params)

        assert len(exporter.last_cols) == 1000

    def test_execute_with_large_parameters(self, exporter, sample_data_interface):
        """Test with very large parameter dictionary."""
        cols = ["col1"]
        params = {
            "path": "/test/path",
            **{f"option_{i}": f"value_{i}" for i in range(100)},
        }

        exporter.execute(sample_data_interface, cols=cols, params=params)

        assert len(exporter.last_params) > 100


class TestExportInheritance:
    """Tests for inheritance and method resolution."""

    def test_exporter_has_execute_method(self, exporter):
        """Test that exporter has execute method."""
        assert hasattr(exporter, 'execute')
        assert callable(exporter.execute)

    def test_exporter_has_export_method(self, exporter):
        """Test that exporter has _export method."""
        assert hasattr(exporter, '_export')
        assert callable(exporter._export)

    def test_method_resolution_order(self):
        """Test method resolution order."""
        from dsp_pipeline.instructions.instruction import Operation

        mro = ConcreteExporter.__mro__

        # Check that ExportInterface comes before Operation
        export_interface_index = mro.index(ExportInterface)
        operation_index = mro.index(Operation)

        assert export_interface_index < operation_index


class TestExportIntegration:
    """Integration tests."""

    def test_full_export_workflow(self, sample_data_interface):
        """Test complete export workflow."""
        exporter = ConcreteExporter()

        params = {
            "path": "/export/data.csv",
            "format": "csv",
            "encoding": "utf-8",
        }
        cols = ["col1", "col2", "col3"]

        result = exporter.execute(sample_data_interface, cols=cols, params=params)

        assert isinstance(result, DataInterface)
        assert result == sample_data_interface
        assert exporter.export_called is True

    def test_multiple_exporters(self, sample_data_interface, tmp_path):
        """Test multiple exporter instances."""
        exporter1 = ConcreteExporter()
        exporter2 = FileExporter()

        params = {"path": str(tmp_path / "out" / "file.csv")}
        cols = ["col1"]

        result1 = exporter1.execute(sample_data_interface, cols=cols, params=params)
        result2 = exporter2.execute(sample_data_interface, cols=cols, params=params)

        assert result1 == sample_data_interface
        assert result2 == sample_data_interface
        assert exporter1.export_called
        assert len(exporter2.files_created) > 0

    def test_chained_exports(self, sample_data_interface, temp_dir):
        """Test chaining multiple exports."""
        exporter1 = ConcreteExporter()
        exporter2 = ConcreteExporter()

        params1 = {"path": os.path.join(temp_dir, "export1.csv")}
        params2 = {"path": os.path.join(temp_dir, "export2.csv")}
        cols = ["col1", "col2"]

        # First export
        data = exporter1.execute(sample_data_interface, cols=cols, params=params1)

        # Second export using result from first
        result = exporter2.execute(data, cols=cols, params=params2)

        assert result == sample_data_interface
        assert exporter1.export_count == 1
        assert exporter2.export_count == 1
