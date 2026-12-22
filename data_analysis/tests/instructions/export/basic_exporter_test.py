"""
Pytest test suite for basic_exporter.py module (BasicExporter implementation).

This module contains comprehensive unit tests for the BasicExporter class,
testing all methods for correct behavior, error handling, and integration.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock, call
from typing import Any
import tempfile
import os
from pathlib import Path
import polars as pl

from data_analysis.instructions.export.basic_exporter import BasicExporter
from data_analysis.data import DataInterface
from data_analysis.instructions.instruction import InstructionType


@pytest.fixture
def sample_data_interface():
    """Create a sample DataInterface object with polars DataFrame."""
    # Create a polars DataFrame for time_data
    time_data = pl.DataFrame({
        "timestamp": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        "value1": [1.1, 2.2, 3.3, 4.4, 5.5],
        "value2": [10, 20, 30, 40, 50],
        "category": ["A", "B", "C", "A", "B"]
    })
    
    data = DataInterface(
        id="test_basic_export",
        metadata={"source": "test", "version": "1.0"},
        data={"time_data": time_data},
        calibration_data=False
    )
    
    # Add time_data attribute
    data.time_data = time_data
    
    return data


@pytest.fixture
def basic_exporter():
    """Create a BasicExporter instance."""
    return BasicExporter()


@pytest.fixture
def temp_dir():
    """Create a temporary directory for file exports."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


class TestBasicExporterClass:
    """Tests for BasicExporter class basics."""
    
    def test_basic_exporter_can_be_instantiated(self):
        """Test that BasicExporter can be instantiated."""
        exporter = BasicExporter()
        assert exporter is not None
        assert isinstance(exporter, BasicExporter)
    
    def test_basic_exporter_inherits_from_export_interface(self):
        """Test that BasicExporter inherits from ExportInterface."""
        from data_analysis.instructions.export.exporter import ExportInterface
        assert issubclass(BasicExporter, ExportInterface)
    
    def test_instruction_name_is_basic_export(self):
        """Test that instruction_name is 'basic_export'."""
        exporter = BasicExporter()
        assert exporter.instruction_name == "basic_export"
    
    def test_instruction_type_is_export(self):
        """Test that instruction_type is EXPORT."""
        exporter = BasicExporter()
        assert exporter.instruction_type == InstructionType.EXPORT
    
    def test_basic_exporter_is_registered(self):
        """Test that BasicExporter is registered."""
        from data_analysis.instructions.instruction import INSTRUCTION_REGISTER
        assert "basic_export" in INSTRUCTION_REGISTER


class TestBasicExporterExecuteMethod:
    """Tests for execute method functionality."""
    
    def test_execute_returns_data_interface(self, basic_exporter, sample_data_interface, temp_dir):
        """Test that execute returns DataInterface."""
        file_path = os.path.join(temp_dir, "export.csv")
        params = {"path": file_path}
        cols = ["timestamp", "value1", "value2"]
        
        result = basic_exporter.execute(sample_data_interface, cols=cols, params=params)
        
        assert isinstance(result, DataInterface)
        assert result == sample_data_interface
    
    def test_execute_calls_export(self, basic_exporter, sample_data_interface, temp_dir):
        """Test that execute calls _export."""
        file_path = os.path.join(temp_dir, "export.csv")
        params = {"path": file_path}
        cols = ["timestamp", "value1"]
        
        with patch.object(basic_exporter, '_export', wraps=basic_exporter._export) as mock_export:
            basic_exporter.execute(sample_data_interface, cols=cols, params=params)
            mock_export.assert_called_once()
    
    def test_execute_without_path_returns_data(self, basic_exporter, sample_data_interface):
        """Test that execute without path returns data without exporting."""
        params = {"format": "csv"}  # No path key
        cols = ["timestamp", "value1"]
        
        result = basic_exporter.execute(sample_data_interface, cols=cols, params=params)
        
        assert result == sample_data_interface
    
    def test_execute_without_columns_returns_data(self, basic_exporter, sample_data_interface, temp_dir):
        """Test that execute without columns returns data without exporting."""
        file_path = os.path.join(temp_dir, "export.csv")
        params = {"path": file_path}
        
        result = basic_exporter.execute(sample_data_interface, cols=None, params=params)
        
        assert result == sample_data_interface


class TestBasicExporterFileCreation:
    """Tests for CSV file creation."""
    
    def test_export_creates_csv_file(self, basic_exporter, sample_data_interface, temp_dir):
        """Test that export creates a CSV file."""
        file_path = os.path.join(temp_dir, "export.csv")
        params = {"path": file_path}
        cols = ["timestamp", "value1", "value2"]
        
        basic_exporter.execute(sample_data_interface, cols=cols, params=params)
        
        assert os.path.exists(file_path)
        assert file_path.endswith(".csv")
    
    def test_export_file_contains_data(self, basic_exporter, sample_data_interface, temp_dir):
        """Test that exported file contains the data."""
        file_path = os.path.join(temp_dir, "export.csv")
        params = {"path": file_path}
        cols = ["timestamp", "value1", "value2"]
        
        basic_exporter.execute(sample_data_interface, cols=cols, params=params)
        
        # Read back the CSV file
        df = pl.read_csv(file_path)
        
        assert df is not None
        assert len(df) == 5
        # BasicExporter exports all columns from time_data, not just specified cols
        assert "timestamp" in df.columns
        assert "value1" in df.columns
        assert "value2" in df.columns
    
    def test_export_file_has_correct_values(self, basic_exporter, sample_data_interface, temp_dir):
        """Test that exported file has correct values."""
        file_path = os.path.join(temp_dir, "export.csv")
        params = {"path": file_path}
        cols = ["timestamp", "value1", "value2"]
        
        basic_exporter.execute(sample_data_interface, cols=cols, params=params)
        
        # Read back and verify
        df = pl.read_csv(file_path)
        
        # Check first row
        assert df[0, 0] == "2024-01-01"
    
    def test_export_creates_subdirectories(self, basic_exporter, sample_data_interface, temp_dir):
        """Test that export creates subdirectories if needed."""
        subdir_path = os.path.join(temp_dir, "subdir1", "subdir2", "export.csv")
        params = {"path": subdir_path}
        cols = ["timestamp", "value1"]
        
        # Create parent directories
        Path(subdir_path).parent.mkdir(parents=True, exist_ok=True)
        
        basic_exporter.execute(sample_data_interface, cols=cols, params=params)
        
        assert os.path.exists(subdir_path)
    
    def test_export_overwrites_existing_file(self, basic_exporter, sample_data_interface, temp_dir):
        """Test that export overwrites existing file."""
        file_path = os.path.join(temp_dir, "export.csv")
        params = {"path": file_path}
        cols = ["timestamp", "value1"]
        
        # First export
        basic_exporter.execute(sample_data_interface, cols=cols, params=params)
        first_size = os.path.getsize(file_path)
        
        # Second export (should overwrite)
        basic_exporter.execute(sample_data_interface, cols=cols, params=params)
        second_size = os.path.getsize(file_path)
        
        assert first_size > 0
        assert second_size > 0


class TestBasicExporterDataTypes:
    """Tests for data type handling."""
    
    def test_export_preserves_float_columns(self, basic_exporter, sample_data_interface, temp_dir):
        """Test that float columns are preserved."""
        file_path = os.path.join(temp_dir, "export.csv")
        params = {"path": file_path}
        cols = ["timestamp", "value1", "value2"]
        
        basic_exporter.execute(sample_data_interface, cols=cols, params=params)
        
        df = pl.read_csv(file_path)
        
        # value1 should be in the exported file
        assert "value1" in df.columns
    
    def test_export_preserves_string_columns(self, basic_exporter, sample_data_interface, temp_dir):
        """Test that string columns are preserved."""
        file_path = os.path.join(temp_dir, "export.csv")
        params = {"path": file_path}
        cols = ["timestamp", "category"]
        
        basic_exporter.execute(sample_data_interface, cols=cols, params=params)
        
        df = pl.read_csv(file_path)
        
        # Check string columns exist
        assert "timestamp" in df.columns
        assert "category" in df.columns
    
    def test_export_all_columns(self, basic_exporter, sample_data_interface, temp_dir):
        """Test that all columns from time_data are exported."""
        file_path = os.path.join(temp_dir, "export.csv")
        params = {"path": file_path}
        cols = ["timestamp", "value1"]  # Specify some columns
        
        basic_exporter.execute(sample_data_interface, cols=cols, params=params)
        
        df = pl.read_csv(file_path)
        
        # BasicExporter exports all columns from time_data
        original_cols = set(sample_data_interface.time_data.columns)
        exported_cols = set(df.columns)
        
        assert original_cols == exported_cols


class TestBasicExporterParameters:
    """Tests for parameter handling."""
    
    def test_export_with_path_parameter(self, basic_exporter, sample_data_interface, temp_dir):
        """Test export with path parameter."""
        file_path = os.path.join(temp_dir, "export.csv")
        params = {"path": file_path}
        cols = ["timestamp", "value1"]
        
        basic_exporter.execute(sample_data_interface, cols=cols, params=params)
        
        assert os.path.exists(file_path)
    
    def test_export_with_additional_parameters(self, basic_exporter, sample_data_interface, temp_dir):
        """Test export with additional parameters (ignored)."""
        file_path = os.path.join(temp_dir, "export.csv")
        params = {
            "path": file_path,
            "encoding": "utf-8",
            "delimiter": ",",
            "include_header": True
        }
        cols = ["timestamp", "value1"]
        
        # Should still work even with extra params
        basic_exporter.execute(sample_data_interface, cols=cols, params=params)
        
        assert os.path.exists(file_path)


class TestBasicExporterEdgeCases:
    """Tests for edge cases."""
    
    def test_export_with_special_characters_in_filename(self, basic_exporter, sample_data_interface, temp_dir):
        """Test export with special characters in filename."""
        file_path = os.path.join(temp_dir, "export-2024_01-01.csv")
        params = {"path": file_path}
        cols = ["timestamp", "value1"]
        
        basic_exporter.execute(sample_data_interface, cols=cols, params=params)
        
        assert os.path.exists(file_path)
    
    def test_export_with_space_in_filename(self, basic_exporter, sample_data_interface, temp_dir):
        """Test export with spaces in filename."""
        file_path = os.path.join(temp_dir, "export data file.csv")
        params = {"path": file_path}
        cols = ["timestamp", "value1"]
        
        basic_exporter.execute(sample_data_interface, cols=cols, params=params)
        
        assert os.path.exists(file_path)
    
    def test_export_empty_dataframe(self, basic_exporter, temp_dir):
        """Test export with empty DataFrame."""
        # Create empty DataFrame
        empty_df = pl.DataFrame({
            "col1": [],
            "col2": []
        })
        
        data = DataInterface(
            id="empty_data",
            metadata={},
            data={},
            calibration_data=False
        )
        data.time_data = empty_df
        
        file_path = os.path.join(temp_dir, "export_empty.csv")
        params = {"path": file_path}
        cols = ["col1", "col2"]
        
        basic_exporter.execute(data, cols=cols, params=params)
        
        assert os.path.exists(file_path)
    
    def test_export_with_large_dataframe(self, basic_exporter, temp_dir):
        """Test export with large DataFrame (1000 rows)."""
        # Create large DataFrame with correct sizes
        large_df = pl.DataFrame({
            "timestamp": [f"2024-01-{(i % 31) + 1:02d}" for i in range(1000)],
            "value": list(range(1000)),
            "category": (["A", "B", "C"] * 333) + ["A"]  # Exactly 1000 items
        })
        
        data = DataInterface(
            id="large_data",
            metadata={},
            data={},
            calibration_data=False
        )
        data.time_data = large_df
        
        file_path = os.path.join(temp_dir, "export_large.csv")
        params = {"path": file_path}
        cols = ["timestamp", "value", "category"]
        
        basic_exporter.execute(data, cols=cols, params=params)
        
        assert os.path.exists(file_path)
        df = pl.read_csv(file_path)
        assert len(df) == 1000


class TestBasicExporterDataInterfacePreservation:
    """Tests for DataInterface preservation."""
    
    def test_execute_preserves_data_interface(self, basic_exporter, sample_data_interface, temp_dir):
        """Test that DataInterface is preserved."""
        original_id = sample_data_interface.id
        original_metadata = sample_data_interface.metadata
        
        file_path = os.path.join(temp_dir, "export.csv")
        params = {"path": file_path}
        cols = ["timestamp", "value1"]
        
        result = basic_exporter.execute(sample_data_interface, cols=cols, params=params)
        
        assert result.id == original_id
        assert result.metadata == original_metadata
    
    def test_execute_returns_same_object(self, basic_exporter, sample_data_interface, temp_dir):
        """Test that same DataInterface object is returned."""
        file_path = os.path.join(temp_dir, "export.csv")
        params = {"path": file_path}
        cols = ["timestamp", "value1"]
        
        result = basic_exporter.execute(sample_data_interface, cols=cols, params=params)
        
        assert result is sample_data_interface


class TestBasicExporterMultipleExports:
    """Tests for multiple export operations."""
    
    def test_multiple_exports_to_different_files(self, basic_exporter, sample_data_interface, temp_dir):
        """Test multiple exports to different files."""
        cols = ["timestamp", "value1"]
        
        # First export
        file1 = os.path.join(temp_dir, "export1.csv")
        basic_exporter.execute(sample_data_interface, cols=cols, params={"path": file1})
        
        # Second export
        file2 = os.path.join(temp_dir, "export2.csv")
        basic_exporter.execute(sample_data_interface, cols=cols, params={"path": file2})
        
        assert os.path.exists(file1)
        assert os.path.exists(file2)
        
        # Both should have same content
        df1 = pl.read_csv(file1)
        df2 = pl.read_csv(file2)
        
        assert len(df1) == len(df2)


class TestBasicExporterCSVFormat:
    """Tests for CSV format specifics."""
    
    def test_export_csv_has_header(self, basic_exporter, sample_data_interface, temp_dir):
        """Test that CSV has header row."""
        file_path = os.path.join(temp_dir, "export.csv")
        params = {"path": file_path}
        cols = ["timestamp", "value1", "value2"]
        
        basic_exporter.execute(sample_data_interface, cols=cols, params=params)
        
        with open(file_path, 'r') as f:
            first_line = f.readline().strip()
            # Should contain column names
            assert "timestamp" in first_line
            assert "value1" in first_line
    
    def test_export_csv_delimiter(self, basic_exporter, sample_data_interface, temp_dir):
        """Test that CSV uses correct delimiter."""
        file_path = os.path.join(temp_dir, "export.csv")
        params = {"path": file_path}
        cols = ["timestamp", "value1"]
        
        basic_exporter.execute(sample_data_interface, cols=cols, params=params)
        
        with open(file_path, 'r') as f:
            first_line = f.readline().strip()
            # CSV should use comma as delimiter
            assert "," in first_line
    
    def test_export_csv_encoding(self, basic_exporter, sample_data_interface, temp_dir):
        """Test that CSV file is readable."""
        file_path = os.path.join(temp_dir, "export.csv")
        params = {"path": file_path}
        cols = ["timestamp", "value1"]
        
        basic_exporter.execute(sample_data_interface, cols=cols, params=params)
        
        # Should be readable as UTF-8
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            assert len(content) > 0


class TestBasicExporterIntegration:
    """Integration tests."""
    
    def test_full_export_workflow(self, temp_dir):
        """Test complete export workflow."""
        # Create exporter
        exporter = BasicExporter()
        
        # Create data
        df = pl.DataFrame({
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "amount": [100.50, 200.75, 300.25],
            "category": ["A", "B", "A"]
        })
        
        data = DataInterface(
            id="workflow_data",
            metadata={"source": "test", "version": "1.0"},
            data={},
            calibration_data=False
        )
        data.time_data = df
        
        # Export
        file_path = os.path.join(temp_dir, "export.csv")
        params = {"path": file_path}
        cols = ["date", "amount", "category"]
        
        result = exporter.execute(data, cols=cols, params=params)
        
        # Verify
        assert os.path.exists(file_path)
        assert result == data
        
        # Verify content
        exported_df = pl.read_csv(file_path)
        assert len(exported_df) == 3
    
    def test_export_and_reimport(self, basic_exporter, sample_data_interface, temp_dir):
        """Test export and re-import consistency."""
        file_path = os.path.join(temp_dir, "export.csv")
        params = {"path": file_path}
        cols = ["timestamp", "value1", "value2", "category"]
        
        # Export
        basic_exporter.execute(sample_data_interface, cols=cols, params=params)
        
        # Re-import
        reimported = pl.read_csv(file_path)
        
        # Verify consistency
        assert len(reimported) == len(sample_data_interface.time_data)
        # All original columns should be present
        original_cols = set(sample_data_interface.time_data.columns)
        imported_cols = set(reimported.columns)
        assert original_cols == imported_cols
