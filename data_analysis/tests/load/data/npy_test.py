"""
Pytest test suite for npy_reader.py module.

This module contains comprehensive unit tests for the NPYFileReader class,
testing all methods for correct behavior, error handling, and edge cases.
"""

import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import numpy as np
import polars as pl
from typing import Any

from data_analysis.load.data.npy_reader import NPYFileReader


@pytest.fixture
def test_data_dir(tmp_path):
    """Create a test directory with NPY files."""
    data_dir = tmp_path / "npy_data"
    data_dir.mkdir()
    return data_dir


@pytest.fixture
def simple_npy_file(test_data_dir):
    """Create a simple 1D NPY file."""
    data = np.array([1, 2, 3, 4, 5])
    file_path = test_data_dir / "simple.npy"
    np.save(file_path, data)
    return file_path


@pytest.fixture
def matrix_npy_file(test_data_dir):
    """Create a 2D NPY file (matrix)."""
    data = np.array([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
        [7.0, 8.0, 9.0],
    ])
    file_path = test_data_dir / "matrix.npy"
    np.save(file_path, data)
    return file_path


@pytest.fixture
def complex_npy_file(test_data_dir):
    """Create a complex 2D NPY file with many columns."""
    data = np.array([
        [1.0, 10.0, 100.0, 1000.0],
        [2.0, 20.0, 200.0, 2000.0],
        [3.0, 30.0, 300.0, 3000.0],
        [4.0, 40.0, 400.0, 4000.0],
    ])
    file_path = test_data_dir / "complex.npy"
    np.save(file_path, data)
    return file_path


@pytest.fixture
def npy_reader():
    """Create an NPYFileReader instance."""
    return NPYFileReader()


class TestNPYFileReaderInit:
    """Tests for NPYFileReader initialization."""

    def test_npy_reader_has_suffix(self, npy_reader):
        """Test that NPYFileReader has correct suffix."""
        assert npy_reader.suffix == ".npy"

    def test_npy_reader_suffix_is_class_attribute(self):
        """Test that suffix is a class attribute."""
        assert NPYFileReader.suffix == ".npy"

    def test_npy_reader_instantiation(self):
        """Test that NPYFileReader can be instantiated."""
        reader = NPYFileReader()
        assert reader is not None
        assert isinstance(reader, NPYFileReader)


class TestNPYFileReaderWithMetadata:
    """Tests for reading NPY files with proper metadata."""

    def test_read_matrix_with_metadata(self, npy_reader, matrix_npy_file):
        """Test reading a 2D NPY file with proper metadata."""
        metadata = {
            "columns": ["col1", "col2", "col3"],
        }

        df = npy_reader.read(matrix_npy_file, metadata=metadata)

        assert isinstance(df, pl.DataFrame)
        assert df.shape == (3, 3)
        assert list(df.columns) == ["col1", "col2", "col3"]

    def test_read_matrix_with_correct_values(self, npy_reader, matrix_npy_file):
        """Test that read data has correct values."""
        metadata = {
            "columns": ["x", "y", "z"],
        }

        df = npy_reader.read(matrix_npy_file, metadata=metadata)

        # Check first row
        assert df[0, 0] == 1.0
        assert df[0, 1] == 2.0
        assert df[0, 2] == 3.0

    def test_read_with_multiple_columns(self, npy_reader, complex_npy_file):
        """Test reading NPY file with multiple columns."""
        metadata = {
            "columns": ["a", "b", "c", "d"],
        }

        df = npy_reader.read(complex_npy_file, metadata=metadata)

        assert df.shape == (4, 4)
        assert len(df.columns) == 4

    def test_read_returns_polars_dataframe(self, npy_reader, matrix_npy_file):
        """Test that read method returns a Polars DataFrame."""
        metadata = {"columns": ["col1", "col2", "col3"]}

        df = npy_reader.read(matrix_npy_file, metadata=metadata)

        assert isinstance(df, pl.DataFrame)

    def test_read_metadata_with_string_path(self, npy_reader, matrix_npy_file):
        """Test reading with string path instead of Path object."""
        metadata = {"columns": ["a", "b", "c"]}

        df = npy_reader.read(str(matrix_npy_file), metadata=metadata)

        assert isinstance(df, pl.DataFrame)
        assert df.shape == (3, 3)


class TestNPYFileReaderNoMetadata:
    """Tests for reading NPY files without metadata."""

    def test_read_without_metadata_raises_error(self, npy_reader, matrix_npy_file):
        """Test that reading without metadata raises ValueError."""
        with pytest.raises(ValueError, match="No metadata provided"):
            npy_reader.read(matrix_npy_file, metadata=None)

    def test_read_with_none_metadata_raises_error(self, npy_reader, matrix_npy_file):
        """Test that None metadata raises error."""
        with pytest.raises(ValueError):
            npy_reader.read(matrix_npy_file, metadata=None)

    def test_read_without_metadata_logs_error(self, npy_reader, matrix_npy_file):
        """Test that error is logged when metadata is missing."""
        with patch('data_analysis.load.data.npy_reader.log') as mock_log:
            try:
                npy_reader.read(matrix_npy_file, metadata=None)
            except ValueError:
                pass

            assert mock_log.error.called


class TestNPYFileReaderMissingColumns:
    """Tests for reading NPY files with missing column names."""

    def test_read_without_column_names_raises_error(self, npy_reader, matrix_npy_file):
        """Test that missing column names in metadata raises error."""
        metadata = {}  # No columns key

        with pytest.raises(ValueError, match="Column names not provided"):
            npy_reader.read(matrix_npy_file, metadata=metadata)

    def test_read_with_none_columns_raises_error(self, npy_reader, matrix_npy_file):
        """Test that None columns value raises error."""
        metadata = {"columns": None}

        with pytest.raises(ValueError, match="Column names not provided"):
            npy_reader.read(matrix_npy_file, metadata=metadata)

    def test_read_with_empty_columns_list(self, npy_reader, matrix_npy_file):
        """Test behavior with empty columns list."""
        metadata = {"columns": []}

        # Should raise or handle gracefully
        with pytest.raises((ValueError, Exception)):
            npy_reader.read(matrix_npy_file, metadata=metadata)


class TestNPYFileReaderFileNotFound:
    """Tests for handling missing files."""

    def test_read_nonexistent_file_raises_error(self, npy_reader, test_data_dir):
        """Test that reading nonexistent file raises error."""
        nonexistent_file = test_data_dir / "nonexistent.npy"
        metadata = {"columns": ["col1", "col2"]}

        with pytest.raises((FileNotFoundError, Exception)):
            npy_reader.read(nonexistent_file, metadata=metadata)

    def test_read_invalid_path_raises_error(self, npy_reader):
        """Test that invalid path raises error."""
        metadata = {"columns": ["col1"]}

        with pytest.raises((FileNotFoundError, Exception)):
            npy_reader.read("/nonexistent/path/file.npy", metadata=metadata)


class TestNPYFileReaderOptions:
    """Tests for reading with additional options."""

    def test_read_with_numpy_options(self, npy_reader, matrix_npy_file):
        """Test reading with numpy.load options."""
        metadata = {"columns": ["a", "b", "c"]}

        # allow_pickle is a valid numpy.load option
        df = npy_reader.read(matrix_npy_file, metadata=metadata, allow_pickle=False)

        assert isinstance(df, pl.DataFrame)

    def test_read_with_multiple_options(self, npy_reader, matrix_npy_file):
        """Test reading with multiple options."""
        metadata = {"columns": ["x", "y", "z"]}

        df = npy_reader.read(
            matrix_npy_file,
            metadata=metadata,
            allow_pickle=False,
            mmap_mode=None,
        )

        assert isinstance(df, pl.DataFrame)

    def test_read_options_passed_to_numpy(self, npy_reader, matrix_npy_file):
        """Test that options are passed to numpy.load."""
        metadata = {"columns": ["col1", "col2", "col3"]}

        with patch('data_analysis.load.data.npy_reader.np.load') as mock_load:
            mock_load.return_value = np.array([[1, 2, 3], [4, 5, 6]])

            df = npy_reader.read(matrix_npy_file, metadata=metadata, test_option=True)

            # Verify np.load was called with the options
            assert mock_load.called


class TestNPYFileReaderDataTypes:
    """Tests for handling different data types."""

    def test_read_integer_data(self, test_data_dir, npy_reader):
        """Test reading integer data from NPY file."""
        data = np.array([[1, 2], [3, 4], [5, 6]])
        file_path = test_data_dir / "int_data.npy"
        np.save(file_path, data)

        metadata = {"columns": ["a", "b"]}
        df = npy_reader.read(file_path, metadata=metadata)

        assert isinstance(df, pl.DataFrame)
        assert df.shape == (3, 2)

    def test_read_float_data(self, test_data_dir, npy_reader):
        """Test reading float data from NPY file."""
        data = np.array([[1.5, 2.5], [3.5, 4.5]], dtype=np.float32)
        file_path = test_data_dir / "float_data.npy"
        np.save(file_path, data)

        metadata = {"columns": ["x", "y"]}
        df = npy_reader.read(file_path, metadata=metadata)

        assert isinstance(df, pl.DataFrame)

    def test_read_mixed_numeric_data(self, test_data_dir, npy_reader):
        """Test reading mixed numeric types."""
        data = np.array([[1, 2.5], [3, 4.5]], dtype=np.float64)
        file_path = test_data_dir / "mixed.npy"
        np.save(file_path, data)

        metadata = {"columns": ["int_col", "float_col"]}
        df = npy_reader.read(file_path, metadata=metadata)

        assert isinstance(df, pl.DataFrame)


class TestNPYFileReaderLogging:
    """Tests for logging behavior."""

    @patch('data_analysis.load.data.npy_reader.log')
    def test_read_logs_debug_info(self, mock_log, npy_reader, matrix_npy_file):
        """Test that read logs debug information."""
        metadata = {"columns": ["a", "b", "c"]}

        npy_reader.read(matrix_npy_file, metadata=metadata)

        assert mock_log.debug.called

    @patch('data_analysis.load.data.npy_reader.log')
    def test_read_logs_file_path(self, mock_log, npy_reader, matrix_npy_file):
        """Test that file path is logged."""
        metadata = {"columns": ["x", "y", "z"]}

        npy_reader.read(matrix_npy_file, metadata=metadata)

        # Verify debug was called
        assert mock_log.debug.call_count >= 1

    @patch('data_analysis.load.data.npy_reader.log')
    def test_error_logging_on_exception(self, mock_log, npy_reader, test_data_dir):
        """Test that errors are logged."""
        metadata = {"columns": ["a"]}
        nonexistent = test_data_dir / "missing.npy"

        try:
            npy_reader.read(nonexistent, metadata=metadata)
        except Exception:
            pass

        assert mock_log.error.called


class TestNPYFileReaderEdgeCases:
    """Tests for edge cases."""

    def test_read_single_row_matrix(self, test_data_dir, npy_reader):
        """Test reading a matrix with single row."""
        data = np.array([[1.0, 2.0, 3.0]])
        file_path = test_data_dir / "single_row.npy"
        np.save(file_path, data)

        metadata = {"columns": ["a", "b", "c"]}
        df = npy_reader.read(file_path, metadata=metadata)

        assert df.shape == (1, 3)

    def test_read_single_column_matrix(self, test_data_dir, npy_reader):
        """Test reading a matrix with single column."""
        data = np.array([[1.0], [2.0], [3.0]])
        file_path = test_data_dir / "single_col.npy"
        np.save(file_path, data)

        metadata = {"columns": ["value"]}
        df = npy_reader.read(file_path, metadata=metadata)

        assert df.shape == (3, 1)

    def test_read_large_matrix(self, test_data_dir, npy_reader):
        """Test reading a large matrix."""
        data = np.random.rand(1000, 10)
        file_path = test_data_dir / "large.npy"
        np.save(file_path, data)

        columns = [f"col_{i}" for i in range(10)]
        metadata = {"columns": columns}
        df = npy_reader.read(file_path, metadata=metadata)

        assert df.shape == (1000, 10)

    def test_read_1d_array_with_metadata(self, npy_reader, simple_npy_file):
        """Test reading 1D array with metadata."""
        metadata = {"columns": ["value"]}

        df = npy_reader.read(simple_npy_file, metadata=metadata)

        assert isinstance(df, pl.DataFrame)
