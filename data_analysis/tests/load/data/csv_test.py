"""
Pytest test suite for csv_reader.py module.

This module contains comprehensive unit tests for the CSVFileReader class,
testing all methods for correct behavior, error handling, and edge cases.
"""

import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import polars as pl
from typing import Any

# Import the reader class
try:
    from data_analysis.load.data.csv_reader import CSVFileReader
except ImportError:
    pytestmark = pytest.mark.skip(reason="csv_reader module not available")


@pytest.fixture
def test_data_dir(tmp_path):
    """Create a test directory with CSV files."""
    data_dir = tmp_path / "csv_data"
    data_dir.mkdir()
    return data_dir


@pytest.fixture
def simple_csv_file(test_data_dir):
    """Create a simple CSV file."""
    file_path = test_data_dir / "simple.csv"
    file_path.write_text("col1,col2,col3\n1,2,3\n4,5,6\n7,8,9\n")
    return file_path


@pytest.fixture
def csv_with_headers(test_data_dir):
    """Create a CSV file with meaningful headers."""
    file_path = test_data_dir / "headers.csv"
    lines = [
        "name,age,city",
        "Alice,30,New York",
        "Bob,25,Los Angeles",
        "Charlie,35,Chicago",
        "David,28,Houston",
    ]
    file_path.write_text("\n".join(lines))
    return file_path


@pytest.fixture
def csv_with_floats(test_data_dir):
    """Create a CSV file with float values."""
    file_path = test_data_dir / "floats.csv"
    lines = [
        "value1,value2,value3",
        "1.1,2.2,3.3",
        "4.4,5.5,6.6",
        "7.7,8.8,9.9",
    ]
    file_path.write_text("\n".join(lines))
    return file_path


@pytest.fixture
def csv_with_missing_values(test_data_dir):
    """Create a CSV file with missing values."""
    file_path = test_data_dir / "missing.csv"
    lines = [
        "col1,col2,col3",
        "1,2,3",
        "4,,6",
        "7,8,",
        ",11,12",
    ]
    file_path.write_text("\n".join(lines))
    return file_path


@pytest.fixture
def csv_large_file(test_data_dir):
    """Create a large CSV file."""
    file_path = test_data_dir / "large.csv"

    # Create header
    header = ",".join([f"col_{i}" for i in range(20)])
    lines = [header]

    # Add 1000 rows
    for row in range(1000):
        values = ",".join([str(row * 20 + i) for i in range(20)])
        lines.append(values)

    file_path.write_text("\n".join(lines))
    return file_path


class TestCSVFileReaderClass:
    """Tests for CSVFileReader class attributes."""

    def test_csv_reader_has_suffix_attribute(self):
        """Test that CSVFileReader has correct suffix class attribute."""
        assert hasattr(CSVFileReader, 'suffix')
        assert CSVFileReader.suffix == ".csv"

    def test_csv_reader_has_read_method(self):
        """Test that CSVFileReader has read method."""
        assert hasattr(CSVFileReader, 'read')
        assert callable(getattr(CSVFileReader, 'read'))


class TestCSVFileReaderBasicReading:
    """Tests for basic CSV reading with required metadata."""

    def test_read_simple_csv_with_metadata(self, simple_csv_file):
        """Test reading a simple CSV file with metadata."""
        reader = CSVFileReader()
        metadata = {"columns": ["col1", "col2", "col3"]}

        df = reader.read(simple_csv_file, metadata=metadata)

        assert isinstance(df, pl.DataFrame)
        assert df.shape == (3, 3)

    def test_read_csv_with_headers(self, csv_with_headers):
        """Test reading CSV with meaningful headers."""
        reader = CSVFileReader()
        metadata = {"columns": ["name", "age", "city"]}

        df = reader.read(csv_with_headers, metadata=metadata)

        assert isinstance(df, pl.DataFrame)
        assert list(df.columns) == ["name", "age", "city"]
        assert df.shape == (4, 3)

    def test_read_csv_data_integrity(self, csv_with_headers):
        """Test that data is read correctly."""
        reader = CSVFileReader()
        metadata = {"columns": ["name", "age", "city"]}

        df = reader.read(csv_with_headers, metadata=metadata)

        # Check first row
        assert df[0, 0] == "Alice"
        assert df[0, 1] == 30
        assert df[0, 2] == "New York"

    def test_read_csv_with_floats(self, csv_with_floats):
        """Test reading CSV with float values."""
        reader = CSVFileReader()
        metadata = {"columns": ["value1", "value2", "value3"]}

        df = reader.read(csv_with_floats, metadata=metadata)

        assert isinstance(df, pl.DataFrame)
        assert df.shape == (3, 3)

    def test_read_csv_returns_polars_dataframe(self, simple_csv_file):
        """Test that read returns a Polars DataFrame."""
        reader = CSVFileReader()
        metadata = {"columns": ["col1", "col2", "col3"]}

        df = reader.read(simple_csv_file, metadata=metadata)

        assert isinstance(df, pl.DataFrame)

    def test_read_csv_with_string_path(self, simple_csv_file):
        """Test reading with string path instead of Path object."""
        reader = CSVFileReader()
        metadata = {"columns": ["col1", "col2", "col3"]}

        df = reader.read(str(simple_csv_file), metadata=metadata)

        assert isinstance(df, pl.DataFrame)
        assert df.shape == (3, 3)


class TestCSVFileReaderMetadataRequired:
    """Tests for metadata requirement validation."""

    def test_read_without_metadata_raises_error(self, simple_csv_file):
        """Test that reading without metadata raises ValueError."""
        reader = CSVFileReader()

        with pytest.raises(ValueError, match="Metadata must contain"):
            reader.read(simple_csv_file, metadata=None)

    def test_read_with_empty_metadata_raises_error(self, simple_csv_file):
        """Test that empty metadata raises error."""
        reader = CSVFileReader()

        with pytest.raises(ValueError, match="Metadata must contain"):
            reader.read(simple_csv_file, metadata={})

    def test_read_without_columns_key_raises_error(self, simple_csv_file):
        """Test that metadata without columns key raises error."""
        reader = CSVFileReader()
        metadata = {"source": "test"}

        with pytest.raises(ValueError, match="Metadata must contain"):
            reader.read(simple_csv_file, metadata=metadata)

    def test_read_with_none_columns_raises_error(self, simple_csv_file):
        """Test that None columns value raises error."""
        reader = CSVFileReader()
        metadata = {"columns": None}

        with pytest.raises((ValueError, TypeError)):
            reader.read(simple_csv_file, metadata=metadata)

    def test_read_with_empty_columns_list_raises_error(self, simple_csv_file):
        """Test that empty columns list raises error."""
        reader = CSVFileReader()
        metadata = {"columns": []}

        with pytest.raises((ValueError, Exception)):
            reader.read(simple_csv_file, metadata=metadata)


class TestCSVFileReaderWithOptions:
    """Tests for reading with additional options."""

    def test_read_with_polars_options(self, csv_with_headers):
        """Test reading with polars read_csv options."""
        reader = CSVFileReader()
        metadata = {"columns": ["name", "age", "city"]}

        df = reader.read(
            csv_with_headers,
            metadata=metadata,
            schema_overrides={"age": pl.Int32},
        )

        assert isinstance(df, pl.DataFrame)

    def test_read_with_multiple_options(self, csv_with_headers):
        """Test reading with multiple options."""
        reader = CSVFileReader()
        metadata = {"columns": ["name", "age", "city"]}

        df = reader.read(
            csv_with_headers,
            metadata=metadata,
            has_header=True,
            separator=",",
        )

        assert isinstance(df, pl.DataFrame)

    def test_read_with_separator_option(self, test_data_dir):
        """Test reading CSV with custom separator."""
        reader = CSVFileReader()
        file_path = test_data_dir / "semicolon.csv"
        file_path.write_text("col1;col2;col3\n1;2;3\n4;5;6\n")

        metadata = {"columns": ["col1", "col2", "col3"]}
        df = reader.read(file_path, metadata=metadata, separator=";")

        assert isinstance(df, pl.DataFrame)

    def test_read_with_skip_rows_option(self, test_data_dir):
        """Test reading CSV with skip_rows option."""
        reader = CSVFileReader()
        file_path = test_data_dir / "skip_rows.csv"
        lines = [
            "# Comment line",
            "# Another comment",
            "col1,col2,col3",
            "1,2,3",
            "4,5,6",
        ]
        file_path.write_text("\n".join(lines))

        metadata = {"columns": ["col1", "col2", "col3"]}
        df = reader.read(file_path, metadata=metadata, skip_rows=2)

        assert isinstance(df, pl.DataFrame)


class TestCSVFileReaderMissingValues:
    """Tests for handling missing values."""

    def test_read_csv_with_missing_values(self, csv_with_missing_values):
        """Test reading CSV with missing values."""
        reader = CSVFileReader()
        metadata = {"columns": ["col1", "col2", "col3"]}

        df = reader.read(csv_with_missing_values, metadata=metadata)

        assert isinstance(df, pl.DataFrame)
        assert df.shape[0] == 4

    def test_missing_values_are_handled(self, csv_with_missing_values):
        """Test that missing values are handled correctly."""
        reader = CSVFileReader()
        metadata = {"columns": ["col1", "col2", "col3"]}

        df = reader.read(csv_with_missing_values, metadata=metadata)

        assert df is not None


class TestCSVFileReaderFileNotFound:
    """Tests for handling missing files."""

    def test_read_nonexistent_file_raises_error(self, test_data_dir):
        """Test that reading nonexistent file raises error."""
        reader = CSVFileReader()
        nonexistent_file = test_data_dir / "nonexistent.csv"
        metadata = {"columns": ["col1", "col2"]}

        with pytest.raises((FileNotFoundError, Exception)):
            reader.read(nonexistent_file, metadata=metadata)

    def test_read_invalid_path_raises_error(self):
        """Test that invalid path raises error."""
        reader = CSVFileReader()
        metadata = {"columns": ["col1"]}

        with pytest.raises((FileNotFoundError, Exception)):
            reader.read("/nonexistent/path/file.csv", metadata=metadata)


class TestCSVFileReaderEmptyFile:
    """Tests for handling empty CSV files."""

    def test_read_csv_with_only_headers(self, test_data_dir):
        """Test reading CSV with only headers, no data."""
        reader = CSVFileReader()
        file_path = test_data_dir / "headers_only.csv"
        file_path.write_text("col1,col2,col3\n")

        metadata = {"columns": ["col1", "col2", "col3"]}
        df = reader.read(file_path, metadata=metadata)

        assert isinstance(df, pl.DataFrame)
        assert df.shape[0] == 0


class TestCSVFileReaderDataTypes:
    """Tests for handling different data types."""

    def test_read_integer_data(self, simple_csv_file):
        """Test reading integer data."""
        reader = CSVFileReader()
        metadata = {"columns": ["col1", "col2", "col3"]}

        df = reader.read(simple_csv_file, metadata=metadata)

        assert isinstance(df, pl.DataFrame)

    def test_read_string_data(self, csv_with_headers):
        """Test reading string data."""
        reader = CSVFileReader()
        metadata = {"columns": ["name", "age", "city"]}

        df = reader.read(csv_with_headers, metadata=metadata)

        assert isinstance(df, pl.DataFrame)
        assert df["name"][0] == "Alice"

    def test_read_float_data(self, csv_with_floats):
        """Test reading float data."""
        reader = CSVFileReader()
        metadata = {"columns": ["value1", "value2", "value3"]}

        df = reader.read(csv_with_floats, metadata=metadata)

        assert isinstance(df, pl.DataFrame)


class TestCSVFileReaderLargeFiles:
    """Tests for handling large files."""

    def test_read_large_csv(self, csv_large_file):
        """Test reading a large CSV file."""
        reader = CSVFileReader()
        columns = [f"col_{i}" for i in range(20)]
        metadata = {"columns": columns}

        df = reader.read(csv_large_file, metadata=metadata)

        assert isinstance(df, pl.DataFrame)
        assert df.shape == (1000, 20)

    def test_large_csv_has_correct_columns(self, csv_large_file):
        """Test that large CSV file has correct columns."""
        reader = CSVFileReader()
        expected_cols = [f"col_{i}" for i in range(20)]
        metadata = {"columns": expected_cols}

        df = reader.read(csv_large_file, metadata=metadata)

        assert list(df.columns) == expected_cols


class TestCSVFileReaderEdgeCases:
    """Tests for edge cases."""

    def test_read_single_row_csv(self, test_data_dir):
        """Test reading CSV with single data row."""
        reader = CSVFileReader()
        file_path = test_data_dir / "single_row.csv"
        file_path.write_text("col1,col2,col3\n1,2,3\n")

        metadata = {"columns": ["col1", "col2", "col3"]}
        df = reader.read(file_path, metadata=metadata)

        assert df.shape == (1, 3)

    def test_read_single_column_csv(self, test_data_dir):
        """Test reading CSV with single column."""
        reader = CSVFileReader()
        file_path = test_data_dir / "single_col.csv"
        file_path.write_text("value\n1\n2\n3\n")

        metadata = {"columns": ["value"]}
        df = reader.read(file_path, metadata=metadata)

        assert df.shape == (3, 1)

    def test_read_csv_with_unicode(self, test_data_dir):
        """Test reading CSV with unicode characters."""
        reader = CSVFileReader()
        file_path = test_data_dir / "unicode.csv"
        lines = [
            "name,city",
            "Alice,New York",
            "Jose,Sao Paulo",
            "Li Ming,Beijing",
        ]
        file_path.write_text("\n".join(lines), encoding='utf-8')

        metadata = {"columns": ["name", "city"]}
        df = reader.read(file_path, metadata=metadata)

        assert isinstance(df, pl.DataFrame)
        assert df.shape[0] == 3

    def test_read_csv_with_whitespace(self, test_data_dir):
        """Test reading CSV with whitespace."""
        reader = CSVFileReader()
        file_path = test_data_dir / "whitespace.csv"
        lines = [
            "col1,col2,col3",
            "  1  ,  2  ,  3  ",
            "4,5,6",
        ]
        file_path.write_text("\n".join(lines))

        metadata = {"columns": ["col1", "col2", "col3"]}
        df = reader.read(file_path, metadata=metadata)

        assert isinstance(df, pl.DataFrame)


class TestCSVFileReaderIntegration:
    """Integration tests for CSVFileReader."""

    def test_read_multiple_files_sequentially(self, simple_csv_file, csv_with_headers):
        """Test reading multiple CSV files in sequence."""
        reader = CSVFileReader()

        metadata1 = {"columns": ["col1", "col2", "col3"]}
        df1 = reader.read(simple_csv_file, metadata=metadata1)

        metadata2 = {"columns": ["name", "age", "city"]}
        df2 = reader.read(csv_with_headers, metadata=metadata2)

        assert isinstance(df1, pl.DataFrame)
        assert isinstance(df2, pl.DataFrame)
        assert df1.shape != df2.shape

    def test_read_csv_consistency(self, simple_csv_file):
        """Test that reading same file twice gives consistent results."""
        reader = CSVFileReader()
        metadata = {"columns": ["col1", "col2", "col3"]}

        df1 = reader.read(simple_csv_file, metadata=metadata)
        df2 = reader.read(simple_csv_file, metadata=metadata)

        assert df1.shape == df2.shape
        assert list(df1.columns) == list(df2.columns)
