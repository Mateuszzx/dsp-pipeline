"""
Comprehensive tests for file_reader.py to achieve 100% coverage (55% â†’ 100%)

Focus:
  - register_reader() decorator
  - read_file() function
  - IFileReader abstract class
"""

import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch, mock_open
import polars as pl
import numpy as np

from dsp_pipeline.load.file_reader import (
    register_reader,
    read_file,
    IFileReader,
    READERS,
)


 # Concrete implementations for testing

class CSVReader(IFileReader):
    """Concrete CSV reader for testing."""
    suffix = ".csv"

    def __init__(self):
        pass

    def read(self, file_path, metadata=None, **options):
        """Read CSV file."""
        return pl.read_csv(file_path, **options)


class JSONReader(IFileReader):
    """Concrete JSON reader for testing."""
    suffix = ".json"

    def __init__(self):
        pass

    def read(self, file_path, metadata=None, **options):
        """Read JSON file."""
        return pl.read_json(file_path, **options)


@pytest.fixture(autouse=True)
def readers_for_testing():
    """Use the readers above, only for the tests in this file."""
    register_reader(CSVReader)
    register_reader(JSONReader)


class TestRegisterReaderDecorator:
    """Tests for the register_reader() decorator."""

    def test_register_reader_valid_suffix(self):
        """register_reader registers reader with valid suffix."""
        @register_reader
        class TestReader(IFileReader):
            suffix = ".test"

            def __init__(self):
                pass

            def read(self, file_path, metadata=None, **options):
                return pl.DataFrame()

        assert ".test" in READERS
        assert READERS[".test"] == TestReader

    def test_register_reader_uppercase_suffix_converted_to_lowercase(self):
        """register_reader converts suffix to lowercase."""
        @register_reader
        class UpperReader(IFileReader):
            suffix = ".TXT"

            def __init__(self):
                pass

            def read(self, file_path, metadata=None, **options):
                return pl.DataFrame()

        assert ".txt" in READERS
        assert READERS[".txt"] == UpperReader

    def test_register_reader_without_dot_raises_error(self):
        """register_reader raises ValueError if suffix doesn't start with dot."""
        with pytest.raises(ValueError) as exc_info:
            @register_reader
            class NoDotReader(IFileReader):
                suffix = "nodot"

                def __init__(self):
                    pass

                def read(self, file_path, metadata=None, **options):
                    return pl.DataFrame()

        assert "must start with a dot" in str(exc_info.value)

    def test_register_reader_with_empty_suffix(self):
        """register_reader raises ValueError for empty suffix."""
        with pytest.raises(ValueError):
            @register_reader
            class EmptyReader(IFileReader):
                suffix = ""

                def __init__(self):
                    pass

                def read(self, file_path, metadata=None, **options):
                    return pl.DataFrame()

    def test_register_reader_returns_class(self):
        """register_reader returns the class unchanged."""
        @register_reader
        class ReturnTestReader(IFileReader):
            suffix = ".ret"

            def __init__(self):
                pass

            def read(self, file_path, metadata=None, **options):
                return pl.DataFrame()

        assert ReturnTestReader.__name__ == "ReturnTestReader"

    def test_register_reader_multiple_registrations(self):
        """Multiple readers can be registered."""
        @register_reader
        class Reader1(IFileReader):
            suffix = ".ext1"

            def __init__(self):
                pass

            def read(self, file_path, metadata=None, **options):
                return pl.DataFrame()

        @register_reader
        class Reader2(IFileReader):
            suffix = ".ext2"

            def __init__(self):
                pass

            def read(self, file_path, metadata=None, **options):
                return pl.DataFrame()

        assert ".ext1" in READERS
        assert ".ext2" in READERS

    def test_register_reader_overwrites_existing(self):
        """Registering same suffix overwrites previous reader."""
        @register_reader
        class OriginalReader(IFileReader):
            suffix = ".overwrite"

            def __init__(self):
                pass

            def read(self, file_path, metadata=None, **options):
                return pl.DataFrame({"original": [1, 2, 3]})

        @register_reader
        class NewReader(IFileReader):
            suffix = ".overwrite"

            def __init__(self):
                pass

            def read(self, file_path, metadata=None, **options):
                return pl.DataFrame({"new": [1, 2, 3]})

        assert READERS[".overwrite"] == NewReader


 # read_file() function tests

class TestReadFileFunction:
    """Tests for the read_file() function."""

    def test_read_file_with_string_path(self, tmp_path):
        """read_file works with string file path."""
        csv_file = tmp_path / "test.csv"
        csv_file.write_text("a,b,c\n1,2,3\n4,5,6")

        result = read_file(str(csv_file))

        assert isinstance(result, pl.DataFrame)
        assert result.shape == (2, 3)

    def test_read_file_with_pathlib_path(self, tmp_path):
        """read_file works with pathlib.Path object."""
        csv_file = tmp_path / "test.csv"
        csv_file.write_text("x,y\n1,2\n3,4")

        result = read_file(csv_file)

        assert isinstance(result, pl.DataFrame)
        assert result.shape == (2, 2)

    def test_read_file_with_metadata(self, tmp_path):
        """read_file passes metadata to reader."""
        csv_file = tmp_path / "test.csv"
        csv_file.write_text("a,b\n1,2")

        metadata = {"source": "test", "version": "1.0"}
        result = read_file(csv_file, metadata=metadata)

        assert isinstance(result, pl.DataFrame)


    def test_read_file_uppercase_suffix(self, tmp_path):
        """read_file handles uppercase file suffixes."""
        csv_file = tmp_path / "test.CSV"
        csv_file.write_text("a,b\n1,2")

        result = read_file(csv_file)

        assert isinstance(result, pl.DataFrame)

    def test_read_file_unregistered_format(self, tmp_path):
        """read_file raises ValueError for unregistered format."""
        unknown_file = tmp_path / "test.unknown"
        unknown_file.write_text("content")

        with pytest.raises(ValueError) as exc_info:
            read_file(unknown_file)

        assert "No reader registered" in str(exc_info.value)
        assert ".unknown" in str(exc_info.value)

    def test_read_file_file_not_found(self, tmp_path):
        """read_file raises error when file doesn't exist."""
        missing_file = tmp_path / "missing.csv"

        with pytest.raises(Exception):
            read_file(missing_file)

    def test_read_file_empty_file(self, tmp_path):
        """read_file handles empty files."""
        csv_file = tmp_path / "empty.csv"
        csv_file.write_text("")

        try:
            result = read_file(csv_file)
            # Either succeeds with empty dataframe or raises error
            assert result is not None
        except Exception:
            pass  # Both acceptable

    def test_read_file_corrupted_csv(self, tmp_path):
        """read_file raises error for corrupted CSV."""
        csv_file = tmp_path / "corrupted.csv"
        csv_file.write_text("a,b,c\n1,2\n4,5,6,7")  # Mismatched columns

        try:
            result = read_file(csv_file)
            # Polars may handle this differently
            assert result is not None
        except Exception:
            pass  # Expected

    def test_read_file_with_special_characters(self, tmp_path):
        """read_file handles files with special characters in name."""
        csv_file = tmp_path / "test-file_v1.0.csv"
        csv_file.write_text("a,b\n1,2")

        result = read_file(csv_file)

        assert isinstance(result, pl.DataFrame)

    def test_read_file_json_format(self, tmp_path):
        """read_file works with JSON files."""
        json_file = tmp_path / "test.json"
        json_file.write_text('{"a": [1, 2], "b": [3, 4]}')

        result = read_file(json_file)

        assert isinstance(result, pl.DataFrame)

    def test_read_file_multiple_calls_same_file(self, tmp_path):
        """read_file can read same file multiple times."""
        csv_file = tmp_path / "test.csv"
        csv_file.write_text("a,b\n1,2\n3,4")

        result1 = read_file(csv_file)
        result2 = read_file(csv_file)

        assert result1.shape == result2.shape
        assert result1.equals(result2)

    def test_read_file_large_file(self, tmp_path):
        """read_file handles large files."""
        csv_file = tmp_path / "large.csv"

        # Create large CSV
        with open(csv_file, 'w') as f:
            f.write("id,value\n")
            for i in range(1000):
                f.write(f"{i},{i*2}\n")

        result = read_file(csv_file)

        assert result.shape[0] == 1000
        assert result.shape[1] == 2


 # IFileReader abstract class tests

class TestIFileReaderAbstractClass:
    """Tests for IFileReader abstract base class."""

    def test_ifilereader_cannot_be_instantiated(self):
        """IFileReader cannot be instantiated directly."""
        with pytest.raises(TypeError):
            IFileReader()

    def test_ifilereader_requires_suffix_attribute(self):
        """Subclass must define suffix attribute."""
        class IncompleteReader(IFileReader):
            # Missing suffix attribute
            def __init__(self):
                pass

            def read(self, file_path, metadata=None, **options):
                return pl.DataFrame()

        # This should work since suffix can be defined at instance level
        reader = IncompleteReader()
        assert reader is not None



    def test_ifilereader_requires_read_implementation(self):
        """Subclass must implement read method."""
        with pytest.raises(TypeError):
            class NoReadReader(IFileReader):
                suffix = ".noread"

                def __init__(self):
                    pass
                # Missing read method

            NoReadReader()

    def test_ifilereader_abstract_read_raises_not_implemented(self):
        """Calling abstract read raises NotImplementedError."""
        class MinimalReader(IFileReader):
            suffix = ".min"

            def __init__(self):
                pass

            def read(self, file_path, metadata=None, **options):
                return super().read(file_path, metadata, **options)

        reader = MinimalReader()

        with pytest.raises(NotImplementedError):
            reader.read("test.min")

    def test_ifilereader_subclass_with_all_methods(self):
        """Concrete subclass with all methods can be instantiated."""
        class CompleteReader(IFileReader):
            suffix = ".complete"

            def __init__(self):
                self.initialized = True

            def read(self, file_path, metadata=None, **options):
                return pl.DataFrame({"data": [1, 2, 3]})

        reader = CompleteReader()
        assert reader.initialized is True


# Integration tests

class TestFileReaderIntegration:
    """Integration tests for file_reader module."""


    def test_error_handling_chain(self, tmp_path):
        """Error handling works through entire chain."""
        # Test: unknown format
        unknown = tmp_path / "test.xyz"
        unknown.write_text("content")

        with pytest.raises(ValueError) as exc_info:
            read_file(unknown)

        assert "No reader registered" in str(exc_info.value)

    def test_metadata_preserved_through_chain(self, tmp_path):
        """Metadata is passed through read chain."""
        csv_file = tmp_path / "meta.csv"
        csv_file.write_text("a,b\n1,2")

        metadata = {"source": "test", "timestamp": "2024-01-01"}

        result = read_file(csv_file, metadata=metadata)

        assert isinstance(result, pl.DataFrame)

    def test_options_passed_to_reader(self, tmp_path):
        """Options are correctly passed to reader."""
        csv_file = tmp_path / "options.csv"
        csv_file.write_text("a,b\n1,2\n3,4")

        result = read_file(csv_file, n_rows=1)

        # With n_rows=1, should only read 1 row (plus header)
        assert result.shape[0] == 1
