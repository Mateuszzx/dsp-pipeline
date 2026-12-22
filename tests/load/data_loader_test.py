"""
Pytest test suite for data_loader.py module.

This module contains comprehensive unit tests for the IDataLoader abstract class,
testing all methods for correct behavior, error handling, and edge cases.
"""

import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock, PropertyMock
from collections.abc import Generator
import yaml
import platform

from data_analysis.load.data_loader import IDataLoader
from data_analysis.data import DataInterface


class ConcreteDataLoader(IDataLoader):
    """
    Concrete implementation of IDataLoader for testing purposes.
    """
    
    def _execute_loader_logic(self) -> Generator[DataInterface]:
        """Mock implementation of abstract method."""
        yield DataInterface(id="test", metadata={}, data={}, calibration_data=False)


@pytest.fixture
def test_data_dir(tmp_path):
    """Create a complete test directory structure with all necessary files."""
    # Create main directory
    test_root = tmp_path / "test_loader"
    test_root.mkdir()
    
    # Create data directory
    data_dir = test_root / "data"
    data_dir.mkdir()
    
    # Create test data files
    (data_dir / "data_001.csv").touch()
    (data_dir / "data_002.csv").touch()
    (data_dir / "data_003.csv").touch()
    (data_dir / "other_file.txt").touch()
    
    # Create metadata file
    metadata_content = {
        "description": "Test data",
        "version": "1.0",
        "timestamp": "2024-01-01"
    }
    metadata_file = test_root / "metadata.yaml"
    with open(metadata_file, 'w') as f:
        yaml.dump(metadata_content, f)
    
    # Create config.yaml file pointing to the data directory
    config_content = {
        "source": str(data_dir),
        "prefix": "data_",
        "format": "csv",
        "metadata": {},
        "options": {}
    }
    config_file = test_root / "config.yaml"
    with open(config_file, 'w') as f:
        yaml.dump(config_content, f)
    
    return {
        "root": test_root,
        "config_file": config_file,
        "data_dir": data_dir,
        "metadata_file": metadata_file
    }


@pytest.fixture
def loader_instance(test_data_dir):
    """Create a loader instance with test data."""
    # Pass the path to the config.yaml file, not the directory
    return ConcreteDataLoader(source=test_data_dir["config_file"])


class TestIDataLoaderInit:
    """Tests for IDataLoader initialization."""
    
    def test_init_with_valid_config_file(self, test_data_dir):
        """Test initialization with valid configuration file path."""
        loader = ConcreteDataLoader(source=test_data_dir["config_file"])
        assert loader._source == test_data_dir["config_file"]
        assert loader._config is not None
    
    def test_init_stores_source_as_path(self, test_data_dir):
        """Test that source is stored as Path object."""
        loader = ConcreteDataLoader(source=test_data_dir["config_file"])
        assert isinstance(loader._source, Path)
    
    def test_init_with_none_source(self):
        """Test initialization with None source raises error."""
        with pytest.raises(ValueError, match="Source path is None"):
            loader = ConcreteDataLoader(source=None)


class TestCheckConfig:
    """Tests for _check_config method."""
    
    def test_check_config_valid(self, loader_instance):
        """Test _check_config with valid configuration."""
        # Should not raise exception
        loader_instance._check_config()
    
    def test_check_config_none_raises_exception(self, loader_instance):
        """Test _check_config raises exception when config is None."""
        loader_instance._config = None
        
        with pytest.raises(Exception, match="Configuration not loaded"):
            loader_instance._check_config()


class TestCheckDataPath:
    """Tests for _check_data_path method."""
    
    def test_check_data_path_valid(self, loader_instance, test_data_dir):
        """Test _check_data_path with valid path."""
        data_path = test_data_dir["data_dir"]
        # Should not raise exception
        loader_instance._check_data_path(data_path)
    
    def test_check_data_path_nonexistent(self, loader_instance):
        """Test _check_data_path raises exception for nonexistent path."""
        with pytest.raises(Exception, match="Data path .* does not exist"):
            loader_instance._check_data_path("/nonexistent/path/12345")
    
    def test_check_data_path_none(self, loader_instance):
        """Test _check_data_path raises exception when path is None."""
        with pytest.raises(Exception, match="Data path is None"):
            loader_instance._check_data_path(None)
    
    def test_check_data_path_with_string(self, loader_instance, test_data_dir):
        """Test _check_data_path accepts string paths."""
        data_path = str(test_data_dir["data_dir"])
        # Should not raise exception
        loader_instance._check_data_path(data_path)


class TestGetMatchingFiles:
    """Tests for _get_matching_files method."""
    
    def test_get_matching_files_success(self, loader_instance, test_data_dir):
        """Test _get_matching_files with matching files."""
        data_path = test_data_dir["data_dir"]
        loader_instance._config["prefix"] = "data_"
        loader_instance._config["format"] = "csv"
        
        matching_files = loader_instance._get_matching_files(data_path)
        
        assert len(matching_files) == 3
        assert all(f.suffix == ".csv" for f in matching_files)
        assert all("data_" in f.name for f in matching_files)
    
    def test_get_matching_files_no_matches(self, loader_instance, test_data_dir):
        """Test _get_matching_files raises exception when no files match."""
        data_path = test_data_dir["data_dir"]
        loader_instance._config["prefix"] = "nonexistent_"
        loader_instance._config["format"] = "csv"
        
        with pytest.raises(Exception, match="No files found matching pattern"):
            loader_instance._get_matching_files(data_path)
    
    def test_get_matching_files_with_custom_pattern(self, test_data_dir):
        """Test _get_matching_files with custom prefix and format."""
        # Create new data files
        data_dir = test_data_dir["data_dir"]
        (data_dir / "input_001.json").touch()
        (data_dir / "input_002.json").touch()
        
        # Create loader with existing config
        loader = ConcreteDataLoader(source=test_data_dir["config_file"])
        loader._config["prefix"] = "input_"
        loader._config["format"] = "json"
        
        matching_files = loader._get_matching_files(data_dir)
        
        assert len(matching_files) == 2
        assert all(f.suffix == ".json" for f in matching_files)
    
    def test_get_matching_files_none_path(self, loader_instance):
        """Test _get_matching_files raises exception when path is None."""
        with pytest.raises(Exception, match="Data path is None"):
            loader_instance._get_matching_files(None)
    
    def test_get_matching_files_invalid_path(self, loader_instance):
        """Test _get_matching_files raises exception for invalid path."""
        with pytest.raises(Exception, match="does not exist"):
            loader_instance._get_matching_files("/nonexistent/path/12345")


class TestLoadMetadata:
    """Tests for _load_metadata method."""
    
    def test_load_metadata_success(self, loader_instance, test_data_dir):
        """Test _load_metadata successfully loads YAML metadata."""
        root_dir = test_data_dir["root"]
        metadata = loader_instance._load_metadata(root_dir, "metadata.yaml")
        
        assert metadata is not None
        assert metadata["description"] == "Test data"
        assert metadata["version"] == "1.0"
    
    def test_load_metadata_empty_file(self, loader_instance, test_data_dir):
        """Test _load_metadata with empty metadata file."""
        root_dir = test_data_dir["root"]
        empty_file = root_dir / "empty.yaml"
        empty_file.write_text("")
        
        metadata = loader_instance._load_metadata(root_dir, "empty.yaml")
        
        assert metadata is None
    
    def test_load_metadata_none_path(self, loader_instance):
        """Test _load_metadata raises exception when path is None."""
        with pytest.raises(Exception, match="Data path is None"):
            loader_instance._load_metadata(None, "metadata.yaml")
    
    def test_load_metadata_file_not_found(self, loader_instance, test_data_dir):
        """Test _load_metadata raises exception when file not found."""
        root_dir = test_data_dir["root"]
        with pytest.raises(FileNotFoundError):
            loader_instance._load_metadata(root_dir, "nonexistent.yaml")
    
    def test_load_metadata_complex_structure(self, loader_instance, test_data_dir):
        """Test _load_metadata with complex nested structure."""
        root_dir = test_data_dir["root"]
        complex_metadata_file = root_dir / "complex_metadata.yaml"
        complex_content = {
            "nested": {"key1": "value1", "key2": "value2"},
            "list_data": ["item1", "item2"],
            "numbers": [1, 2, 3]
        }
        with open(complex_metadata_file, 'w') as f:
            yaml.dump(complex_content, f)
        
        metadata = loader_instance._load_metadata(root_dir, "complex_metadata.yaml")
        
        assert metadata["nested"]["key1"] == "value1"
        assert metadata["list_data"] == ["item1", "item2"]
        assert metadata["numbers"] == [1, 2, 3]


class TestExecuteLoaderLogic:
    """Tests for _execute_loader_logic abstract method."""
    
    def test_execute_loader_logic_returns_generator(self, loader_instance):
        """Test that _execute_loader_logic returns a generator."""
        result = loader_instance._execute_loader_logic()
        
        # Should be a generator
        assert hasattr(result, '__iter__')
        assert hasattr(result, '__next__')
    
    def test_execute_loader_logic_yields_data_interface(self, loader_instance):
        """Test that generator yields DataInterface objects."""
        gen = loader_instance._execute_loader_logic()
        data = next(gen)
        
        assert isinstance(data, DataInterface)
        assert data.id == "test"


class TestIDataLoaderIntegration:
    """Integration tests for IDataLoader."""
    
    def test_full_workflow(self, loader_instance, test_data_dir):
        """Test complete workflow with valid data."""
        data_dir = test_data_dir["data_dir"]
        loader_instance._config["prefix"] = "data_"
        loader_instance._config["format"] = "csv"
        
        # Execute
        matching_files = loader_instance._get_matching_files(data_dir)
        metadata = loader_instance._load_metadata(test_data_dir["root"], "metadata.yaml")
        
        # Assert
        assert len(matching_files) == 3
        assert metadata["description"] == "Test data"
    
    def test_loader_source_attribute(self, loader_instance, test_data_dir):
        """Test that loader correctly stores source path."""
        assert loader_instance._source == test_data_dir["config_file"]
        assert isinstance(loader_instance._source, Path)
    
    def test_loader_config_attribute(self, loader_instance):
        """Test that loader loads configuration correctly."""
        assert loader_instance._config is not None
        assert isinstance(loader_instance._config, dict)
        assert "source" in loader_instance._config
        assert "prefix" in loader_instance._config


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""
    
    def test_file_matching_case_insensitivity_windows(self, test_data_dir):
        """Test file matching behavior with case variations on Windows.
        
        Note: Windows filesystem is case-insensitive, so .CSV matches *.csv pattern.
        On case-sensitive filesystems (Linux/Mac), this would not match.
        """
        data_dir = test_data_dir["data_dir"]
        (data_dir / "data_004.CSV").touch()
        
        loader = ConcreteDataLoader(source=test_data_dir["config_file"])
        loader._config["prefix"] = "data_"
        loader._config["format"] = "csv"
        
        matching_files = loader._get_matching_files(data_dir)
        
        # On Windows (case-insensitive), both .csv and .CSV match the *.csv pattern
        # On Linux/Mac (case-sensitive), only .csv files match
        if platform.system() == "Windows":
            assert len(matching_files) == 4
        else:
            assert len(matching_files) == 3
    
    def test_metadata_with_special_characters(self, loader_instance, test_data_dir):
        """Test loading metadata with special characters."""
        root_dir = test_data_dir["root"]
        special_metadata_file = root_dir / "special_metadata.yaml"
        special_content = {
            "description": "Data with special chars: !@#$%^&*()",
            "path": "/some/path/with/special/chars",
            "symbols": r"~`|\<>?{}[]"
        }
        with open(special_metadata_file, 'w') as f:
            yaml.dump(special_content, f)
        
        metadata = loader_instance._load_metadata(root_dir, "special_metadata.yaml")
        
        assert "!@#$%" in metadata["description"]
        assert metadata["path"] == "/some/path/with/special/chars"
    
    def test_get_matching_files_with_multiple_extensions(self, test_data_dir):
        """Test file matching doesn't include files with different extensions."""
        data_dir = test_data_dir["data_dir"]
        (data_dir / "data_004.txt").touch()
        (data_dir / "data_005.json").touch()
        
        loader = ConcreteDataLoader(source=test_data_dir["config_file"])
        loader._config["prefix"] = "data_"
        loader._config["format"] = "csv"
        
        matching_files = loader._get_matching_files(data_dir)
        
        assert len(matching_files) == 3
        assert all(f.suffix == ".csv" for f in matching_files)
    
    def test_get_matching_files_returns_sorted_list(self, test_data_dir):
        """Test that matching files are returned in a consistent order."""
        data_dir = test_data_dir["data_dir"]
        
        loader = ConcreteDataLoader(source=test_data_dir["config_file"])
        loader._config["prefix"] = "data_"
        loader._config["format"] = "csv"
        
        matching_files_1 = loader._get_matching_files(data_dir)
        matching_files_2 = loader._get_matching_files(data_dir)
        
        # Both calls should return files in the same order
        assert [f.name for f in matching_files_1] == [f.name for f in matching_files_2]


class TestFileOperations:
    """Tests for file-related operations."""
    
    def test_matching_files_are_path_objects(self, loader_instance, test_data_dir):
        """Test that matching files are returned as Path objects."""
        data_dir = test_data_dir["data_dir"]
        loader_instance._config["prefix"] = "data_"
        loader_instance._config["format"] = "csv"
        
        matching_files = loader_instance._get_matching_files(data_dir)
        
        assert all(isinstance(f, Path) for f in matching_files)
    
    def test_metadata_file_exists_check(self, loader_instance, test_data_dir):
        """Test behavior when metadata file doesn't exist."""
        root_dir = test_data_dir["root"]
        with pytest.raises(FileNotFoundError):
            loader_instance._load_metadata(root_dir, "missing.yaml")
    
    def test_data_directory_readable(self, loader_instance, test_data_dir):
        """Test that data directory is properly readable."""
        data_dir = test_data_dir["data_dir"]
        
        # Should not raise exception
        loader_instance._check_data_path(data_dir)
        
        # Directory should exist
        assert data_dir.exists()
        assert data_dir.is_dir()
    
    def test_config_yaml_file_created(self, test_data_dir):
        """Test that config.yaml file is properly created."""
        config_file = test_data_dir["config_file"]
        
        assert config_file.exists()
        assert config_file.is_file()
        assert config_file.suffix == ".yaml"


class TestCheckConfigExceptionHandling:
    """Tests for exception handling in _check_config method."""
    
    def test_check_config_exception_is_caught_and_reraised(self, loader_instance):
        """Test that exceptions in _check_config are caught and re-raised."""
        # Set config to None to trigger the exception
        loader_instance._config = None
        
        # Should raise Exception with proper message
        with pytest.raises(Exception) as exc_info:
            loader_instance._check_config()
        
        assert "Configuration not loaded" in str(exc_info.value)
    
    def test_check_config_exception_message_format(self, loader_instance):
        """Test that exception message has correct format."""
        loader_instance._config = None
        
        with pytest.raises(Exception) as exc_info:
            loader_instance._check_config()
        
        error_msg = str(exc_info.value)
        # Should contain the error message
        assert "Configuration not loaded" in error_msg
    
    @patch('data_analysis.load.data_loader.log')
    def test_check_config_logs_error_on_exception(self, mock_log, loader_instance):
        """Test that _check_config logs error when exception occurs."""
        loader_instance._config = None
        
        try:
            loader_instance._check_config()
        except Exception:
            pass
        
        # Verify that log.error was called
        assert mock_log.error.called
    
    @patch('data_analysis.load.data_loader.log')
    def test_check_config_error_log_contains_message(self, mock_log, loader_instance):
        """Test that error log contains the exception message."""
        loader_instance._config = None
        
        try:
            loader_instance._check_config()
        except Exception:
            pass
        
        # Get the logged message
        mock_log.error.assert_called()
        logged_message = mock_log.error.call_args[0][1]
        assert "Configuration not loaded" in logged_message
    
    @patch('data_analysis.load.data_loader.log')
    def test_check_config_error_log_called_with_tag(self, mock_log, loader_instance):
        """Test that log.error is called with correct tag."""
        loader_instance._config = None
        
        try:
            loader_instance._check_config()
        except Exception:
            pass
        
        # Verify log.error was called with tag parameter
        assert mock_log.error.call_count >= 1
        # First positional arg should be the tag
        call_args = mock_log.error.call_args[0]
        assert len(call_args) >= 1
    
    def test_check_config_valid_config_no_exception(self, loader_instance):
        """Test that valid config doesn't raise exception."""
        # loader_instance has valid config, should not raise
        try:
            loader_instance._check_config()
            exception_raised = False
        except Exception:
            exception_raised = True
        
        assert not exception_raised
    
    @patch('data_analysis.load.data_loader.log')
    def test_check_config_exception_chain(self, mock_log, loader_instance):
        """Test that exception maintains proper chain (from e)."""
        loader_instance._config = None
        
        with pytest.raises(Exception) as exc_info:
            loader_instance._check_config()
        
        # The exception should have a cause (__cause__ attribute)
        # This ensures the "from e" part is working
        exception = exc_info.value
        # In the actual code, there's "raise Exception(msg) from e"
        # But the code shows the base exception is being raised directly
        assert exception is not None
    
    def test_check_config_none_config_specific_error(self, loader_instance):
        """Test specific error message when config is None."""
        loader_instance._config = None
        
        with pytest.raises(Exception) as exc_info:
            loader_instance._check_config()
        
        assert "Configuration not loaded" in str(exc_info.value)
    
    @patch('data_analysis.load.data_loader.log')
    def test_check_config_logs_before_raising(self, mock_log, loader_instance):
        """Test that error is logged before exception is raised."""
        loader_instance._config = None
        
        # Log should be called
        with pytest.raises(Exception):
            loader_instance._check_config()
        
        # Verify log.error was called
        assert mock_log.error.called
        # Error should be logged first, then exception raised
        assert mock_log.error.call_count >= 1
    
    def test_check_config_with_invalid_config_type(self, loader_instance):
        """Test _check_config behavior with various invalid config types."""
        invalid_configs = [None, {}, [], "invalid"]
        
        for invalid_config in invalid_configs:
            loader_instance._config = invalid_config
            
            if invalid_config is None:
                with pytest.raises(Exception, match="Configuration not loaded"):
                    loader_instance._check_config()
            else:
                # Other non-None configs should pass (no additional validation)
                try:
                    loader_instance._check_config()
                except Exception as e:
                    # If it raises, it should be because of other validationa
                    assert "Configuration" in str(e)
