"""
Tests for data_analysis.data module.

Tests cover:
- DataInterface base class
- CalibrationDataInterface subclass
- Module exports via __init__.py
"""

import pytest
import polars as pl
from typing import Any

from data_analysis.data import DataInterface, CalibrationDataInterface


# --- Concrete implementation for testing abstract DataInterface ---
class ConcreteDataInterface(DataInterface):
    """Concrete implementation of abstract DataInterface for testing."""
    
    def load_data(self, *args, **kwargs) -> None:
        """Simple implementation of abstract method."""
        pass


# --- Tests for DataInterface ---
class TestDataInterface:
    """Test suite for DataInterface base class."""

    def test_init_with_minimal_params(self):
        """Test initialization with required parameters only."""
        interface = ConcreteDataInterface(
            id="test_id",
            metadata={"key": "value"}
        )
        
        assert interface.id == "test_id"
        assert interface.metadata == {"key": "value"}
        assert interface.calibration_data is False
        assert interface.time_data is None
        assert interface.frequency_data is None
        assert interface.time_frequency_data is None
        assert interface.statistics_data is None

    def test_init_with_all_params(self):
        """Test initialization with all parameters."""
        data = pl.DataFrame({"col": [1, 2, 3]})
        metadata = {"name": "test", "version": "1.0"}
        
        interface = ConcreteDataInterface(
            id="test_id",
            metadata=metadata,
            data=data,
            calibration_data=True
        )
        
        assert interface.id == "test_id"
        assert interface.metadata == metadata
        assert interface.calibration_data is True
        assert interface.time_data is data

    def test_time_data_property_setter_getter(self):
        """Test time_data property getter and setter."""
        interface = ConcreteDataInterface(
            id="test_id",
            metadata={}
        )
        
        data = pl.DataFrame({"time": [1, 2, 3], "value": [10, 20, 30]})
        interface.time_data = data
        
        assert interface.time_data is data
        assert interface.time_data.shape == (3, 2)

    def test_frequency_data_property_setter_getter(self):
        """Test frequency_data property getter and setter."""
        interface = ConcreteDataInterface(
            id="test_id",
            metadata={}
        )
        
        assert interface.frequency_data is None
        
        data = pl.DataFrame({"freq": [1, 2, 3]})
        interface.frequency_data = data
        
        assert interface.frequency_data is data

    def test_time_frequency_data_property_setter_getter(self):
        """Test time_frequency_data property getter and setter."""
        interface = ConcreteDataInterface(
            id="test_id",
            metadata={}
        )
        
        assert interface.time_frequency_data is None
        
        data = pl.DataFrame({"time": [1, 2], "freq": [10, 20]})
        interface.time_frequency_data = data
        
        assert interface.time_frequency_data is data

    def test_statistics_data_property_setter_getter(self):
        """Test statistics_data property getter and setter."""
        interface = ConcreteDataInterface(
            id="test_id",
            metadata={}
        )
        
        assert interface.statistics_data is None
        
        data = pl.DataFrame({"mean": [5.0], "std": [2.0]})
        interface.statistics_data = data
        
        assert interface.statistics_data is data

    def test_metadata_property_setter_getter(self):
        """Test metadata property getter and setter."""
        interface = ConcreteDataInterface(
            id="test_id",
            metadata={"initial": "value"}
        )
        
        assert interface.metadata == {"initial": "value"}
        
        new_metadata = {"updated": "metadata"}
        interface.metadata = new_metadata
        
        assert interface.metadata == new_metadata


    def test_load_data_must_be_implemented(self):
        """Test that concrete subclass can implement load_data."""
        interface = ConcreteDataInterface(
            id="test_id",
            metadata={}
        )
        
        # Should not raise
        interface.load_data()


# --- Tests for CalibrationDataInterface ---
class TestCalibrationDataInterface:
    """Test suite for CalibrationDataInterface subclass."""

    def test_init_sets_calibration_flag(self):
        """Test that CalibrationDataInterface sets calibration_data=True."""
        interface = CalibrationDataInterface(
            id="calib_id",
            metadata={"type": "calibration"}
        )
        
        assert interface.calibration_data is True
        assert interface.id == "calib_id"
        assert interface.metadata == {"type": "calibration"}

    def test_calibration_interface_inherits_from_data_interface(self):
        """Test that CalibrationDataInterface is a DataInterface."""
        interface = CalibrationDataInterface(
            id="calib_id",
            metadata={}
        )
        
        assert isinstance(interface, DataInterface)

    def test_calibration_interface_has_data_properties(self):
        """Test that CalibrationDataInterface inherits all data properties."""
        interface = CalibrationDataInterface(
            id="calib_id",
            metadata={}
        )
        
        # Should have all properties
        assert hasattr(interface, 'time_data')
        assert hasattr(interface, 'frequency_data')
        assert hasattr(interface, 'time_frequency_data')
        assert hasattr(interface, 'statistics_data')
        assert hasattr(interface, 'metadata')

    def test_calibration_interface_with_metadata_dict(self):
        """Test CalibrationDataInterface with complex metadata."""
        metadata = {
            "sensor": "accelerometer",
            "range": [0, 100],
            "unit": "m/sÂ²"
        }
        
        interface = CalibrationDataInterface(
            id="calib_001",
            metadata=metadata
        )
        
        assert interface.metadata["sensor"] == "accelerometer"
        assert interface.metadata["range"] == [0, 100]


# --- Tests for module __init__.py exports ---
class TestDataModule:
    """Test suite for data module exports."""

    def test_module_exports_data_interface(self):
        """Test that DataInterface is exported from module."""
        from data_analysis.data import DataInterface as DI
        assert DI is DataInterface

    def test_module_exports_calibration_data_interface(self):
        """Test that CalibrationDataInterface is exported from module."""
        from data_analysis.data import CalibrationDataInterface as CDI
        assert CDI is CalibrationDataInterface

    def test_module_all_contains_correct_exports(self):
        """Test that __all__ contains the correct exports."""
        import data_analysis.data as data_module
        
        expected_exports = ["DataInterface", "CalibrationDataInterface"]
        assert data_module.__all__ == expected_exports
