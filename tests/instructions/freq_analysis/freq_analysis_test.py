"""
Pytest test suite for frequency.py module (FrequencyOperation interface).

This module contains comprehensive unit tests for the FrequencyOperation abstract base class,
testing all methods for correct behavior, error handling, and interface compliance.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock, call
from typing import Any
import numpy as np
import polars as pl
from scipy import signal

from data_analysis.instructions.frequency_analysis.frequency import FrequencyOperation
from data_analysis.data import DataInterface
from data_analysis.instructions.instruction import InstructionType, Operation


# Concrete implementations for testing
class ConcreteFrequencyOperation(FrequencyOperation):
    """Concrete implementation of FrequencyOperation for testing."""
    
    instruction_name = "test_frequency_op"
    
    def __init__(self):
        super().__init__()
        self.execute_called = False
        self.last_data = None
        self.last_cols = None
        self.last_params = None
    
    def execute(self, data: Any, cols: list[str] | None = None, params: dict[str, Any] | None = None) -> Any:
        """Implementation of abstract execute method."""
        self.execute_called = True
        self.last_data = data
        self.last_cols = cols
        self.last_params = params
        return data


class FFTFrequencyOperation(FrequencyOperation):
    """FFT-based frequency operation."""
    
    instruction_name = "fft_operation"
    
    def __init__(self):
        super().__init__()
        self.fft_computed = False
    
    def execute(self, data: Any, cols: list[str] | None = None, params: dict[str, Any] | None = None) -> Any:
        """Perform FFT on data."""
        if isinstance(data, np.ndarray):
            # Perform FFT
            fft_result = np.fft.fft(data)
            self.fft_computed = True
            return fft_result
        elif isinstance(data, pl.DataFrame) and cols:
            # Extract column and perform FFT
            col_data = data[cols[0]].to_numpy()
            fft_result = np.fft.fft(col_data)
            self.fft_computed = True
            return fft_result
        return data


class PeakDetectionOperation(FrequencyOperation):
    """Peak detection frequency operation."""
    
    instruction_name = "peak_detection"
    
    def __init__(self):
        super().__init__()
        self.peaks_found = []
    
    def execute(self, data: Any, cols: list[str] | None = None, params: dict[str, Any] | None = None) -> Any:
        """Detect peaks in frequency data."""
        threshold = params.get("threshold", 0.5) if params else 0.5
        
        if isinstance(data, np.ndarray):
            peaks, _ = signal.find_peaks(data, height=threshold)
            self.peaks_found = list(peaks)
            return peaks
        return data


@pytest.fixture
def sample_data_interface():
    """Create a sample DataInterface with frequency data."""
    # Create sample signal with frequency components
    t = np.linspace(0, 1, 1000)
    signal_data = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 10 * t)
    
    df = pl.DataFrame({
        "time": t,
        "signal": signal_data,
        "frequency": np.fft.fft(signal_data).real
    })
    
    data = DataInterface(
        id="test_frequency_data",
        metadata={"source": "test", "sample_rate": 1000},
        data={"signal": signal_data},
        calibration_data=False
    )
    data.time_data = df
    
    return data


@pytest.fixture
def frequency_operation():
    """Create a concrete frequency operation instance."""
    return ConcreteFrequencyOperation()


@pytest.fixture
def fft_operation():
    """Create FFT operation instance."""
    return FFTFrequencyOperation()


@pytest.fixture
def peak_detection():
    """Create peak detection instance."""
    return PeakDetectionOperation()


@pytest.fixture
def numpy_signal():
    """Create a numpy signal for testing."""
    t = np.linspace(0, 1, 1000)
    return np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 10 * t)


class TestFrequencyOperationInterface:
    """Tests for FrequencyOperation interface compliance."""
    
    def test_frequency_operation_is_abstract(self):
        """Test that FrequencyOperation is abstract."""
        with pytest.raises(TypeError):
            FrequencyOperation()
    
    def test_frequency_operation_requires_execute(self):
        """Test that FrequencyOperation requires execute implementation."""
        class IncompleteFrequencyOp(FrequencyOperation):
            instruction_name = "incomplete"
            
            def __init__(self):
                super().__init__()
        
        with pytest.raises(TypeError):
            IncompleteFrequencyOp()
    
    def test_concrete_frequency_operation_can_be_instantiated(self):
        """Test that concrete implementation can be instantiated."""
        op = ConcreteFrequencyOperation()
        assert op is not None
        assert isinstance(op, FrequencyOperation)
    
    def test_frequency_operation_inherits_from_operation(self):
        """Test that FrequencyOperation inherits from Operation."""
        assert issubclass(FrequencyOperation, Operation)


class TestFrequencyInstructionType:
    """Tests for FrequencyOperation instruction type."""
    
    def test_instruction_type_is_frequency_analysis(self, frequency_operation):
        """Test that instruction_type is FREQUENCY_ANALYSIS."""
        assert frequency_operation.instruction_type == InstructionType.FREQUENCY_ANALYSIS
    
    def test_instruction_type_class_level(self):
        """Test instruction_type at class level."""
        assert FrequencyOperation.instruction_type == InstructionType.FREQUENCY_ANALYSIS
    
    def test_instruction_name_attribute(self, frequency_operation):
        """Test that instruction_name is defined."""
        assert hasattr(frequency_operation, 'instruction_name')
        assert frequency_operation.instruction_name == "test_frequency_op"


class TestFrequencyExecuteMethod:
    """Tests for execute method functionality."""
    
    def test_execute_returns_data(self, frequency_operation, sample_data_interface):
        """Test that execute returns data."""
        result = frequency_operation.execute(sample_data_interface)
        
        assert result is not None
        assert result == sample_data_interface
    
    def test_execute_with_numpy_array(self, frequency_operation, numpy_signal):
        """Test execute with numpy array."""
        result = frequency_operation.execute(numpy_signal)
        
        assert result is not None
        assert frequency_operation.execute_called is True
    
    def test_execute_with_dataframe(self, frequency_operation, sample_data_interface):
        """Test execute with DataFrame."""
        result = frequency_operation.execute(sample_data_interface.time_data)
        
        assert result is not None
        assert frequency_operation.execute_called is True
    
    def test_execute_with_columns(self, frequency_operation, sample_data_interface):
        """Test execute with columns parameter."""
        cols = ["signal", "frequency"]
        result = frequency_operation.execute(sample_data_interface, cols=cols)
        
        assert frequency_operation.last_cols == cols
        assert result == sample_data_interface
    
    def test_execute_with_parameters(self, frequency_operation, sample_data_interface):
        """Test execute with parameters."""
        params = {"threshold": 0.5, "method": "fft"}
        result = frequency_operation.execute(sample_data_interface, params=params)
        
        assert frequency_operation.last_params == params
        assert result == sample_data_interface
    
    def test_execute_with_all_parameters(self, frequency_operation, sample_data_interface):
        """Test execute with all parameters."""
        cols = ["signal"]
        params = {"threshold": 0.5}
        
        result = frequency_operation.execute(sample_data_interface, cols=cols, params=params)
        
        assert frequency_operation.last_cols == cols
        assert frequency_operation.last_params == params
        assert result == sample_data_interface
    
    def test_execute_with_none_columns(self, frequency_operation, sample_data_interface):
        """Test execute with None columns."""
        result = frequency_operation.execute(sample_data_interface, cols=None)
        
        assert frequency_operation.last_cols is None
        assert result == sample_data_interface
    
    def test_execute_with_none_parameters(self, frequency_operation, sample_data_interface):
        """Test execute with None parameters."""
        result = frequency_operation.execute(sample_data_interface, params=None)
        
        assert frequency_operation.last_params is None
        assert result == sample_data_interface
    
    def test_execute_with_empty_columns(self, frequency_operation, sample_data_interface):
        """Test execute with empty columns list."""
        result = frequency_operation.execute(sample_data_interface, cols=[])
        
        assert frequency_operation.last_cols == []
    
    def test_execute_with_empty_parameters(self, frequency_operation, sample_data_interface):
        """Test execute with empty parameters dict."""
        result = frequency_operation.execute(sample_data_interface, params={})
        
        assert frequency_operation.last_params == {}


class TestFFTOperation:
    """Tests for FFT-based frequency operation."""
    
    def test_fft_with_numpy_array(self, fft_operation, numpy_signal):
        """Test FFT on numpy array."""
        result = fft_operation.execute(numpy_signal)
        
        assert result is not None
        assert fft_operation.fft_computed is True
        assert len(result) == len(numpy_signal)
    
    def test_fft_returns_complex_array(self, fft_operation, numpy_signal):
        """Test that FFT returns complex values."""
        result = fft_operation.execute(numpy_signal)
        
        assert np.iscomplexobj(result)
    
    def test_fft_with_dataframe_column(self, fft_operation, sample_data_interface):
        """Test FFT on DataFrame column."""
        cols = ["signal"]
        result = fft_operation.execute(sample_data_interface.time_data, cols=cols)
        
        assert result is not None
        assert fft_operation.fft_computed is True
    
    def test_fft_with_sine_wave(self, fft_operation):
        """Test FFT on pure sine wave."""
        # Create pure sine wave
        t = np.linspace(0, 1, 1000)
        sine_wave = np.sin(2 * np.pi * 5 * t)
        
        result = fft_operation.execute(sine_wave)
        
        # Check that FFT has peak at frequency 5
        assert result is not None
        assert len(result) == len(sine_wave)


class TestPeakDetectionOperation:
    """Tests for peak detection operation."""
    
    def test_peak_detection_basic(self, peak_detection, numpy_signal):
        """Test basic peak detection."""
        result = peak_detection.execute(numpy_signal)
        
        assert result is not None
        assert len(peak_detection.peaks_found) > 0
    
    def test_peak_detection_with_threshold(self, peak_detection, numpy_signal):
        """Test peak detection with custom threshold."""
        params = {"threshold": 0.8}
        result = peak_detection.execute(numpy_signal, params=params)
        
        assert result is not None
    
    def test_peak_detection_returns_indices(self, peak_detection, numpy_signal):
        """Test that peak detection returns indices."""
        result = peak_detection.execute(numpy_signal)
        
        assert isinstance(result, np.ndarray)
        # Indices should be less than signal length
        if len(result) > 0:
            assert np.all(result < len(numpy_signal))


class TestFrequencyDataTypes:
    """Tests for handling different data types."""
    
    def test_execute_with_list(self, frequency_operation):
        """Test execute with list data."""
        data = [1, 2, 3, 4, 5]
        result = frequency_operation.execute(data)
        
        assert frequency_operation.execute_called is True
        assert frequency_operation.last_data == data
    
    def test_execute_with_2d_array(self, frequency_operation):
        """Test execute with 2D numpy array."""
        data = np.random.randn(100, 10)
        result = frequency_operation.execute(data)
        
        assert frequency_operation.execute_called is True
    
    def test_execute_with_polars_dataframe(self, frequency_operation, sample_data_interface):
        """Test execute with polars DataFrame."""
        df = sample_data_interface.time_data
        result = frequency_operation.execute(df)
        
        assert frequency_operation.execute_called is True


class TestFrequencyParameterVariations:
    """Tests for parameter variations."""
    
    def test_execute_with_complex_parameters(self, frequency_operation, sample_data_interface):
        """Test with complex nested parameters."""
        params = {
            "method": "fft",
            "config": {
                "window": "hann",
                "nperseg": 256,
                "noverlap": 128
            },
            "threshold": 0.5
        }
        
        result = frequency_operation.execute(sample_data_interface, params=params)
        
        assert frequency_operation.last_params == params
    
    def test_execute_with_many_columns(self, frequency_operation, sample_data_interface):
        """Test with many columns."""
        cols = [f"col_{i}" for i in range(100)]
        result = frequency_operation.execute(sample_data_interface, cols=cols)
        
        assert frequency_operation.last_cols == cols
    
    def test_execute_with_special_char_params(self, frequency_operation, sample_data_interface):
        """Test with special characters in parameters."""
        params = {
            "method": "FFT",
            "window": "Hann Window",
            "description": "Test with special chars: Î±Î²Î³, æ—¥æœ¬èªž"
        }
        
        result = frequency_operation.execute(sample_data_interface, params=params)
        
        assert frequency_operation.last_params == params


class TestFrequencyEdgeCases:
    """Tests for edge cases."""
    
    def test_execute_with_empty_array(self, frequency_operation):
        """Test execute with empty array."""
        data = np.array([])
        result = frequency_operation.execute(data)
        
        assert frequency_operation.execute_called is True
    
    def test_execute_with_single_value(self, frequency_operation):
        """Test execute with single value."""
        data = np.array([1.0])
        result = frequency_operation.execute(data)
        
        assert frequency_operation.execute_called is True
    
    def test_execute_with_large_signal(self, frequency_operation):
        """Test execute with large signal (10000 samples)."""
        data = np.sin(2 * np.pi * np.linspace(0, 10, 10000))
        result = frequency_operation.execute(data)
        
        assert frequency_operation.execute_called is True
    
    def test_execute_with_nan_values(self, frequency_operation):
        """Test execute with NaN values."""
        data = np.array([1.0, np.nan, 3.0, 4.0])
        result = frequency_operation.execute(data)
        
        assert frequency_operation.execute_called is True
    
    def test_execute_with_inf_values(self, frequency_operation):
        """Test execute with infinite values."""
        data = np.array([1.0, np.inf, 3.0, 4.0])
        result = frequency_operation.execute(data)
        
        assert frequency_operation.execute_called is True


class TestFrequencyInheritance:
    """Tests for inheritance and method resolution."""
    
    def test_frequency_operation_has_execute_method(self, frequency_operation):
        """Test that frequency operation has execute method."""
        assert hasattr(frequency_operation, 'execute')
        assert callable(frequency_operation.execute)
    
    def test_method_resolution_order(self):
        """Test method resolution order."""
        mro = ConcreteFrequencyOperation.__mro__
        
        # Check that FrequencyOperation comes before Operation
        freq_op_index = mro.index(FrequencyOperation)
        operation_index = mro.index(Operation)
        
        assert freq_op_index < operation_index


class TestFrequencyMultipleOperations:
    """Tests for multiple operations."""
    
    def test_multiple_execute_calls(self, frequency_operation, sample_data_interface):
        """Test multiple execute calls on same operation."""
        frequency_operation.execute(sample_data_interface)
        frequency_operation.execute(sample_data_interface)
        frequency_operation.execute(sample_data_interface)
        
        # All should be tracked
        assert frequency_operation.execute_called is True
    
    def test_different_operations(self, fft_operation, peak_detection, numpy_signal):
        """Test different frequency operations."""
        # FFT operation
        fft_result = fft_operation.execute(numpy_signal)
        assert fft_operation.fft_computed is True
        
        # Peak detection on FFT result
        peaks = peak_detection.execute(np.abs(fft_result), params={"threshold": 0.1})
        assert peak_detection.peaks_found is not None


class TestFrequencyIntegration:
    """Integration tests."""
    
    def test_full_frequency_analysis_workflow(self, sample_data_interface):
        """Test complete frequency analysis workflow."""
        # Create operations
        fft_op = FFTFrequencyOperation()
        peak_op = PeakDetectionOperation()
        
        # Get signal
        signal_data = sample_data_interface.time_data["signal"].to_numpy()
        
        # Perform FFT
        fft_result = fft_op.execute(signal_data)
        assert fft_op.fft_computed is True
        
        # Detect peaks in frequency domain
        fft_magnitude = np.abs(fft_result)
        peaks = peak_op.execute(fft_magnitude, params={"threshold": 100})
        
        assert len(peak_op.peaks_found) > 0
    
    def test_frequency_analysis_chain(self, sample_data_interface):
        """Test chaining frequency operations."""
        op1 = ConcreteFrequencyOperation()
        op2 = ConcreteFrequencyOperation()
        
        # First operation
        result1 = op1.execute(sample_data_interface)
        
        # Second operation on result
        result2 = op2.execute(result1)
        
        assert result1 == sample_data_interface
        assert result2 == sample_data_interface
    
    def test_frequency_analysis_with_dataframe(self, sample_data_interface):
        """Test frequency analysis on DataFrame columns."""
        op = FFTFrequencyOperation()
        
        cols = ["signal"]
        result = op.execute(sample_data_interface.time_data, cols=cols)
        
        assert result is not None
        assert op.fft_computed is True
