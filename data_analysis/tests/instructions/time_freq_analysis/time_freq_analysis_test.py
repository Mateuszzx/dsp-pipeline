"""
Pytest test suite for time_frequency.py module (TimeFrequencyOperation interface).

This module contains comprehensive unit tests for the TimeFrequencyOperation abstract base class,
testing all methods for correct behavior, error handling, and interface compliance.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock, call
from typing import Any
import numpy as np
import polars as pl
from scipy import signal

from data_analysis.instructions.time_frequency_analysis.time_frequency import TimeFrequencyOperation
from data_analysis.data import DataInterface
from data_analysis.instructions.instruction import InstructionType, Operation


# Concrete implementations for testing
class ConcreteTimeFrequencyOperation(TimeFrequencyOperation):
    """Concrete implementation of TimeFrequencyOperation for testing."""
    
    instruction_name = "test_time_frequency_op"
    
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


class SpectrogramOperation(TimeFrequencyOperation):
    """Spectrogram time-frequency operation."""
    
    instruction_name = "spectrogram_operation"
    
    def __init__(self):
        super().__init__()
        self.spectrogram_computed = False
    
    def execute(self, data: Any, cols: list[str] | None = None, params: dict[str, Any] | None = None) -> Any:
        """Compute spectrogram."""
        if isinstance(data, np.ndarray):
            # Get parameters
            fs = params.get("fs", 1000) if params else 1000
            nperseg = params.get("nperseg", 256) if params else 256
            
            # Compute spectrogram
            f, t, Sxx = signal.spectrogram(data, fs=fs, nperseg=nperseg)
            self.spectrogram_computed = True
            return {"frequencies": f, "times": t, "spectrogram": Sxx}
        return data


class WaveletOperation(TimeFrequencyOperation):
    """Wavelet time-frequency operation."""
    
    instruction_name = "wavelet_operation"
    
    def __init__(self):
        super().__init__()
        self.wavelet_computed = False
    
    def execute(self, data: Any, cols: list[str] | None = None, params: dict[str, Any] | None = None) -> Any:
        """Perform wavelet transform."""
        wavelet_type = params.get("wavelet", "morlet") if params else "morlet"
        scales = params.get("scales", np.arange(1, 128)) if params else np.arange(1, 128)
        
        if isinstance(data, np.ndarray):
            # Simplified wavelet computation (using correlation)
            coefficients = signal.morlet(M=min(len(scales), len(data)), w=6)
            self.wavelet_computed = True
            return {"coefficients": coefficients, "scales": scales}
        return data


class STFTOperation(TimeFrequencyOperation):
    """STFT (Short-Time Fourier Transform) operation."""
    
    instruction_name = "stft_operation"
    
    def __init__(self):
        super().__init__()
        self.stft_computed = False
    
    def execute(self, data: Any, cols: list[str] | None = None, params: dict[str, Any] | None = None) -> Any:
        """Compute STFT."""
        if isinstance(data, np.ndarray):
            fs = params.get("fs", 1000) if params else 1000
            nperseg = params.get("nperseg", 256) if params else 256
            
            # Compute STFT
            f, t, Zxx = signal.stft(data, fs=fs, nperseg=nperseg)
            self.stft_computed = True
            return {"frequencies": f, "times": t, "stft": Zxx}
        return data


@pytest.fixture
def sample_data_interface():
    """Create a sample DataInterface with time-frequency data."""
    # Create chirp signal (frequency changes over time)
    t = np.linspace(0, 1, 1000)
    # Start at 5 Hz, end at 50 Hz
    signal_data = signal.chirp(t, f0=5, f1=50, t1=1, method='linear')
    
    df = pl.DataFrame({
        "time": t,
        "signal": signal_data,
        "frequency": np.linspace(5, 50, len(signal_data))
    })
    
    data = DataInterface(
        id="test_time_frequency_data",
        metadata={"source": "test", "sample_rate": 1000, "type": "chirp"},
        data={"signal": signal_data},
        calibration_data=False
    )
    data.time_data = df
    
    return data


@pytest.fixture
def time_frequency_operation():
    """Create a concrete time-frequency operation instance."""
    return ConcreteTimeFrequencyOperation()


@pytest.fixture
def spectrogram_operation():
    """Create spectrogram operation instance."""
    return SpectrogramOperation()


@pytest.fixture
def wavelet_operation():
    """Create wavelet operation instance."""
    return WaveletOperation()


@pytest.fixture
def stft_operation():
    """Create STFT operation instance."""
    return STFTOperation()


@pytest.fixture
def chirp_signal():
    """Create a chirp signal for testing."""
    t = np.linspace(0, 1, 1000)
    return signal.chirp(t, f0=5, f1=50, t1=1, method='linear')


class TestTimeFrequencyOperationInterface:
    """Tests for TimeFrequencyOperation interface compliance."""
    
    def test_time_frequency_operation_is_abstract(self):
        """Test that TimeFrequencyOperation is abstract."""
        with pytest.raises(TypeError):
            TimeFrequencyOperation()
    
    def test_time_frequency_operation_requires_execute(self):
        """Test that TimeFrequencyOperation requires execute implementation."""
        class IncompleteTimeFreqOp(TimeFrequencyOperation):
            instruction_name = "incomplete"
            
            def __init__(self):
                super().__init__()
        
        with pytest.raises(TypeError):
            IncompleteTimeFreqOp()
    
    def test_concrete_time_frequency_operation_can_be_instantiated(self):
        """Test that concrete implementation can be instantiated."""
        op = ConcreteTimeFrequencyOperation()
        assert op is not None
        assert isinstance(op, TimeFrequencyOperation)
    
    def test_time_frequency_operation_inherits_from_operation(self):
        """Test that TimeFrequencyOperation inherits from Operation."""
        assert issubclass(TimeFrequencyOperation, Operation)


class TestTimeFrequencyInstructionType:
    """Tests for TimeFrequencyOperation instruction type."""
    
    def test_instruction_type_is_time_frequency_analysis(self, time_frequency_operation):
        """Test that instruction_type is TIME_FREQUENCY_ANALYSIS."""
        assert time_frequency_operation.instruction_type == InstructionType.TIME_FREQUENCY_ANALYSIS
    
    def test_instruction_type_class_level(self):
        """Test instruction_type at class level."""
        assert TimeFrequencyOperation.instruction_type == InstructionType.TIME_FREQUENCY_ANALYSIS
    
    def test_instruction_name_attribute(self, time_frequency_operation):
        """Test that instruction_name is defined."""
        assert hasattr(time_frequency_operation, 'instruction_name')
        assert time_frequency_operation.instruction_name == "test_time_frequency_op"


class TestTimeFrequencyExecuteMethod:
    """Tests for execute method functionality."""
    
    def test_execute_returns_data(self, time_frequency_operation, sample_data_interface):
        """Test that execute returns data."""
        result = time_frequency_operation.execute(sample_data_interface)
        
        assert result is not None
        assert result == sample_data_interface
    
    def test_execute_with_numpy_array(self, time_frequency_operation, chirp_signal):
        """Test execute with numpy array."""
        result = time_frequency_operation.execute(chirp_signal)
        
        assert result is not None
        assert time_frequency_operation.execute_called is True
    
    def test_execute_with_dataframe(self, time_frequency_operation, sample_data_interface):
        """Test execute with DataFrame."""
        result = time_frequency_operation.execute(sample_data_interface.time_data)
        
        assert result is not None
        assert time_frequency_operation.execute_called is True
    
    def test_execute_with_columns(self, time_frequency_operation, sample_data_interface):
        """Test execute with columns parameter."""
        cols = ["signal", "frequency"]
        result = time_frequency_operation.execute(sample_data_interface, cols=cols)
        
        assert time_frequency_operation.last_cols == cols
        assert result == sample_data_interface
    
    def test_execute_with_parameters(self, time_frequency_operation, sample_data_interface):
        """Test execute with parameters."""
        params = {"fs": 1000, "nperseg": 256, "method": "spectrogram"}
        result = time_frequency_operation.execute(sample_data_interface, params=params)
        
        assert time_frequency_operation.last_params == params
        assert result == sample_data_interface
    
    def test_execute_with_all_parameters(self, time_frequency_operation, sample_data_interface):
        """Test execute with all parameters."""
        cols = ["signal"]
        params = {"fs": 1000, "nperseg": 256}
        
        result = time_frequency_operation.execute(sample_data_interface, cols=cols, params=params)
        
        assert time_frequency_operation.last_cols == cols
        assert time_frequency_operation.last_params == params
        assert result == sample_data_interface
    
    def test_execute_with_none_columns(self, time_frequency_operation, sample_data_interface):
        """Test execute with None columns."""
        result = time_frequency_operation.execute(sample_data_interface, cols=None)
        
        assert time_frequency_operation.last_cols is None
        assert result == sample_data_interface
    
    def test_execute_with_none_parameters(self, time_frequency_operation, sample_data_interface):
        """Test execute with None parameters."""
        result = time_frequency_operation.execute(sample_data_interface, params=None)
        
        assert time_frequency_operation.last_params is None
        assert result == sample_data_interface
    
    def test_execute_with_empty_columns(self, time_frequency_operation, sample_data_interface):
        """Test execute with empty columns list."""
        result = time_frequency_operation.execute(sample_data_interface, cols=[])
        
        assert time_frequency_operation.last_cols == []
    
    def test_execute_with_empty_parameters(self, time_frequency_operation, sample_data_interface):
        """Test execute with empty parameters dict."""
        result = time_frequency_operation.execute(sample_data_interface, params={})
        
        assert time_frequency_operation.last_params == {}


class TestSpectrogramOperation:
    """Tests for spectrogram-based time-frequency operation."""
    
    def test_spectrogram_with_chirp_signal(self, spectrogram_operation, chirp_signal):
        """Test spectrogram on chirp signal."""
        params = {"fs": 1000, "nperseg": 256}
        result = spectrogram_operation.execute(chirp_signal, params=params)
        
        assert result is not None
        assert spectrogram_operation.spectrogram_computed is True
        assert "frequencies" in result
        assert "times" in result
        assert "spectrogram" in result
    
    def test_spectrogram_output_structure(self, spectrogram_operation, chirp_signal):
        """Test spectrogram output structure."""
        params = {"fs": 1000, "nperseg": 256}
        result = spectrogram_operation.execute(chirp_signal, params=params)
        
        frequencies = result["frequencies"]
        times = result["times"]
        spectrogram = result["spectrogram"]
        
        # Verify shapes
        assert len(frequencies) > 0
        assert len(times) > 0
        assert spectrogram.shape[0] == len(frequencies)
        assert spectrogram.shape[1] == len(times)
    
    def test_spectrogram_with_custom_parameters(self, spectrogram_operation, chirp_signal):
        """Test spectrogram with custom parameters."""
        params = {"fs": 2000, "nperseg": 512}
        result = spectrogram_operation.execute(chirp_signal, params=params)
        
        assert spectrogram_operation.spectrogram_computed is True
    
    def test_spectrogram_default_parameters(self, spectrogram_operation, chirp_signal):
        """Test spectrogram with default parameters."""
        result = spectrogram_operation.execute(chirp_signal)
        
        assert spectrogram_operation.spectrogram_computed is True
        assert result is not None



class TestSTFTOperation:
    """Tests for STFT time-frequency operation."""
    
    def test_stft_with_chirp_signal(self, stft_operation, chirp_signal):
        """Test STFT on chirp signal."""
        params = {"fs": 1000, "nperseg": 256}
        result = stft_operation.execute(chirp_signal, params=params)
        
        assert result is not None
        assert stft_operation.stft_computed is True
        assert "frequencies" in result
        assert "times" in result
        assert "stft" in result
    
    def test_stft_output_structure(self, stft_operation, chirp_signal):
        """Test STFT output structure."""
        params = {"fs": 1000, "nperseg": 256}
        result = stft_operation.execute(chirp_signal, params=params)
        
        frequencies = result["frequencies"]
        times = result["times"]
        stft = result["stft"]
        
        # Verify it's complex
        assert np.iscomplexobj(stft)
        # Verify shapes
        assert stft.shape[0] == len(frequencies)
        assert stft.shape[1] == len(times)
    
    def test_stft_with_different_parameters(self, stft_operation, chirp_signal):
        """Test STFT with different window sizes."""
        params = {"fs": 1000, "nperseg": 512}
        result = stft_operation.execute(chirp_signal, params=params)
        
        assert stft_operation.stft_computed is True


class TestTimeFrequencyDataTypes:
    """Tests for handling different data types."""
    
    def test_execute_with_list(self, time_frequency_operation):
        """Test execute with list data."""
        data = list(np.sin(2 * np.pi * np.linspace(0, 1, 100)))
        result = time_frequency_operation.execute(data)
        
        assert time_frequency_operation.execute_called is True
    
    def test_execute_with_2d_array(self, time_frequency_operation):
        """Test execute with 2D numpy array."""
        data = np.random.randn(100, 10)
        result = time_frequency_operation.execute(data)
        
        assert time_frequency_operation.execute_called is True
    
    def test_execute_with_polars_dataframe(self, time_frequency_operation, sample_data_interface):
        """Test execute with polars DataFrame."""
        df = sample_data_interface.time_data
        result = time_frequency_operation.execute(df)
        
        assert time_frequency_operation.execute_called is True


class TestTimeFrequencyParameterVariations:
    """Tests for parameter variations."""
    
    def test_execute_with_complex_parameters(self, time_frequency_operation, sample_data_interface):
        """Test with complex nested parameters."""
        params = {
            "method": "spectrogram",
            "fs": 1000,
            "config": {
                "window": "hann",
                "nperseg": 256,
                "noverlap": 128,
                "nfft": 512
            },
            "threshold": 0.5
        }
        
        result = time_frequency_operation.execute(sample_data_interface, params=params)
        
        assert time_frequency_operation.last_params == params
    
    def test_execute_with_many_columns(self, time_frequency_operation, sample_data_interface):
        """Test with many columns."""
        cols = [f"col_{i}" for i in range(100)]
        result = time_frequency_operation.execute(sample_data_interface, cols=cols)
        
        assert time_frequency_operation.last_cols == cols
    
    def test_execute_with_special_parameters(self, time_frequency_operation, sample_data_interface):
        """Test with special parameters."""
        params = {
            "method": "STFT",
            "window_type": "Hann",
            "description": "Time-Frequency analysis with æ—¥æœ¬èªž and special chars"
        }
        
        result = time_frequency_operation.execute(sample_data_interface, params=params)
        
        assert time_frequency_operation.last_params == params


class TestTimeFrequencyEdgeCases:
    """Tests for edge cases."""
    
    def test_execute_with_empty_array(self, time_frequency_operation):
        """Test execute with empty array."""
        data = np.array([])
        result = time_frequency_operation.execute(data)
        
        assert time_frequency_operation.execute_called is True
    
    def test_execute_with_single_value(self, time_frequency_operation):
        """Test execute with single value."""
        data = np.array([1.0])
        result = time_frequency_operation.execute(data)
        
        assert time_frequency_operation.execute_called is True
    
    def test_execute_with_large_signal(self, time_frequency_operation):
        """Test execute with large signal (10000 samples)."""
        data = signal.chirp(np.linspace(0, 10, 10000), f0=1, f1=100, t1=10, method='linear')
        result = time_frequency_operation.execute(data)
        
        assert time_frequency_operation.execute_called is True
    
    def test_execute_with_nan_values(self, time_frequency_operation):
        """Test execute with NaN values."""
        data = np.array([1.0, np.nan, 3.0, 4.0])
        result = time_frequency_operation.execute(data)
        
        assert time_frequency_operation.execute_called is True
    
    def test_execute_with_inf_values(self, time_frequency_operation):
        """Test execute with infinite values."""
        data = np.array([1.0, np.inf, 3.0, 4.0])
        result = time_frequency_operation.execute(data)
        
        assert time_frequency_operation.execute_called is True
    
    def test_execute_with_very_long_signal(self, time_frequency_operation):
        """Test execute with very long signal (100k samples)."""
        data = np.sin(2 * np.pi * np.linspace(0, 100, 100000))
        result = time_frequency_operation.execute(data)
        
        assert time_frequency_operation.execute_called is True


class TestTimeFrequencyInheritance:
    """Tests for inheritance and method resolution."""
    
    def test_time_frequency_operation_has_execute_method(self, time_frequency_operation):
        """Test that operation has execute method."""
        assert hasattr(time_frequency_operation, 'execute')
        assert callable(time_frequency_operation.execute)
    
    def test_method_resolution_order(self):
        """Test method resolution order."""
        mro = ConcreteTimeFrequencyOperation.__mro__
        
        # Check that TimeFrequencyOperation comes before Operation
        tf_op_index = mro.index(TimeFrequencyOperation)
        operation_index = mro.index(Operation)
        
        assert tf_op_index < operation_index


class TestTimeFrequencyMultipleOperations:
    """Tests for multiple operations."""
    
    def test_multiple_execute_calls(self, time_frequency_operation, sample_data_interface):
        """Test multiple execute calls."""
        time_frequency_operation.execute(sample_data_interface)
        time_frequency_operation.execute(sample_data_interface)
        time_frequency_operation.execute(sample_data_interface)
        
        assert time_frequency_operation.execute_called is True
    

class TestTimeFrequencySignalTypes:
    """Tests with different signal types."""
    
    def test_with_pure_sine_wave(self, time_frequency_operation):
        """Test with pure sine wave."""
        t = np.linspace(0, 1, 1000)
        sine_wave = np.sin(2 * np.pi * 10 * t)
        result = time_frequency_operation.execute(sine_wave)
        
        assert time_frequency_operation.execute_called is True
    
    def test_with_multi_frequency_signal(self, time_frequency_operation):
        """Test with multiple frequency components."""
        t = np.linspace(0, 1, 1000)
        signal_data = (np.sin(2 * np.pi * 5 * t) + 
                       0.5 * np.sin(2 * np.pi * 10 * t) + 
                       0.25 * np.sin(2 * np.pi * 20 * t))
        result = time_frequency_operation.execute(signal_data)
        
        assert time_frequency_operation.execute_called is True
    

class TestTimeFrequencyIntegration:
    """Integration tests."""
    
    def test_full_time_frequency_analysis_workflow(self, sample_data_interface):
        """Test complete time-frequency analysis workflow."""
        # Get signal
        signal_data = sample_data_interface.time_data["signal"].to_numpy()
        
        # Create operations
        spec_op = SpectrogramOperation()
        stft_op = STFTOperation()
        
        # Perform spectrogram
        spec_result = spec_op.execute(signal_data, params={"fs": 1000, "nperseg": 256})
        assert spec_op.spectrogram_computed is True
        
        # Perform STFT
        stft_result = stft_op.execute(signal_data, params={"fs": 1000, "nperseg": 256})
        assert stft_op.stft_computed is True
    
    def test_time_frequency_analysis_chain(self, sample_data_interface):
        """Test chaining time-frequency operations."""
        op1 = ConcreteTimeFrequencyOperation()
        op2 = ConcreteTimeFrequencyOperation()
        
        # First operation
        result1 = op1.execute(sample_data_interface)
        
        # Second operation on result
        result2 = op2.execute(result1)
        
        assert result1 == sample_data_interface
        assert result2 == sample_data_interface
    
    def test_time_frequency_with_dataframe(self, sample_data_interface):
        """Test time-frequency analysis on DataFrame."""
        spec_op = SpectrogramOperation()
        
        cols = ["signal"]
        signal_array = sample_data_interface.time_data["signal"].to_numpy()
        result = spec_op.execute(signal_array, cols=cols, params={"fs": 1000})
        
        assert result is not None
        assert spec_op.spectrogram_computed is True
    
    def test_chirp_signal_analysis(self, chirp_signal):
        """Test analysis of chirp signal."""
        spec_op = SpectrogramOperation()
        stft_op = STFTOperation()
        
        # Spectrogram should show frequency increase over time
        spec_result = spec_op.execute(chirp_signal, params={"fs": 1000, "nperseg": 256})
        assert "frequencies" in spec_result
        assert "times" in spec_result
        
        # STFT should also show the chirp pattern
        stft_result = stft_op.execute(chirp_signal, params={"fs": 1000, "nperseg": 256})
        assert "frequencies" in stft_result
        assert "times" in stft_result
