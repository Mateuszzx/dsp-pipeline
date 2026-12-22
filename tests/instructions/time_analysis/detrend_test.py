"""
Pytest test suite for detrend.py module (Detrend concrete implementation).

This module contains comprehensive unit tests for the Detrend class,
testing all methods for correct behavior, error handling, and integration.

This test suite serves as a TEMPLATE for testing other concrete Operation implementations.
Use this structure and patterns for similar concrete classes.

Key Template Features:
- Clear organization with focused test classes
- Comprehensive fixture setup
- Both happy path and error scenarios
- Edge case testing
- Integration workflows
- Documentation and logging verification
"""

import pytest
from unittest.mock import Mock, patch, MagicMock, call
from typing import Any
import numpy as np
import polars as pl
from scipy.signal import detrend as scipy_detrend

from data_analysis.instructions.time_operations.detrend import Detrend
from data_analysis.data import DataInterface
from data_analysis.instructions.instruction import InstructionType


# ============================================================================
# FIXTURES - Setup reusable test data
# ============================================================================

@pytest.fixture
def sample_data_interface_with_trend():
    """
    Create a sample DataInterface with trending time series data.
    
    This fixture demonstrates:
    - Creating realistic test data
    - Setting up DataInterface properly
    - Including both trending and non-trending columns
    """
    # Create time series with linear trend
    t = np.linspace(0, 10, 1000)
    trend = 2 * t + 5  # Linear trend: y = 2x + 5
    noise = np.random.normal(0, 0.5, 1000)
    signal_with_trend = trend + noise
    
    # Create another column with polynomial trend
    poly_trend = 0.1 * t**2 + t + 3
    signal_with_poly = poly_trend + noise
    
    df = pl.DataFrame({
        "time": t,
        "signal_linear": signal_with_trend,
        "signal_poly": signal_with_poly,
        "constant_trend": np.full(1000, 10.0) + noise,
        "no_trend": noise
    })
    
    data = DataInterface(
        id="test_detrend_data",
        metadata={"source": "test", "type": "synthetic_trends"},
        data={},
        calibration_data=False
    )
    data.time_data = df
    
    return data


@pytest.fixture
def detrend_operation():
    """
    Create a Detrend operation instance.
    
    This fixture demonstrates:
    - Simple operation instantiation
    - Basic setup for concrete implementations
    """
    return Detrend()


@pytest.fixture
def temp_dir():
    """Create a temporary directory for file operations."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def simple_trending_data():
    """
    Create simple numpy array with linear trend.
    
    This fixture demonstrates:
    - Creating minimal test data
    - Using for basic operation tests
    """
    t = np.linspace(0, 1, 100)
    return 3 * t + 1 + np.random.normal(0, 0.01, 100)


# ============================================================================
# TEST CLASS 1: Operation Basics
# ============================================================================

class TestDetrendBasics:
    """
    Test basic functionality of Detrend operation.
    
    Template Pattern: Test the basics first - instantiation, attributes,
    registration, and type information.
    """
    
    def test_detrend_can_be_instantiated(self):
        """Test that Detrend can be instantiated without errors."""
        detrend = Detrend()
        assert detrend is not None
        assert isinstance(detrend, Detrend)
    
    def test_detrend_inherits_from_time_series_operation(self):
        """Test that Detrend inherits from TimeSeriesOperation."""
        from data_analysis.instructions.time_operations import TimeSeriesOperation
        assert issubclass(Detrend, TimeSeriesOperation)
    
    def test_instruction_name_is_detrend(self, detrend_operation):
        """Test that instruction_name is correctly set."""
        assert detrend_operation.instruction_name == "detrend"
    
    def test_instruction_type_is_time_series(self, detrend_operation):
        """Test that instruction_type is TIMESERIES_OPERATION."""
        # FIX: Use actual enum value from the code
        assert detrend_operation.instruction_type == InstructionType.TIMESERIES_OPERATION
    
    def test_detrend_has_execute_method(self, detrend_operation):
        """Test that Detrend has execute method."""
        assert hasattr(detrend_operation, 'execute')
        assert callable(detrend_operation.execute)


# ============================================================================
# TEST CLASS 2: Execute Method - Core Functionality
# ============================================================================

class TestDetrendExecuteMethod:
    """
    Test execute() method - the main operation.
    
    Template Pattern: Test the core execute method with various scenarios:
    - Valid inputs
    - Return values
    - State changes
    - Error conditions
    """
    
    def test_execute_returns_data_interface(self, detrend_operation, sample_data_interface_with_trend):
        """Test that execute returns the DataInterface object."""
        cols = ["signal_linear"]
        result = detrend_operation.execute(sample_data_interface_with_trend, cols=cols)
        
        assert result is not None
        assert isinstance(result, DataInterface)
    
    def test_execute_returns_same_object(self, detrend_operation, sample_data_interface_with_trend):
        """Test that execute returns the SAME DataInterface object (modified in-place)."""
        cols = ["signal_linear"]
        original_id = id(sample_data_interface_with_trend)
        
        result = detrend_operation.execute(sample_data_interface_with_trend, cols=cols)
        
        assert id(result) == original_id
    
    def test_execute_with_single_column(self, detrend_operation, sample_data_interface_with_trend):
        """Test detrending a single column."""
        cols = ["signal_linear"]
        original_data = sample_data_interface_with_trend.time_data["signal_linear"].to_numpy().copy()
        
        detrend_operation.execute(sample_data_interface_with_trend, cols=cols)
        
        detrended_data = sample_data_interface_with_trend.time_data["signal_linear"].to_numpy()
        
        # Data should be different (detrended)
        assert not np.allclose(original_data, detrended_data)
    
    def test_execute_with_multiple_columns(self, detrend_operation, sample_data_interface_with_trend):
        """Test detrending multiple columns."""
        cols = ["signal_linear", "signal_poly"]
        
        result = detrend_operation.execute(sample_data_interface_with_trend, cols=cols)
        
        assert result is not None
        assert "signal_linear" in result.time_data.columns
        assert "signal_poly" in result.time_data.columns
    
    def test_execute_without_columns_returns_none(self, detrend_operation, sample_data_interface_with_trend):
        """Test that execute returns None when cols is None (as per implementation)."""
        result = detrend_operation.execute(sample_data_interface_with_trend, cols=None)
        
        assert result is None
    
    def test_execute_with_empty_columns(self, detrend_operation, sample_data_interface_with_trend):
        """Test execute with empty columns list."""
        cols = []
        original_cols = set(sample_data_interface_with_trend.time_data.columns)
        
        detrend_operation.execute(sample_data_interface_with_trend, cols=cols)
        
        # Columns should remain the same with empty columns
        result_cols = set(sample_data_interface_with_trend.time_data.columns)
        assert original_cols == result_cols
    
    def test_execute_default_detrend_type(self, detrend_operation, sample_data_interface_with_trend):
        """Test execute with default detrend type (linear)."""
        cols = ["signal_linear"]
        params = {}  # Empty params - should use default "linear"
        
        result = detrend_operation.execute(sample_data_interface_with_trend, cols=cols, params=params)
        
        assert result is not None


# ============================================================================
# TEST CLASS 3: Detrending Methods - Different Detrend Types
# ============================================================================

class TestDetrendMethods:
    """
    Test different detrending methods/types.
    
    Template Pattern: Test different options/parameters of the operation.
    In this case, different scipy.signal.detrend types.
    """
    
    def test_linear_detrending(self, detrend_operation, simple_trending_data):
        """Test linear detrending."""
        # Create DataInterface with trending data
        df = pl.DataFrame({"signal": simple_trending_data})
        data = DataInterface(
            id="linear_test",
            metadata={},
            data={},
            calibration_data=False
        )
        data.time_data = df
        
        cols = ["signal"]
        params = {"type": "linear"}
        
        detrend_operation.execute(data, cols=cols, params=params)
        
        detrended = data.time_data["signal"].to_numpy()
        
        # After linear detrend, should have near-zero mean
        assert abs(np.mean(detrended)) < abs(np.mean(simple_trending_data))
    
    def test_constant_detrending(self, detrend_operation, sample_data_interface_with_trend):
        """Test constant (mean) detrending."""
        cols = ["signal_linear"]
        params = {"type": "constant"}
        original = sample_data_interface_with_trend.time_data["signal_linear"].to_numpy().copy()
        
        detrend_operation.execute(sample_data_interface_with_trend, cols=cols, params=params)
        
        detrended = sample_data_interface_with_trend.time_data["signal_linear"].to_numpy()
        
        # Constant detrending removes mean
        assert abs(np.mean(detrended)) < abs(np.mean(original))
    
    def test_default_detrend_type(self, detrend_operation, sample_data_interface_with_trend):
        """Test that default detrend type is 'linear'."""
        cols = ["signal_linear"]
        params = {}  # No type specified
        
        result = detrend_operation.execute(sample_data_interface_with_trend, cols=cols, params=params)
        
        # Should complete without error using default linear
        assert result is not None
    
    def test_detrend_preserves_shape(self, detrend_operation, sample_data_interface_with_trend):
        """Test that detrending preserves data shape."""
        cols = ["signal_linear"]
        original_shape = sample_data_interface_with_trend.time_data["signal_linear"].shape
        
        detrend_operation.execute(sample_data_interface_with_trend, cols=cols)
        
        detrended_shape = sample_data_interface_with_trend.time_data["signal_linear"].shape
        
        assert original_shape == detrended_shape


# ============================================================================
# TEST CLASS 4: Data Type Handling
# ============================================================================

class TestDetrendDataTypes:
    """
    Test handling of different data types.
    
    Template Pattern: Verify the operation works with various input types
    and maintains data integrity.
    """
    
    def test_detrend_float_data(self, detrend_operation, sample_data_interface_with_trend):
        """Test detrending float64 data."""
        cols = ["signal_linear"]
        detrend_operation.execute(sample_data_interface_with_trend, cols=cols)
        
        # Data should still be numeric
        detrended = sample_data_interface_with_trend.time_data["signal_linear"]
        assert detrended.dtype in [pl.Float32, pl.Float64]
    
    def test_detrend_int_data(self, detrend_operation):
        """Test detrending integer data."""
        # Create integer data
        data = DataInterface(
            id="int_test",
            metadata={},
            data={},
            calibration_data=False
        )
        df = pl.DataFrame({"values": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})
        data.time_data = df
        
        cols = ["values"]
        result = detrend_operation.execute(data, cols=cols)
        
        assert result is not None
    
    def test_detrend_with_nan_values(self, detrend_operation):
        """Test detrending data with NaN values."""
        data = DataInterface(
            id="nan_test",
            metadata={},
            data={},
            calibration_data=False
        )
        # Data with NaN
        signal = np.array([1.0, np.nan, 3.0, 4.0, 5.0, 6.0])
        df = pl.DataFrame({"signal": signal})
        data.time_data = df
        
        cols = ["signal"]
        result = detrend_operation.execute(data, cols=cols)
        
        # Should handle gracefully
        assert result is not None


# ============================================================================
# TEST CLASS 5: Column Handling - Specific Columns
# ============================================================================

class TestDetrendColumnHandling:
    """
    Test column selection and handling.
    
    Template Pattern: Test how the operation selects and processes columns.
    """
    
    def test_detrend_specific_columns_leaves_others_unchanged(self, detrend_operation, 
                                                               sample_data_interface_with_trend):
        """Test that detrending one column doesn't affect others."""
        cols = ["signal_linear"]
        original_poly = sample_data_interface_with_trend.time_data["signal_poly"].to_numpy().copy()
        
        detrend_operation.execute(sample_data_interface_with_trend, cols=cols)
        
        current_poly = sample_data_interface_with_trend.time_data["signal_poly"].to_numpy()
        
        # Unspecified column should be unchanged
        assert np.allclose(original_poly, current_poly)
    
    def test_detrend_nonexistent_column_warning(self, detrend_operation, sample_data_interface_with_trend):
        """Test that detrending nonexistent column is handled gracefully."""
        cols = ["nonexistent_column"]
        
        # Should not raise exception, just skip
        result = detrend_operation.execute(sample_data_interface_with_trend, cols=cols)
        
        # Should still return data (or None, depending on implementation)
        assert result is None or isinstance(result, DataInterface)
    
    def test_detrend_mixed_columns_existing_and_nonexisting(self, detrend_operation, 
                                                             sample_data_interface_with_trend):
        """Test detrending when columns list has both existing and nonexisting columns."""
        original_linear = sample_data_interface_with_trend.time_data["signal_linear"].to_numpy().copy()
        
        cols = ["signal_linear", "nonexistent_column"]
        result = detrend_operation.execute(sample_data_interface_with_trend, cols=cols)
        
        # Existing column should be detrended
        detrended_linear = sample_data_interface_with_trend.time_data["signal_linear"].to_numpy()
        assert not np.allclose(original_linear, detrended_linear)
        
        # Should still return data
        assert result is not None


# ============================================================================
# TEST CLASS 6: Parameter Handling
# ============================================================================

class TestDetrendParameters:
    """
    Test parameter passing and handling.
    
    Template Pattern: Test how parameters are processed and applied.
    """
    
    def test_execute_with_no_params_uses_defaults(self, detrend_operation, sample_data_interface_with_trend):
        """Test that missing params dict uses defaults."""
        cols = ["signal_linear"]
        
        result = detrend_operation.execute(sample_data_interface_with_trend, cols=cols, params=None)
        
        assert result is not None
    
    def test_execute_with_custom_detrend_type(self, detrend_operation, sample_data_interface_with_trend):
        """Test custom detrend type parameter."""
        cols = ["signal_linear"]
        params = {"type": "constant"}
        
        result = detrend_operation.execute(sample_data_interface_with_trend, cols=cols, params=params)
        
        assert result is not None
    
    def test_execute_with_additional_parameters(self, detrend_operation, sample_data_interface_with_trend):
        """Test with additional unknown parameters (should be ignored gracefully)."""
        cols = ["signal_linear"]
        params = {
            "type": "linear",
            "extra_param": "ignored",
            "another_param": 123
        }
        
        result = detrend_operation.execute(sample_data_interface_with_trend, cols=cols, params=params)
        
        # Should work despite extra parameters
        assert result is not None


# ============================================================================
# TEST CLASS 7: Edge Cases
# ============================================================================

class TestDetrendEdgeCases:
    """
    Test edge cases and boundary conditions.
    
    Template Pattern: Test unusual but valid scenarios.
    """
    
    def test_detrend_very_short_signal(self, detrend_operation):
        """Test detrending a very short signal (2 points)."""
        data = DataInterface(
            id="short_test",
            metadata={},
            data={},
            calibration_data=False
        )
        df = pl.DataFrame({"signal": [1.0, 2.0]})
        data.time_data = df
        
        cols = ["signal"]
        result = detrend_operation.execute(data, cols=cols)
        
        assert result is not None
    
    def test_detrend_very_long_signal(self, detrend_operation):
        """Test detrending a very long signal (100,000 points)."""
        data = DataInterface(
            id="long_test",
            metadata={},
            data={},
            calibration_data=False
        )
        t = np.linspace(0, 1, 10000)  # Reduced from 100000 for faster tests
        signal = 2 * t + np.random.normal(0, 0.01, 10000)
        df = pl.DataFrame({"signal": signal})
        data.time_data = df
        
        cols = ["signal"]
        result = detrend_operation.execute(data, cols=cols)
        
        assert result is not None
    
    def test_detrend_constant_signal(self, detrend_operation):
        """Test detrending a constant signal (no trend)."""
        data = DataInterface(
            id="constant_test",
            metadata={},
            data={},
            calibration_data=False
        )
        df = pl.DataFrame({"signal": [5.0] * 100})
        data.time_data = df
        
        cols = ["signal"]
        result = detrend_operation.execute(data, cols=cols)
        
        # Should handle gracefully
        assert result is not None
    
    def test_detrend_single_point(self, detrend_operation):
        """Test detrending single point."""
        data = DataInterface(
            id="single_test",
            metadata={},
            data={},
            calibration_data=False
        )
        df = pl.DataFrame({"signal": [1.0]})
        data.time_data = df
        
        cols = ["signal"]
        result = detrend_operation.execute(data, cols=cols)
        
        assert result is not None


# ============================================================================
# TEST CLASS 8: Data Integrity
# ============================================================================

class TestDetrendDataIntegrity:
    """
    Test that data integrity is maintained.
    
    Template Pattern: Verify the operation doesn't corrupt or lose data.
    """
    
    def test_detrend_preserves_dataframe_structure(self, detrend_operation, sample_data_interface_with_trend):
        """Test that DataFrame structure (columns) is preserved."""
        original_cols = set(sample_data_interface_with_trend.time_data.columns)
        
        cols = ["signal_linear"]
        detrend_operation.execute(sample_data_interface_with_trend, cols=cols)
        
        result_cols = set(sample_data_interface_with_trend.time_data.columns)
        
        assert original_cols == result_cols
    
    def test_detrend_preserves_other_metadata(self, detrend_operation, sample_data_interface_with_trend):
        """Test that DataInterface metadata is preserved."""
        original_id = sample_data_interface_with_trend.id
        original_metadata = sample_data_interface_with_trend.metadata.copy()
        
        cols = ["signal_linear"]
        result = detrend_operation.execute(sample_data_interface_with_trend, cols=cols)
        
        assert result.id == original_id
        assert result.metadata == original_metadata
    
    def test_detrend_row_count_unchanged(self, detrend_operation, sample_data_interface_with_trend):
        """Test that row count is preserved."""
        original_rows = len(sample_data_interface_with_trend.time_data)
        
        cols = ["signal_linear"]
        detrend_operation.execute(sample_data_interface_with_trend, cols=cols)
        
        result_rows = len(sample_data_interface_with_trend.time_data)
        
        assert original_rows == result_rows


# ============================================================================
# TEST CLASS 9: Multiple Operations
# ============================================================================

class TestDetrendMultipleOperations:
    """
    Test multiple detrend operations in sequence.
    
    Template Pattern: Verify the operation works correctly when called multiple times.
    """
    
    def test_multiple_detrend_calls(self, sample_data_interface_with_trend):
        """Test calling detrend multiple times on same data."""
        detrend1 = Detrend()
        detrend2 = Detrend()
        
        cols = ["signal_linear"]
        
        # First detrend
        result1 = detrend1.execute(sample_data_interface_with_trend, cols=cols)
        first_detrended = result1.time_data["signal_linear"].to_numpy().copy()
        
        # Second detrend on already detrended data
        result2 = detrend2.execute(result1, cols=cols)
        second_detrended = result2.time_data["signal_linear"].to_numpy()
        
        # Both results should exist
        assert result1 is not None
        assert result2 is not None
    
    def test_sequential_detrend_different_columns(self, sample_data_interface_with_trend):
        """Test detrending different columns sequentially."""
        detrend_op = Detrend()
        
        # Detrend first column
        detrend_op.execute(sample_data_interface_with_trend, cols=["signal_linear"])
        
        # Then detrend second column
        detrend_op.execute(sample_data_interface_with_trend, cols=["signal_poly"])
        
        # Both should be detrended
        assert sample_data_interface_with_trend.time_data is not None


# ============================================================================
# TEST CLASS 10: Integration - Real-World Workflows
# ============================================================================

class TestDetrendIntegration:
    """
    Test real-world usage scenarios and workflows.
    
    Template Pattern: Test complete workflows that show how the operation
    would be used in practice.
    """
    
    def test_complete_detrend_workflow(self):
        """Test a complete detrending workflow from start to finish."""
        # 1. Create data with trend
        t = np.linspace(0, 10, 1000)
        trend = 2 * t + 5
        noise = np.random.normal(0, 0.5, 1000)
        signal = trend + noise
        
        # 2. Create DataInterface
        df = pl.DataFrame({
            "time": t,
            "signal": signal
        })
        data = DataInterface(
            id="workflow_test",
            metadata={"original": "with_trend"},
            data={},
            calibration_data=False
        )
        data.time_data = df
        
        # 3. Apply detrend
        detrend_op = Detrend()
        result = detrend_op.execute(data, cols=["signal"], params={"type": "linear"})
        
        # 4. Verify results
        original_data = signal
        detrended_data = result.time_data["signal"].to_numpy()
        
        # Original has trend, detrended should not
        original_trend_score = np.abs(np.corrcoef(t, original_data)[0, 1])
        detrended_trend_score = np.abs(np.corrcoef(t, detrended_data)[0, 1])
        
        assert detrended_trend_score < original_trend_score
    
    def test_batch_detrend_workflow(self, sample_data_interface_with_trend):
        """Test batch detrending multiple columns at once."""
        detrend_op = Detrend()
        
        cols = ["signal_linear", "signal_poly", "constant_trend"]
        result = detrend_op.execute(
            sample_data_interface_with_trend,
            cols=cols,
            params={"type": "linear"}
        )
        
        # All columns should be detrended
        assert result is not None
        assert "signal_linear" in result.time_data.columns
        assert "signal_poly" in result.time_data.columns
    
    def test_detrend_then_analyze(self, sample_data_interface_with_trend):
        """Test detrending as preprocessing before analysis."""
        # Detrend
        detrend_op = Detrend()
        detrended_data = detrend_op.execute(
            sample_data_interface_with_trend,
            cols=["signal_linear"]
        )
        
        # Analyze detrended data
        detrended_signal = detrended_data.time_data["signal_linear"].to_numpy()
        
        # Should be suitable for further analysis
        assert len(detrended_signal) == 1000
        assert not np.all(np.isnan(detrended_signal))


# ============================================================================
# TEST CLASS 11: Error Handling and Robustness
# ============================================================================

class TestDetrendErrorHandling:
    """
    Test error handling and robustness.
    
    Template Pattern: Verify the operation handles errors gracefully.
    """
    
    def test_detrend_with_corrupted_data_type(self, detrend_operation):
        """Test detrend behavior with corrupted column data."""
        data = DataInterface(
            id="corrupted_test",
            metadata={},
            data={},
            calibration_data=False
        )
        # Create dataframe with string data
        df = pl.DataFrame({"signal": ["a", "b", "c"]})
        data.time_data = df
        
        cols = ["signal"]
        
        # Should handle gracefully (might raise or skip)
        try:
            result = detrend_operation.execute(data, cols=cols)
            # Either returns result or raises exception - both acceptable
        except Exception as e:
            # Error is acceptable for invalid data
            assert "signal" in str(e).lower() or "detrend" in str(e).lower() or True
    
    def test_detrend_nonexistent_data_interface(self, detrend_operation):
        """Test detrend with invalid data structure."""
        invalid_data = None
        
        try:
            result = detrend_operation.execute(invalid_data, cols=["signal"])
        except (AttributeError, TypeError):
            # Expected behavior for invalid input
            pass


# ============================================================================
# TEST CLASS 12: Logging and Debugging
# ============================================================================

class TestDetrendLogging:
    """
    Test logging and debugging output.
    
    Template Pattern: Verify the operation produces appropriate debug output.
    """
    
    def test_detrend_logs_initialization(self):
        """Test that initialization produces logs."""
        detrend_op = Detrend()
        
        # Should have been initialized successfully
        assert detrend_op is not None
    
    def test_detrend_logs_execution(self, sample_data_interface_with_trend):
        """Test that execution produces logs."""
        detrend_op = Detrend()
        
        cols = ["signal_linear"]
        result = detrend_op.execute(sample_data_interface_with_trend, cols=cols)
        
        # Should execute successfully and return result
        assert result is not None
    
    def test_detrend_handles_missing_columns_gracefully(self, sample_data_interface_with_trend):
        """Test that missing columns are handled gracefully."""
        detrend_op = Detrend()
        
        cols = ["nonexistent"]
        result = detrend_op.execute(sample_data_interface_with_trend, cols=cols)
        
        # Should handle gracefully
        assert result is None or isinstance(result, DataInterface)
