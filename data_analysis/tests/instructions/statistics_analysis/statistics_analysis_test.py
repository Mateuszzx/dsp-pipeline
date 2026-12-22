"""
Pytest test suite for statitstics_analysis.py module (StatisticsOperation interface).

This module contains comprehensive unit tests for the StatisticsOperation abstract base class,
testing all methods for correct behavior, error handling, and interface compliance.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock, call
from typing import Any
import numpy as np
import polars as pl
from scipy import stats as scipy_stats

from data_analysis.instructions.statistic_analysis.statitstics_analysis import StatisticsOperation
from data_analysis.data import DataInterface
from data_analysis.instructions.instruction import InstructionType, Operation


# Concrete implementations for testing
class ConcreteStatisticsOperation(StatisticsOperation):
    """Concrete implementation of StatisticsOperation for testing."""
    
    instruction_name = "test_statistics_op"
    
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


class DescriptiveStatisticsOperation(StatisticsOperation):
    """Descriptive statistics operation."""
    
    instruction_name = "descriptive_stats"
    
    def __init__(self):
        super().__init__()
        self.stats_computed = False
    
    def execute(self, data: Any, cols: list[str] | None = None, params: dict[str, Any] | None = None) -> Any:
        """Compute descriptive statistics."""
        if isinstance(data, np.ndarray):
            stats_dict = {
                "mean": np.mean(data),
                "median": np.median(data),
                "std": np.std(data),
                "var": np.var(data),
                "min": np.min(data),
                "max": np.max(data),
                "q25": np.percentile(data, 25),
                "q75": np.percentile(data, 75)
            }
            self.stats_computed = True
            return stats_dict
        elif isinstance(data, pl.DataFrame) and cols:
            col_data = data[cols[0]].to_numpy()
            stats_dict = {
                "mean": np.mean(col_data),
                "median": np.median(col_data),
                "std": np.std(col_data),
                "count": len(col_data)
            }
            self.stats_computed = True
            return stats_dict
        return data


class CorrelationOperation(StatisticsOperation):
    """Correlation statistics operation."""
    
    instruction_name = "correlation_stats"
    
    def __init__(self):
        super().__init__()
        self.correlation_computed = False
    
    def execute(self, data: Any, cols: list[str] | None = None, params: dict[str, Any] | None = None) -> Any:
        """Compute correlations."""
        if isinstance(data, pl.DataFrame) and cols and len(cols) >= 2:
            col1 = data[cols[0]].to_numpy()
            col2 = data[cols[1]].to_numpy()
            corr = np.corrcoef(col1, col2)[0, 1]
            self.correlation_computed = True
            return {"correlation": corr, "columns": cols[:2]}
        return data


class HypothesisTestOperation(StatisticsOperation):
    """Hypothesis testing operation."""
    
    instruction_name = "hypothesis_test"
    
    def __init__(self):
        super().__init__()
        self.test_performed = False
    
    def execute(self, data: Any, cols: list[str] | None = None, params: dict[str, Any] | None = None) -> Any:
        """Perform hypothesis test."""
        test_type = params.get("test", "ttest") if params else "ttest"
        
        if isinstance(data, np.ndarray):
            if test_type == "ttest":
                t_stat, p_value = scipy_stats.ttest_1samp(data, popmean=np.mean(data))
            elif test_type == "normaltest":
                stat, p_value = scipy_stats.normaltest(data)
                t_stat = stat
            else:
                t_stat, p_value = 0, 1.0
            
            self.test_performed = True
            return {"statistic": t_stat, "p_value": p_value, "test": test_type}
        return data


class DistributionFitOperation(StatisticsOperation):
    """Distribution fitting operation."""
    
    instruction_name = "distribution_fit"
    
    def __init__(self):
        super().__init__()
        self.fit_performed = False
    
    def execute(self, data: Any, cols: list[str] | None = None, params: dict[str, Any] | None = None) -> Any:
        """Fit distribution to data."""
        dist_type = params.get("distribution", "normal") if params else "normal"
        
        if isinstance(data, np.ndarray):
            data_clean = data[~np.isnan(data)]
            
            if dist_type == "normal":
                mu, sigma = scipy_stats.norm.fit(data_clean)
                params_fit = {"mu": mu, "sigma": sigma}
            elif dist_type == "lognormal":
                s, loc, scale = scipy_stats.lognorm.fit(data_clean)
                params_fit = {"s": s, "loc": loc, "scale": scale}
            else:
                params_fit = {}
            
            self.fit_performed = True
            return {"distribution": dist_type, "parameters": params_fit}
        return data


@pytest.fixture
def sample_data_interface():
    """Create a sample DataInterface with statistical data."""
    np.random.seed(42)
    # Create normal distribution data
    data1 = np.random.normal(loc=10, scale=2, size=1000)
    data2 = np.random.normal(loc=20, scale=3, size=1000)
    
    df = pl.DataFrame({
        "x": data1,
        "y": data2,
        "group": ["A"] * 500 + ["B"] * 500
    })
    
    data = DataInterface(
        id="test_statistics_data",
        metadata={"source": "test", "distribution": "normal"},
        data={"samples": data1},
        calibration_data=False
    )
    data.time_data = df
    
    return data


@pytest.fixture
def statistics_operation():
    """Create a concrete statistics operation instance."""
    return ConcreteStatisticsOperation()


@pytest.fixture
def descriptive_stats_op():
    """Create descriptive statistics operation instance."""
    return DescriptiveStatisticsOperation()


@pytest.fixture
def correlation_op():
    """Create correlation operation instance."""
    return CorrelationOperation()


@pytest.fixture
def hypothesis_test_op():
    """Create hypothesis test operation instance."""
    return HypothesisTestOperation()


@pytest.fixture
def distribution_fit_op():
    """Create distribution fit operation instance."""
    return DistributionFitOperation()


@pytest.fixture
def normal_data():
    """Create normally distributed data."""
    np.random.seed(42)
    return np.random.normal(loc=0, scale=1, size=1000)


@pytest.fixture
def skewed_data():
    """Create skewed distributed data."""
    np.random.seed(42)
    return np.random.gamma(shape=2, scale=2, size=1000)


class TestStatisticsOperationInterface:
    """Tests for StatisticsOperation interface compliance."""
    
    def test_statistics_operation_is_abstract(self):
        """Test that StatisticsOperation is abstract."""
        with pytest.raises(TypeError):
            StatisticsOperation()
    
    def test_statistics_operation_requires_execute(self):
        """Test that StatisticsOperation requires execute implementation."""
        class IncompleteStatsOp(StatisticsOperation):
            instruction_name = "incomplete"
            
            def __init__(self):
                super().__init__()
        
        with pytest.raises(TypeError):
            IncompleteStatsOp()
    
    def test_concrete_statistics_operation_can_be_instantiated(self):
        """Test that concrete implementation can be instantiated."""
        op = ConcreteStatisticsOperation()
        assert op is not None
        assert isinstance(op, StatisticsOperation)
    
    def test_statistics_operation_inherits_from_operation(self):
        """Test that StatisticsOperation inherits from Operation."""
        assert issubclass(StatisticsOperation, Operation)


class TestStatisticsInstructionType:
    """Tests for StatisticsOperation instruction type."""
    
    def test_instruction_type_is_statistics_analysis(self, statistics_operation):
        """Test that instruction_type is STATISTICS_ANALYSIS."""
        assert statistics_operation.instruction_type == InstructionType.STATISTICS_ANALYSIS
    
    def test_instruction_type_class_level(self):
        """Test instruction_type at class level."""
        assert StatisticsOperation.instruction_type == InstructionType.STATISTICS_ANALYSIS
    
    def test_instruction_name_attribute(self, statistics_operation):
        """Test that instruction_name is defined."""
        assert hasattr(statistics_operation, 'instruction_name')
        assert statistics_operation.instruction_name == "test_statistics_op"


class TestStatisticsExecuteMethod:
    """Tests for execute method functionality."""
    
    def test_execute_returns_data(self, statistics_operation, sample_data_interface):
        """Test that execute returns data."""
        result = statistics_operation.execute(sample_data_interface)
        
        assert result is not None
        assert result == sample_data_interface
    
    def test_execute_with_numpy_array(self, statistics_operation, normal_data):
        """Test execute with numpy array."""
        result = statistics_operation.execute(normal_data)
        
        assert result is not None
        assert statistics_operation.execute_called is True
    
    def test_execute_with_dataframe(self, statistics_operation, sample_data_interface):
        """Test execute with DataFrame."""
        result = statistics_operation.execute(sample_data_interface.time_data)
        
        assert result is not None
        assert statistics_operation.execute_called is True
    
    def test_execute_with_columns(self, statistics_operation, sample_data_interface):
        """Test execute with columns parameter."""
        cols = ["x", "y"]
        result = statistics_operation.execute(sample_data_interface, cols=cols)
        
        assert statistics_operation.last_cols == cols
        assert result == sample_data_interface
    
    def test_execute_with_parameters(self, statistics_operation, sample_data_interface):
        """Test execute with parameters."""
        params = {"method": "mean", "confidence": 0.95}
        result = statistics_operation.execute(sample_data_interface, params=params)
        
        assert statistics_operation.last_params == params
        assert result == sample_data_interface
    
    def test_execute_with_all_parameters(self, statistics_operation, sample_data_interface):
        """Test execute with all parameters."""
        cols = ["x"]
        params = {"method": "median"}
        
        result = statistics_operation.execute(sample_data_interface, cols=cols, params=params)
        
        assert statistics_operation.last_cols == cols
        assert statistics_operation.last_params == params
        assert result == sample_data_interface
    
    def test_execute_with_none_columns(self, statistics_operation, sample_data_interface):
        """Test execute with None columns."""
        result = statistics_operation.execute(sample_data_interface, cols=None)
        
        assert statistics_operation.last_cols is None
        assert result == sample_data_interface
    
    def test_execute_with_none_parameters(self, statistics_operation, sample_data_interface):
        """Test execute with None parameters."""
        result = statistics_operation.execute(sample_data_interface, params=None)
        
        assert statistics_operation.last_params is None
        assert result == sample_data_interface
    
    def test_execute_with_empty_columns(self, statistics_operation, sample_data_interface):
        """Test execute with empty columns list."""
        result = statistics_operation.execute(sample_data_interface, cols=[])
        
        assert statistics_operation.last_cols == []
    
    def test_execute_with_empty_parameters(self, statistics_operation, sample_data_interface):
        """Test execute with empty parameters dict."""
        result = statistics_operation.execute(sample_data_interface, params={})
        
        assert statistics_operation.last_params == {}


class TestDescriptiveStatistics:
    """Tests for descriptive statistics operation."""
    
    def test_descriptive_stats_with_array(self, descriptive_stats_op, normal_data):
        """Test descriptive statistics on array."""
        result = descriptive_stats_op.execute(normal_data)
        
        assert result is not None
        assert descriptive_stats_op.stats_computed is True
        assert "mean" in result
        assert "median" in result
        assert "std" in result
    
    def test_descriptive_stats_output(self, descriptive_stats_op, normal_data):
        """Test descriptive statistics output."""
        result = descriptive_stats_op.execute(normal_data)
        
        assert isinstance(result["mean"], (float, np.floating))
        assert isinstance(result["median"], (float, np.floating))
        assert isinstance(result["std"], (float, np.floating))
        assert result["std"] > 0
    
    def test_descriptive_stats_with_dataframe(self, descriptive_stats_op, sample_data_interface):
        """Test descriptive stats on DataFrame."""
        cols = ["x"]
        result = descriptive_stats_op.execute(sample_data_interface.time_data, cols=cols)
        
        assert descriptive_stats_op.stats_computed is True
    
    def test_descriptive_stats_quartiles(self, descriptive_stats_op, normal_data):
        """Test quartile computation."""
        result = descriptive_stats_op.execute(normal_data)
        
        assert "q25" in result
        assert "q75" in result
        assert result["q25"] < result["median"]
        assert result["median"] < result["q75"]


class TestCorrelationStatistics:
    """Tests for correlation statistics operation."""
    
    def test_correlation_basic(self, correlation_op, sample_data_interface):
        """Test basic correlation computation."""
        cols = ["x", "y"]
        result = correlation_op.execute(sample_data_interface.time_data, cols=cols)
        
        assert result is not None
        assert correlation_op.correlation_computed is True
        assert "correlation" in result
    
    def test_correlation_value_range(self, correlation_op, sample_data_interface):
        """Test correlation is in valid range."""
        cols = ["x", "y"]
        result = correlation_op.execute(sample_data_interface.time_data, cols=cols)
        
        corr = result["correlation"]
        assert -1 <= corr <= 1
    
    def test_correlation_self_correlation(self, correlation_op, sample_data_interface):
        """Test self-correlation equals 1."""
        df = sample_data_interface.time_data
        cols = ["x", "x"]  # Same column
        result = correlation_op.execute(df, cols=cols)
        
        # Self-correlation should be close to 1
        assert result["correlation"] > 0.99


class TestHypothesisTest:
    """Tests for hypothesis testing operation."""
    
    def test_hypothesis_test_ttest(self, hypothesis_test_op, normal_data):
        """Test t-test hypothesis test."""
        params = {"test": "ttest"}
        result = hypothesis_test_op.execute(normal_data, params=params)
        
        assert result is not None
        assert hypothesis_test_op.test_performed is True
        assert "statistic" in result
        assert "p_value" in result
    
    def test_hypothesis_test_normaltest(self, hypothesis_test_op, normal_data):
        """Test normality test."""
        params = {"test": "normaltest"}
        result = hypothesis_test_op.execute(normal_data, params=params)
        
        assert hypothesis_test_op.test_performed is True
        assert "p_value" in result
        assert 0 <= result["p_value"] <= 1
    
    def test_hypothesis_test_p_value_valid(self, hypothesis_test_op, normal_data):
        """Test p-value is in valid range."""
        result = hypothesis_test_op.execute(normal_data)
        
        assert 0 <= result["p_value"] <= 1


class TestDistributionFit:
    """Tests for distribution fitting operation."""
    
    def test_distribution_fit_normal(self, distribution_fit_op, normal_data):
        """Test fitting normal distribution."""
        params = {"distribution": "normal"}
        result = distribution_fit_op.execute(normal_data, params=params)
        
        assert result is not None
        assert distribution_fit_op.fit_performed is True
        assert result["distribution"] == "normal"
        assert "parameters" in result
    
    def test_distribution_fit_lognormal(self, distribution_fit_op):
        """Test fitting lognormal distribution."""
        # Create lognormal data
        np.random.seed(42)
        lognorm_data = np.random.lognormal(mean=0, sigma=1, size=1000)
        
        params = {"distribution": "lognormal"}
        result = distribution_fit_op.execute(lognorm_data, params=params)
        
        assert distribution_fit_op.fit_performed is True
        assert result["distribution"] == "lognormal"
    
    def test_distribution_fit_default(self, distribution_fit_op, normal_data):
        """Test default distribution fitting."""
        result = distribution_fit_op.execute(normal_data)
        
        assert distribution_fit_op.fit_performed is True


class TestStatisticsDataTypes:
    """Tests for handling different data types."""
    
    def test_execute_with_list(self, statistics_operation):
        """Test execute with list data."""
        data = list(np.random.normal(0, 1, 100))
        result = statistics_operation.execute(data)
        
        assert statistics_operation.execute_called is True
    
    def test_execute_with_2d_array(self, statistics_operation):
        """Test execute with 2D numpy array."""
        data = np.random.randn(100, 10)
        result = statistics_operation.execute(data)
        
        assert statistics_operation.execute_called is True
    
    def test_execute_with_polars_dataframe(self, statistics_operation, sample_data_interface):
        """Test execute with polars DataFrame."""
        df = sample_data_interface.time_data
        result = statistics_operation.execute(df)
        
        assert statistics_operation.execute_called is True


class TestStatisticsParameterVariations:
    """Tests for parameter variations."""
    
    def test_execute_with_complex_parameters(self, statistics_operation, sample_data_interface):
        """Test with complex nested parameters."""
        params = {
            "method": "descriptive",
            "confidence": 0.95,
            "config": {
                "quantiles": [0.25, 0.5, 0.75],
                "include_count": True,
                "precision": 4
            },
            "filter": {"outliers": True}
        }
        
        result = statistics_operation.execute(sample_data_interface, params=params)
        
        assert statistics_operation.last_params == params
    
    def test_execute_with_many_columns(self, statistics_operation, sample_data_interface):
        """Test with many columns."""
        cols = [f"col_{i}" for i in range(100)]
        result = statistics_operation.execute(sample_data_interface, cols=cols)
        
        assert statistics_operation.last_cols == cols
    
    def test_execute_with_special_parameters(self, statistics_operation, sample_data_interface):
        """Test with special parameters."""
        params = {
            "method": "Pearson",
            "test_name": "t-test çµ±è¨ˆåˆ†æž",
            "description": "Statistical analysis with special chars: Î±Î²Î³"
        }
        
        result = statistics_operation.execute(sample_data_interface, params=params)
        
        assert statistics_operation.last_params == params


class TestStatisticsEdgeCases:
    """Tests for edge cases."""
    
    def test_execute_with_empty_array(self, statistics_operation):
        """Test execute with empty array."""
        data = np.array([])
        result = statistics_operation.execute(data)
        
        assert statistics_operation.execute_called is True
    
    def test_execute_with_single_value(self, statistics_operation):
        """Test execute with single value."""
        data = np.array([1.0])
        result = statistics_operation.execute(data)
        
        assert statistics_operation.execute_called is True
    
    def test_execute_with_large_data(self, statistics_operation):
        """Test execute with large dataset."""
        data = np.random.randn(100000)
        result = statistics_operation.execute(data)
        
        assert statistics_operation.execute_called is True
    
    def test_execute_with_nan_values(self, statistics_operation):
        """Test execute with NaN values."""
        data = np.array([1.0, np.nan, 3.0, 4.0, np.nan, 6.0])
        result = statistics_operation.execute(data)
        
        assert statistics_operation.execute_called is True
    
    def test_execute_with_inf_values(self, statistics_operation):
        """Test execute with infinite values."""
        data = np.array([1.0, np.inf, 3.0, 4.0, -np.inf, 6.0])
        result = statistics_operation.execute(data)
        
        assert statistics_operation.execute_called is True
    
    def test_execute_with_constant_values(self, statistics_operation):
        """Test execute with constant values."""
        data = np.array([5.0, 5.0, 5.0, 5.0, 5.0])
        result = statistics_operation.execute(data)
        
        assert statistics_operation.execute_called is True


class TestStatisticsInheritance:
    """Tests for inheritance and method resolution."""
    
    def test_statistics_operation_has_execute_method(self, statistics_operation):
        """Test that operation has execute method."""
        assert hasattr(statistics_operation, 'execute')
        assert callable(statistics_operation.execute)
    
    def test_method_resolution_order(self):
        """Test method resolution order."""
        mro = ConcreteStatisticsOperation.__mro__
        
        # Check that StatisticsOperation comes before Operation
        stats_op_index = mro.index(StatisticsOperation)
        operation_index = mro.index(Operation)
        
        assert stats_op_index < operation_index


class TestStatisticsMultipleOperations:
    """Tests for multiple operations."""
    
    def test_multiple_execute_calls(self, statistics_operation, sample_data_interface):
        """Test multiple execute calls."""
        statistics_operation.execute(sample_data_interface)
        statistics_operation.execute(sample_data_interface)
        statistics_operation.execute(sample_data_interface)
        
        assert statistics_operation.execute_called is True
    
    def test_different_statistics_operations(self, descriptive_stats_op, correlation_op, 
                                            hypothesis_test_op, sample_data_interface):
        """Test different statistics operations."""
        # Descriptive stats
        desc_result = descriptive_stats_op.execute(sample_data_interface.time_data["x"].to_numpy())
        assert descriptive_stats_op.stats_computed is True
        
        # Correlation
        corr_result = correlation_op.execute(sample_data_interface.time_data, cols=["x", "y"])
        assert correlation_op.correlation_computed is True
        
        # Hypothesis test
        test_result = hypothesis_test_op.execute(sample_data_interface.time_data["x"].to_numpy())
        assert hypothesis_test_op.test_performed is True


class TestStatisticsDataDistributions:
    """Tests with different data distributions."""
    
    def test_with_normal_distribution(self, descriptive_stats_op, normal_data):
        """Test with normally distributed data."""
        result = descriptive_stats_op.execute(normal_data)
        
        assert descriptive_stats_op.stats_computed is True
        # For normal distribution, mean â‰ˆ median
        assert abs(result["mean"] - result["median"]) < 0.5
    
    def test_with_uniform_distribution(self, statistics_operation):
        """Test with uniformly distributed data."""
        np.random.seed(42)
        uniform_data = np.random.uniform(0, 10, 1000)
        
        result = statistics_operation.execute(uniform_data)
        assert statistics_operation.execute_called is True
    
    def test_with_skewed_distribution(self, statistics_operation, skewed_data):
        """Test with skewed distribution."""
        result = statistics_operation.execute(skewed_data)
        assert statistics_operation.execute_called is True


class TestStatisticsIntegration:
    """Integration tests."""
    
    def test_full_statistical_analysis_workflow(self, sample_data_interface):
        """Test complete statistical analysis workflow."""
        # Get data
        x_data = sample_data_interface.time_data["x"].to_numpy()
        
        # Descriptive stats
        desc_op = DescriptiveStatisticsOperation()
        desc_result = desc_op.execute(x_data)
        assert desc_op.stats_computed is True
        
        # Distribution fit
        fit_op = DistributionFitOperation()
        fit_result = fit_op.execute(x_data)
        assert fit_op.fit_performed is True
    
    def test_statistics_analysis_chain(self, sample_data_interface):
        """Test chaining statistics operations."""
        op1 = ConcreteStatisticsOperation()
        op2 = ConcreteStatisticsOperation()
        
        # First operation
        result1 = op1.execute(sample_data_interface)
        
        # Second operation on result
        result2 = op2.execute(result1)
        
        assert result1 == sample_data_interface
        assert result2 == sample_data_interface
    
    def test_comprehensive_statistical_summary(self, sample_data_interface):
        """Test comprehensive statistical summary."""
        desc_op = DescriptiveStatisticsOperation()
        corr_op = CorrelationOperation()
        
        # Descriptive stats for each column
        x_stats = desc_op.execute(sample_data_interface.time_data["x"].to_numpy())
        assert "mean" in x_stats
        
        # Correlation between columns
        corr_result = corr_op.execute(sample_data_interface.time_data, cols=["x", "y"])
        assert "correlation" in corr_result
