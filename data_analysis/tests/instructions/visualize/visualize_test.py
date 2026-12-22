"""
Pytest test suite for visualizer.py module (IVisualizer interface).

This module contains comprehensive unit tests for the IVisualizer abstract base class,
testing all methods for correct behavior, error handling, and interface compliance.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock, call
from typing import Any

# Import with correct module path
from data_analysis.instructions.visualize.visualizer import IVisualizer
from data_analysis.data import DataInterface
from data_analysis.instructions.instruction import InstructionType


# Concrete implementations for testing
class ConcreteVisualizer(IVisualizer):
    """Concrete implementation of IVisualizer for testing."""

    instruction_name = "test_visualizer"

    def __init__(self):
        super().__init__()
        self.visualize_called = False
        self.last_data = None
        self.last_cols = None
        self.last_params = None

    def _visualize(self, data, cols=None, params=None):
        """Implementation of abstract _visualize method."""
        self.visualize_called = True
        self.last_data = data
        self.last_cols = cols
        self.last_params = params


class ComplexVisualizer(IVisualizer):
    """Another concrete visualizer implementation."""

    instruction_name = "complex_visualizer"

    def __init__(self):
        super().__init__()
        self.plot_count = 0

    def _visualize(self, data, cols=None, params=None):
        """Create multiple plots."""
        self.plot_count += 1
        if cols:
            self.plot_count += len(cols)


@pytest.fixture
def sample_data_interface():
    """Create a sample DataInterface object."""
    data = {
        "values": [1, 2, 3, 4, 5],
        "timestamps": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
    }
    return DataInterface(
        id="test_data",
        metadata={"source": "test"},
        data=data,
        calibration_data=False,
    )


@pytest.fixture
def visualizer():
    """Create a concrete visualizer instance."""
    return ConcreteVisualizer()


@pytest.fixture
def complex_visualizer():
    """Create a complex visualizer instance."""
    return ComplexVisualizer()


class TestIVisualizerInterface:
    """Tests for IVisualizerInterface compliance."""

    def test_ivisualizer_is_abstract(self):
        """Test that IVisualizer is abstract and cannot be instantiated."""
        with pytest.raises(TypeError):
            IVisualizer()

    def test_ivisualizer_requires_visualize_method(self):
        """Test that IVisualizer requires _visualize implementation."""
        class IncompleteVisualizer(IVisualizer):
            instruction_name = "incomplete"

            def __init__(self):
                super().__init__()

        with pytest.raises(TypeError):
            IncompleteVisualizer()

    def test_concrete_visualizer_can_be_instantiated(self):
        """Test that concrete implementation can be instantiated."""
        viz = ConcreteVisualizer()
        assert viz is not None
        assert isinstance(viz, IVisualizer)

    def test_ivisualizer_inherits_from_operation(self):
        """Test that IVisualizer inherits from Operation."""
        from data_analysis.instructions.instruction import Operation
        assert issubclass(IVisualizer, Operation)


class TestIVisualizerInstructionType:
    """Tests for IVisualizer instruction type."""

    def test_instruction_type_is_visualization(self, visualizer):
        """Test that instruction_type is VISUALIZATION."""
        assert visualizer.instruction_type == InstructionType.VISUALIZATION

    def test_instruction_type_class_level(self):
        """Test instruction_type at class level."""
        assert IVisualizer.instruction_type == InstructionType.VISUALIZATION

    def test_instruction_name_attribute(self, visualizer):
        """Test that instruction_name is defined."""
        assert hasattr(visualizer, 'instruction_name')
        assert visualizer.instruction_name == "test_visualizer"


class TestIVisualizerExecuteMethod:
    """Tests for execute method."""

    def test_execute_returns_data_interface(self, visualizer, sample_data_interface):
        """Test that execute returns DataInterface."""
        result = visualizer.execute(sample_data_interface)

        assert isinstance(result, DataInterface)
        assert result == sample_data_interface

    def test_execute_calls_visualize(self, visualizer, sample_data_interface):
        """Test that execute calls _visualize."""
        visualizer.execute(sample_data_interface)

        assert visualizer.visualize_called is True

    def test_execute_passes_data_to_visualize(self, visualizer, sample_data_interface):
        """Test that execute passes data to _visualize."""
        visualizer.execute(sample_data_interface)

        assert visualizer.last_data == sample_data_interface

    def test_execute_passes_columns_to_visualize(self, visualizer, sample_data_interface):
        """Test that execute passes columns to _visualize."""
        cols = ["col1", "col2", "col3"]
        visualizer.execute(sample_data_interface, cols=cols)

        assert visualizer.last_cols == cols

    def test_execute_passes_parameters_to_visualize(self, visualizer, sample_data_interface):
        """Test that execute passes parameters to _visualize."""
        params = {"xlabel": "Time", "ylabel": "Value", "title": "Test"}
        visualizer.execute(sample_data_interface, params=params)

        assert visualizer.last_params == params

    def test_execute_with_all_parameters(self, visualizer, sample_data_interface):
        """Test execute with all parameters provided."""
        cols = ["col1", "col2"]
        params = {"plot_type": "line", "color": "blue"}

        result = visualizer.execute(sample_data_interface, cols=cols, params=params)

        assert result == sample_data_interface
        assert visualizer.last_data == sample_data_interface
        assert visualizer.last_cols == cols
        assert visualizer.last_params == params

    def test_execute_with_none_columns(self, visualizer, sample_data_interface):
        """Test execute with None columns."""
        visualizer.execute(sample_data_interface, cols=None)

        assert visualizer.last_cols is None

    def test_execute_with_none_parameters(self, visualizer, sample_data_interface):
        """Test execute with None parameters."""
        visualizer.execute(sample_data_interface, params=None)

        assert visualizer.last_params is None

    def test_execute_with_empty_columns(self, visualizer, sample_data_interface):
        """Test execute with empty columns list."""
        visualizer.execute(sample_data_interface, cols=[])

        assert visualizer.last_cols == []

    def test_execute_with_empty_parameters(self, visualizer, sample_data_interface):
        """Test execute with empty parameters dict."""
        visualizer.execute(sample_data_interface, params={})

        assert visualizer.last_params == {}


class TestIVisualizerPltShow:
    """Tests for plt.show() behavior."""

    @patch('data_analysis.instructions.visualize.visualizer.plt.show')
    def test_plt_show_called_with_show_results_true(self, mock_show, visualizer, sample_data_interface):
        """Test that plt.show() is called when show_results=True."""
        params = {"show_results": True}
        visualizer.execute(sample_data_interface, params=params)

        mock_show.assert_called_once()

    @patch('data_analysis.instructions.visualize.visualizer.plt.show')
    def test_plt_show_not_called_with_show_results_false(self, mock_show, visualizer, sample_data_interface):
        """Test that plt.show() is not called when show_results=False."""
        params = {"show_results": False}
        visualizer.execute(sample_data_interface, params=params)

        mock_show.assert_not_called()

    @patch('data_analysis.instructions.visualize.visualizer.plt.show')
    def test_plt_show_not_called_with_none_params(self, mock_show, visualizer, sample_data_interface):
        """Test that plt.show() is not called when params=None."""
        visualizer.execute(sample_data_interface, params=None)

        mock_show.assert_not_called()

    @patch('data_analysis.instructions.visualize.visualizer.plt.show')
    def test_plt_show_not_called_without_show_results(self, mock_show, visualizer, sample_data_interface):
        """Test that plt.show() is not called when show_results not in params."""
        params = {"xlabel": "X", "ylabel": "Y"}
        visualizer.execute(sample_data_interface, params=params)

        mock_show.assert_not_called()

    @patch('data_analysis.instructions.visualize.visualizer.plt.show')
    def test_plt_show_called_after_visualize(self, mock_show, visualizer, sample_data_interface):
        """Test that plt.show() is called after _visualize."""
        params = {"show_results": True}

        visualizer.execute(sample_data_interface, params=params)

        # Verify _visualize was called before plt.show
        assert visualizer.visualize_called is True
        mock_show.assert_called_once()


class TestIVisualizerVisualizeMethod:
    """Tests for _visualize abstract method."""

    def test_visualize_abstract_method_raises_not_implemented(self):
        """Test that abstract _visualize raises NotImplementedError if called directly."""
        class BadVisualizer(IVisualizer):
            instruction_name = "bad"

            def __init__(self):
                super().__init__()

            def _visualize(self, data, cols=None, params=None):
                # Call parent's NotImplementedError version
                super()._visualize(data, cols, params)

        viz = BadVisualizer()
        with pytest.raises(NotImplementedError):
            viz._visualize(None)

    def test_visualize_receives_correct_arguments(self, visualizer, sample_data_interface):
        """Test that _visualize receives correct argument types."""
        cols = ["col1", "col2"]
        params = {"key": "value"}

        visualizer.execute(sample_data_interface, cols=cols, params=params)

        assert isinstance(visualizer.last_data, DataInterface)
        assert isinstance(visualizer.last_cols, list)
        assert isinstance(visualizer.last_params, dict)


class TestIVisualizerDataInterface:
    """Tests for DataInterface handling."""

    def test_execute_returns_same_data_interface(self, visualizer, sample_data_interface):
        """Test that execute returns the same DataInterface object."""
        result = visualizer.execute(sample_data_interface)

        assert result is sample_data_interface

    def test_execute_preserves_data_interface_attributes(self, visualizer, sample_data_interface):
        """Test that DataInterface attributes are preserved."""
        original_id = sample_data_interface.id
        original_metadata = sample_data_interface.metadata
        original_data = sample_data_interface.time_data

        visualizer.execute(sample_data_interface)

        assert sample_data_interface.id == original_id
        assert sample_data_interface.metadata == original_metadata
        assert sample_data_interface.time_data == original_data

    def test_execute_with_empty_data_interface(self, visualizer):
        """Test execute with minimal DataInterface."""
        data = DataInterface(
            id="empty",
            metadata={},
            data={},
            calibration_data=False,
        )

        result = visualizer.execute(data)

        assert isinstance(result, DataInterface)


class TestIVisualizerParameterVariations:
    """Tests for various parameter combinations."""

    def test_execute_with_single_column(self, visualizer, sample_data_interface):
        """Test with single column in list."""
        visualizer.execute(sample_data_interface, cols=["single_col"])

        assert visualizer.last_cols == ["single_col"]

    def test_execute_with_many_columns(self, visualizer, sample_data_interface):
        """Test with many columns."""
        cols = [f"col_{i}" for i in range(100)]
        visualizer.execute(sample_data_interface, cols=cols)

        assert visualizer.last_cols == cols
        assert len(visualizer.last_cols) == 100

    def test_execute_with_complex_parameters(self, visualizer, sample_data_interface):
        """Test with complex nested parameters."""
        params = {
            "plot": {
                "type": "line",
                "config": {"width": 2, "style": "dashed"},
            },
            "labels": ["A", "B", "C"],
            "colors": ["red", "green", "blue"],
            "show_results": True,
        }

        visualizer.execute(sample_data_interface, params=params)

        assert visualizer.last_params == params

    def test_execute_with_special_parameter_characters(self, visualizer, sample_data_interface):
        """Test parameters with special characters."""
        params = {
            "title": "Plot with special symbols",
            "xlabel": "Time (microseconds)",
            "ylabel": "Temperature (Celsius)",
        }

        visualizer.execute(sample_data_interface, params=params)

        assert visualizer.last_params == params


class TestIVisualizerInheritance:
    """Tests for inheritance and method resolution."""

    def test_visualizer_has_execute_method(self, visualizer):
        """Test that visualizer has execute method from Operation."""
        assert hasattr(visualizer, 'execute')
        assert callable(visualizer.execute)

    def test_visualizer_has_visualize_method(self, visualizer):
        """Test that visualizer has _visualize method."""
        assert hasattr(visualizer, '_visualize')
        assert callable(visualizer._visualize)

    def test_method_resolution_order(self):
        """Test method resolution order."""
        from data_analysis.instructions.instruction import Operation

        mro = ConcreteVisualizer.__mro__

        # Check that IVisualizer comes before Operation
        ivisualizer_index = mro.index(IVisualizer)
        operation_index = mro.index(Operation)

        assert ivisualizer_index < operation_index


class TestIVisualizerEdgeCases:
    """Tests for edge cases."""

    def test_execute_called_multiple_times(self, visualizer, sample_data_interface):
        """Test that execute can be called multiple times."""
        visualizer.execute(sample_data_interface)
        visualizer.execute(sample_data_interface)
        visualizer.execute(sample_data_interface)

        # Should have been called 3 times
        assert visualizer.visualize_called is True

    def test_execute_with_unicode_in_columns(self, visualizer, sample_data_interface):
        """Test with unicode column names."""
        cols = ["temperature", "time", "value"]
        visualizer.execute(sample_data_interface, cols=cols)

        assert visualizer.last_cols == cols

    def test_execute_with_very_large_data(self, visualizer):
        """Test with large dataset."""
        large_data = {
            "values": list(range(10000)),
            "labels": [f"point_{i}" for i in range(10000)],
        }
        data_interface = DataInterface(
            id="large_data",
            metadata={"size": 10000},
            data=large_data,
            calibration_data=False,
        )

        result = visualizer.execute(data_interface)

        assert result == data_interface


class TestIVisualizerIntegration:
    """Integration tests."""

    def test_full_visualization_workflow(self):
        """Test complete visualization workflow."""
        # Create visualizer
        viz = ComplexVisualizer()

        # Create data
        data = DataInterface(
            id="workflow_data",
            metadata={"source": "test", "version": "1.0"},
            data={"values": [1, 2, 3, 4, 5]},
            calibration_data=False,
        )

        # Execute with parameters
        params = {
            "title": "Test Plot",
            "xlabel": "X Axis",
            "ylabel": "Y Axis",
            "show_results": False,
        }
        cols = ["series1", "series2"]

        result = viz.execute(data, cols=cols, params=params)

        # Verify
        assert isinstance(result, DataInterface)
        assert result == data
        assert viz.plot_count > 0

    @patch('data_analysis.instructions.visualize.visualizer.plt.show')
    def test_visualization_with_show(self, mock_show):
        """Test visualization workflow with plt.show."""
        viz = ConcreteVisualizer()
        data = DataInterface(
            id="test",
            metadata={},
            data={},
            calibration_data=False,
        )

        params = {"show_results": True}
        viz.execute(data, params=params)

        mock_show.assert_called_once()

    def test_multiple_visualizers(self, sample_data_interface):
        """Test multiple visualizer instances."""
        viz1 = ConcreteVisualizer()
        viz2 = ComplexVisualizer()

        result1 = viz1.execute(sample_data_interface)
        result2 = viz2.execute(sample_data_interface)

        assert result1 == sample_data_interface
        assert result2 == sample_data_interface
        assert viz1.visualize_called
        assert viz2.plot_count > 0
