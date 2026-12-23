"""
Tests for the dsp_pipeline.pipeline module.

Covers:
- IPipeline abstract class (pipeline.py)
- Module exports (__init__.py)
"""

import pytest
from unittest.mock import MagicMock

from dsp_pipeline.pipeline import IPipeline



# Concrete stubs (minimal implementations)

class ConcretePipeline(IPipeline):
    """Minimal concrete IPipeline for testing."""

    def run(self):
        return "running"


# IPipeline Tests

class TestIPipeline:
    """Tests for IPipeline abstract class."""

    def test_cannot_instantiate_abstract_pipeline(self):
        """IPipeline cannot be instantiated directly."""
        with pytest.raises(TypeError):
            IPipeline()

    def test_concrete_pipeline_instantiation(self):
        """Concrete subclass can be instantiated."""
        pipeline = ConcretePipeline()
        assert pipeline is not None

    def test_data_generator_default_is_none(self):
        """data_generator is None by default."""
        pipeline = ConcretePipeline()
        assert pipeline.data_generator is None

    def test_instruction_set_default_is_none(self):
        """instruction_set is None by default."""
        pipeline = ConcretePipeline()
        assert pipeline.instruction_set is None

    def test_data_generator_setter_getter(self):
        """data_generator can be set and retrieved."""
        pipeline = ConcretePipeline()
        mock_gen = MagicMock()

        pipeline.data_generator = mock_gen
        assert pipeline.data_generator is mock_gen

    def test_instruction_set_setter_getter(self):
        """instruction_set can be set and retrieved."""
        pipeline = ConcretePipeline()
        mock_inst = MagicMock()

        pipeline.instruction_set = mock_inst
        assert pipeline.instruction_set is mock_inst

    def test_run_method_returns_value(self):
        """run() method works in concrete implementation."""
        pipeline = ConcretePipeline()
        result = pipeline.run()
        assert result == "running"

    def test_run_not_implemented_raises_error(self):
        """run() must be implemented by subclasses."""
        class IncompletePipeline(IPipeline):
            pass

        with pytest.raises(TypeError):
            IncompletePipeline()

    def test_pipeline_data_generator_overwrite(self):
        """data_generator can be overwritten."""
        pipeline = ConcretePipeline()
        gen1 = MagicMock()
        gen2 = MagicMock()

        pipeline.data_generator = gen1
        pipeline.data_generator = gen2

        assert pipeline.data_generator is gen2

    def test_pipeline_instruction_set_overwrite(self):
        """instruction_set can be overwritten."""
        pipeline = ConcretePipeline()
        inst1 = MagicMock()
        inst2 = MagicMock()

        pipeline.instruction_set = inst1
        pipeline.instruction_set = inst2

        assert pipeline.instruction_set is inst2


# Module Exports Tests

class TestPipelineModuleExports:
    """Tests for pipeline module __init__.py exports."""

    def test_ipipeline_is_exported(self):
        """IPipeline is exported from dsp_pipeline.pipeline."""
        from dsp_pipeline.pipeline import IPipeline as IP
        assert IP is IPipeline

    def test_module_all_contains_correct_exports(self):
        """__all__ contains all expected exports."""
        import dsp_pipeline.pipeline as m
        assert "IPipeline" in m.__all__
        assert "Pipeline" in m.__all__
