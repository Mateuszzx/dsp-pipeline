"""
Tests for the data_analysis.pipeline module.

Covers:
- IPipeline abstract class (pipeline.py)
- IPipelineBuilder abstract class (builder.py)
- PipelineDirector class (director.py)
- Module exports (__init__.py)
"""

import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch, mock_open

from data_analysis.pipeline import IPipeline, IPipelineBuilder, PipelineDirector



# Concrete stubs (minimal implementations)

class ConcretePipeline(IPipeline):
    """Minimal concrete IPipeline for testing."""

    def run(self):
        return "running"


class ConcretePipelineBuilder(IPipelineBuilder):
    """Minimal concrete IPipelineBuilder for testing."""

    def build_new_pipeline(self) -> None:
        self.pipeline = ConcretePipeline()

    def _configure_data_loader(self) -> None:
        self._data_loader = MagicMock()


# Fixtures

MOCK_CONFIG = {
    "instruction": "config/instruction.yaml",
    "data": "data/",
}

MOCK_YAML = "instruction: config/instruction.yaml\ndata: data/\n"


@pytest.fixture
def mock_config_file():
    """Patch open and yaml.safe_load to return MOCK_CONFIG."""
    with patch("builtins.open", mock_open(read_data=MOCK_YAML)):
        with patch("yaml.safe_load", return_value=MOCK_CONFIG):
            yield


@pytest.fixture
def builder(mock_config_file):
    """Return a ConcretePipelineBuilder with mocked config."""
    with patch("data_analysis.pipeline.builder.InstructionLoader"):
        return ConcretePipelineBuilder(main_config_path="config/main.yaml")


@pytest.fixture
def director(builder):
    """Return a PipelineDirector with a concrete builder."""
    return PipelineDirector(builder)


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


# IPipelineBuilder Tests

class TestIPipelineBuilder:
    """Tests for IPipelineBuilder abstract class."""

    def test_cannot_instantiate_abstract_builder(self, mock_config_file):
        """IPipelineBuilder cannot be instantiated directly."""
        with pytest.raises(TypeError):
            IPipelineBuilder()

    def test_raises_value_error_when_config_path_is_none(self):
        """Passing None as config path raises ValueError."""
        with pytest.raises(ValueError, match="Main configuration path is None."):
            ConcretePipelineBuilder(main_config_path=None)

    def test_raises_exception_when_config_file_not_found(self):
        """Non-existent config file raises an exception."""
        with pytest.raises(Exception):
            ConcretePipelineBuilder(main_config_path="non_existent.yaml")

    def test_loads_config_successfully(self, builder):
        """Builder loads config correctly."""
        assert builder.config == MOCK_CONFIG

    def test_pipeline_property_initially_none(self, builder):
        """pipeline property is None before build_new_pipeline is called."""
        assert builder.pipeline is None

    def test_pipeline_setter_getter(self, builder):
        """pipeline setter and getter work correctly."""
        mock_pipeline = MagicMock()
        builder.pipeline = mock_pipeline
        assert builder.pipeline is mock_pipeline

    def test_build_new_pipeline_creates_pipeline(self, builder):
        """build_new_pipeline() sets the pipeline."""
        builder.build_new_pipeline()
        assert builder.pipeline is not None
        assert isinstance(builder.pipeline, ConcretePipeline)

    def test_build_instruction_set_raises_when_instruction_loader_none(self, builder):
        """build_instruction_set raises if instruction_loader is None."""
        builder.build_new_pipeline()
        builder._instruction_loader = None

        with pytest.raises(Exception, match="Instruction loader is not configured."):
            builder.build_instruction_set()

    def test_build_instruction_set_raises_when_pipeline_none(self, builder):
        """build_instruction_set raises if pipeline is None."""
        builder._instruction_loader = MagicMock()
        builder.pipeline = None

        with pytest.raises(Exception, match="Pipeline is not initialized."):
            builder.build_instruction_set()

    def test_build_instruction_set_sets_instruction_set(self, builder):
        """build_instruction_set sets pipeline.instruction_set."""
        builder.build_new_pipeline()
        mock_loader = MagicMock()
        mock_instructions = MagicMock()
        mock_loader.load_data.return_value = mock_instructions
        builder._instruction_loader = mock_loader

        builder.build_instruction_set()

        assert builder.pipeline.instruction_set is mock_instructions

    def test_build_data_generator_raises_when_pipeline_none(self, builder):
        """build_data_generator raises if pipeline is None."""
        builder.pipeline = None

        with pytest.raises(Exception, match="Pipeline is not initialized."):
            builder.build_data_generator()

    def test_build_data_generator_sets_data_generator(self, builder):
        """build_data_generator sets pipeline.data_generator."""
        builder.build_new_pipeline()
        mock_loader = MagicMock()
        builder._data_loader = mock_loader

        builder.build_data_generator()

        assert builder.pipeline.data_generator is mock_loader

    def test_configure_instruction_loader_sets_loader(self, builder):
        """_configure_instruction_loader sets _instruction_loader."""
        with patch("data_analysis.pipeline.builder.InstructionLoader") as mock_il:
            builder._configure_instruction_loader()
            mock_il.assert_called_once()
            assert builder._instruction_loader is not None

    def test_build_loader_set_calls_configure_methods(self, builder):
        """build_loader_set calls _configure_data_loader and _configure_instruction_loader."""
        with patch.object(builder, '_configure_data_loader') as mock_data,              patch.object(builder, '_configure_instruction_loader') as mock_instr:
            builder.build_loader_set()
            mock_data.assert_called_once()
            mock_instr.assert_called_once()



# PipelineDirector Tests

class TestPipelineDirector:
    """Tests for PipelineDirector class."""

    def test_director_stores_builder(self, builder):
        """PipelineDirector stores the builder correctly."""
        director = PipelineDirector(builder)
        assert director._builder is builder

    def test_construct_pipeline_calls_build_new_pipeline(self, builder):
        """construct_pipeline calls build_new_pipeline."""
        director = PipelineDirector(builder)

        with patch.object(builder, 'build_new_pipeline', wraps=builder.build_new_pipeline) as mock_new,              patch.object(builder, 'build_loader_set'),              patch.object(builder, 'build_instruction_set'),              patch.object(builder, 'build_data_generator'):
            builder.pipeline = ConcretePipeline()  # Prevent None check failure
            director.construct_pipeline()
            mock_new.assert_called_once()

    def test_construct_pipeline_calls_build_loader_set(self, builder):
        """construct_pipeline calls build_loader_set."""
        director = PipelineDirector(builder)

        with patch.object(builder, 'build_new_pipeline'),              patch.object(builder, 'build_loader_set') as mock_loader,              patch.object(builder, 'build_instruction_set'),              patch.object(builder, 'build_data_generator'):
            builder.pipeline = ConcretePipeline()
            director.construct_pipeline()
            mock_loader.assert_called_once()

    def test_construct_pipeline_calls_build_instruction_set(self, builder):
        """construct_pipeline calls build_instruction_set."""
        director = PipelineDirector(builder)

        with patch.object(builder, 'build_new_pipeline'),              patch.object(builder, 'build_loader_set'),              patch.object(builder, 'build_instruction_set') as mock_instr,              patch.object(builder, 'build_data_generator'):
            builder.pipeline = ConcretePipeline()
            director.construct_pipeline()
            mock_instr.assert_called_once()

    def test_construct_pipeline_calls_build_data_generator(self, builder):
        """construct_pipeline calls build_data_generator."""
        director = PipelineDirector(builder)

        with patch.object(builder, 'build_new_pipeline'),              patch.object(builder, 'build_loader_set'),              patch.object(builder, 'build_instruction_set'),              patch.object(builder, 'build_data_generator') as mock_gen:
            builder.pipeline = ConcretePipeline()
            director.construct_pipeline()
            mock_gen.assert_called_once()

    def test_construct_pipeline_returns_pipeline(self, builder):
        """construct_pipeline returns a valid IPipeline."""
        director = PipelineDirector(builder)

        with patch.object(builder, 'build_loader_set'),              patch.object(builder, 'build_instruction_set'),              patch.object(builder, 'build_data_generator'):
            result = director.construct_pipeline()
            assert isinstance(result, IPipeline)

    def test_construct_pipeline_raises_when_pipeline_is_none(self, builder):
        """construct_pipeline raises Exception if pipeline is None after build."""
        director = PipelineDirector(builder)

        with patch.object(builder, 'build_new_pipeline'),              patch.object(builder, 'build_loader_set'),              patch.object(builder, 'build_instruction_set'),              patch.object(builder, 'build_data_generator'):
            builder.pipeline = None  # Simulate failed build
            with pytest.raises(Exception, match="Pipeline construction failed"):
                director.construct_pipeline()

    def test_construct_pipeline_calls_steps_in_correct_order(self, builder):
        """construct_pipeline calls build steps in correct order."""
        director = PipelineDirector(builder)
        call_order = []

        def track(name):
            def fn(*a, **kw):
                call_order.append(name)
            return fn

        with patch.object(builder, 'build_new_pipeline', side_effect=track("new_pipeline")),              patch.object(builder, 'build_loader_set', side_effect=track("loader_set")),              patch.object(builder, 'build_instruction_set', side_effect=track("instruction_set")),              patch.object(builder, 'build_data_generator', side_effect=track("data_generator")):
            builder.pipeline = ConcretePipeline()
            director.construct_pipeline()

        assert call_order == ["new_pipeline", "loader_set", "instruction_set", "data_generator"]


# Module Exports Tests

class TestPipelineModuleExports:
    """Tests for pipeline module __init__.py exports."""

    def test_ipipeline_is_exported(self):
        """IPipeline is exported from data_analysis.pipeline."""
        from data_analysis.pipeline import IPipeline as IP
        assert IP is IPipeline

    def test_ipipeline_builder_is_exported(self):
        """IPipelineBuilder is exported from data_analysis.pipeline."""
        from data_analysis.pipeline import IPipelineBuilder as IPB
        assert IPB is IPipelineBuilder

    def test_pipeline_director_is_exported(self):
        """PipelineDirector is exported from data_analysis.pipeline."""
        from data_analysis.pipeline import PipelineDirector as PD
        assert PD is PipelineDirector

    def test_module_all_contains_correct_exports(self):
        """__all__ contains all expected exports."""
        import data_analysis.pipeline as m
        assert "IPipeline" in m.__all__
        assert "IPipelineBuilder" in m.__all__
        assert "PipelineDirector" in m.__all__
