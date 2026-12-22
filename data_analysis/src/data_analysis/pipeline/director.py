"""
Director class for constructing data processing pipelines using a builder.
"""

from __future__ import annotations

from data_analysis.pipeline import IPipeline, IPipelineBuilder


class PipelineDirector:
    """
    Director class for constructing data processing pipelines using a builder.

    Parameters
    ----------
    builder : IPipelineBuilder
        Builder instance used to construct the pipeline.
    """

    def __init__(self, builder: IPipelineBuilder):
        """
        Set the builder for the pipeline director.

        Parameters
        ----------
        builder : IPipelineBuilder

        """
        self._builder = builder

    def construct_pipeline(self) -> IPipeline:
        """
        Construct pipeline

        Returns
        -------
        IPipeline
            _description_

        Returns
        -------
        IPipeline

        Raises
        --------
        Exception
            If the pipeline construction fails.
        """
        self._builder.build_new_pipeline()
        self._builder.build_loader_set()
        self._builder.build_instruction_set()
        self._builder.build_data_generator()

        if self._builder.pipeline is None:
            raise Exception("Pipeline construction failed. The pipeline is None.")

        return self._builder.pipeline
