Analysis Pipeline
====================================

That module contains the `IPipeline` interface, which is responsible for managing and executing a sequence of data analysis operations.
The `Pipeline` class allows users to define a series of operations, each represented by an `Instruction`, and execute them in a specified order.
This enables users to create complex data analysis workflows by chaining together multiple operations.


Pipeline Interface
------------------

.. autoclass:: dsp_pipeline.pipeline.IPipeline
   :members:
   :show-inheritance:
   :undoc-members:


Ready-made Pipeline
-------------------
.. automodule:: dsp_pipeline.pipeline
   :members:
   :show-inheritance:
   :exclude-members: IPipeline
   :undoc-members:
