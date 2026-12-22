Analysis Pipeline
====================================

That module contains the `IPipeline` interface, which is responsible for managing and executing a sequence of data analysis operations.
The `Pipeline` class allows users to define a series of operations, each represented by an `Instruction`, and execute them in a specified order.
This enables users to create complex data analysis workflows by chaining together multiple operations.


Pipeline Interface
---------------

.. automodule:: data_analysis.pipeline
   :members: IPipeline
   :show-inheritance:
   :undoc-members:


Factory Classes
----------------
.. automodule:: data_analysis.pipeline
   :members:
   :show-inheritance:
   :exclude-members: IPipeline
   :undoc-members:
