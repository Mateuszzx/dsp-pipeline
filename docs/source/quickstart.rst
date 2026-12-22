Quickstart
==========

.. code-block:: python

   from data_analysis import Pipeline

   pipeline = (
       Pipeline()
       .add("detrend", "vibration")
       .add("iir_filter", "vibration", cutoff=100)
       .add("fft", "vibration", window="hann")
   )
   result = pipeline.process("examples/data/motor.csv")
   print(result.frequency_data)

The same pipeline can be stored in a YAML file, see ``examples/pipeline.yaml``:

.. code-block:: bash

   uv run data-analysis run examples/pipeline.yaml -o results
   uv run data-analysis operations iir_filter

.. toctree::
   :maxdepth: 3
   :caption: Contents:

   quickstart.pipeline
   quickstart.loader_implementation
   quickstart.data_interface
   quickstart.adding_instruction
   quickstart.configuration_files
