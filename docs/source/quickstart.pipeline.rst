Pipeline Setup
==============

Add operations in the order they should run. ``process`` handles one signal, ``run`` handles all
files chosen with ``read``.

.. code-block:: python

   from dsp_pipeline import Pipeline

   pipeline = Pipeline().add("detrend", "x").add("iir_filter", "x", cutoff=50)
   result = pipeline.process("recording.csv")
   results = pipeline.read("recordings/*.csv").run(workers=4)

``list_operations()`` lists the operations and ``describe_operation(name)`` shows the parameters.

Parameters are checked when a step is added or a YAML file is loaded, so a misspelled, missing or
invalid one raises ``PipelineError`` before any data is read.
