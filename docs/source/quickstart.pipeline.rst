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

A few rows missing from a recording, seen as jumps in the ``time`` column, are restored by
interpolation and a warning is logged. If many are missing, or the times do not fit the given sample
rate, processing stops with an error.

The columns, the length of the signal and the sample rate are checked for all steps before the first
one runs. If ``read`` is given a ``sample_rate``, it is checked before any file is read.
