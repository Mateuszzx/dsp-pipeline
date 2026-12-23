Configuration Files
===================

A pipeline can be described in a YAML file:

.. code-block:: yaml

   algorithms: my_algorithms.py   # optional, your own operations
   data:
     files: data/*.csv
     sample_rate: 1000            # in Hz, only without a "time" column
     # time_unit: ms              # if the "time" column is not in seconds
     # time_column: timestamp     # if it has another name than "time"
     # missing_values: [-999]     # numbers that mean "no value"
     # split_gaps: true           # process the parts between long gaps separately
     # min_samples: 500           # and leave out shorter parts
   instructions:
     - operation: iir_filter
       columns: x
       kwargs: {cutoff: 50}

Paths under ``algorithms`` and ``data`` are relative to the YAML file. Algorithm files are
executed, so only run configurations you trust.

.. code-block:: bash

   uv run dsp-pipeline run pipeline.yaml -o results
