dsp_pipeline
============

Signal analysis pipelines in Python: filter, transform and summarise measured signals with a few
lines of code or a YAML file.

.. code-block:: python

   from dsp_pipeline import Pipeline, plots

   result = Pipeline().add("detrend", "vibration").add("fft", "vibration").process("motor.csv")
   plots.spectrum(result, "vibration", path="spectrum.png")

* `Source code and README <https://github.com/Mateuszzx/dsp_pipeline>`_
* `Changelog <https://github.com/Mateuszzx/dsp_pipeline/blob/main/CHANGELOG.md>`_
* `Test coverage report <https://mateuszzx.github.io/dsp_pipeline/coverage/>`_

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   introduction
   quickstart
   modules
