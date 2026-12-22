Adding an Algorithm
===================

Put ``@algorithm()`` above a function to use it as an operation:

.. code-block:: python

   import numpy as np
   from dsp_pipeline import Pipeline, algorithm

   @algorithm()
   def clip(x, *, limit):
       return np.clip(x, -limit, limit)

   Pipeline().add("clip", "x", limit=2)

.. autofunction:: dsp_pipeline.algorithm
   :no-index:
