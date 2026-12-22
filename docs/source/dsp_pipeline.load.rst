Parameters Loading
===================

Parameters loading is a crucial step in data analysis, as it allows for the configuration and customization of the
analysis process. The `dsp_pipeline.load` module provides a set of interfaces and classes to facilitate the loading
of parameters from various sources, such as files or databases.


General Loader Interface
------------------------

.. automodule:: dsp_pipeline.load
   :members: ILoader
   :show-inheritance:
   :undoc-members:
   :private-members:  _execute_loader_logic, _pull_yaml
   :noindex:

Specific Loader Interface
-------------------------
.. automodule:: dsp_pipeline.load
   :members:
   :show-inheritance:
   :undoc-members:
   :private-members: _execute_loader_logic
   :exclude-members: ILoader

Data Loading
----------------
.. automodule:: dsp_pipeline.load.data
   :members:
   :show-inheritance:
   :undoc-members:
