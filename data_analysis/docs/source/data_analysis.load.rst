Parameters Loading
===================

Parameters loading is a crucial step in data analysis, as it allows for the configuration and customization of the
analysis process. The `data_analysis.load` module provides a set of interfaces and classes to facilitate the loading
of parameters from various sources, such as files or databases.


General Loader Interface
------------------------

.. automodule:: data_analysis.load
   :members: ILoader
   :show-inheritance:
   :undoc-members:
   :private-members:  _execute_loader_logic, _pull_yaml
   :noindex:

Specific Loader Interface
-------------------------
.. automodule:: data_analysis.load
   :members:
   :show-inheritance:
   :undoc-members:
   :private-members: _execute_loader_logic
   :exclude-members: ILoader

Data Loading
----------------
.. automodule:: data_analysis.load.data
   :members:
   :show-inheritance:
   :undoc-members:
