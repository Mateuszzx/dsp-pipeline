Results and Data
================

Every result is a ``DataInterface`` with up to four Polars DataFrames:

- ``time_data``: the signals, one column each
- ``frequency_data``: results of ``fft``, ``welch`` and ``bode``
- ``time_frequency_data``: results of ``stft``, ``cwt`` and ``dwt``
- ``statistics_data``: results of ``mean`` and ``std``

A table is ``None`` until an operation fills it. ``metadata`` holds the sample rate and your own
information, and ``id`` is the file name without its extension.
