"""Example algorithms, used by custom.yaml."""

import numpy as np

from dsp_pipeline import algorithm


@algorithm()
def moving_rms(x, *, sample_rate, window=0.05):
    """RMS over a sliding window in seconds."""
    size = max(1, round(window * sample_rate))
    return np.sqrt(np.convolve(x**2, np.ones(size) / size, mode="same"))


@algorithm("statistic")
def crest_factor(x):
    """Ratio of the peak to the RMS value."""
    return np.max(np.abs(x)) / np.sqrt(np.mean(x**2))
