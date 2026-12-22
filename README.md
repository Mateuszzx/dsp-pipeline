# dsp_pipeline

Signal analysis pipelines in Python: filter, transform and summarise measured signals with a few
lines of code or a YAML file.

## Install

You need [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer. In this folder, run:

```bash
uv sync
```

## Use it in another project

Add it to that project, from a folder on your computer or as a git submodule:

```bash
uv add --editable /path/to/dsp_pipeline

git submodule add <repository url> libs/dsp_pipeline
uv add --editable ./libs/dsp_pipeline
```

With pip, use `pip install -e /path/to/dsp_pipeline`.

Then call single operations on your own arrays, lists or Series:

```python
from dsp_pipeline import dsp

clean = dsp.iir_filter(samples, sample_rate=1000, cutoff=50)   # NumPy array
spectrum = dsp.fft(clean, sample_rate=1000)                    # Polars DataFrame
slow, new_rate = dsp.decimate(clean, sample_rate=1000, factor=4)
```

Or define a sequence once and apply it to whatever data the project has:

```python
from dsp_pipeline import Pipeline

cleanup = Pipeline().add("detrend", "x").add("iir_filter", "x", cutoff=50)

result = cleanup.process(samples, sample_rate=1000)            # an array becomes column "x"
result = cleanup.process({"x": samples}, sample_rate=1000)     # or a Pandas/Polars DataFrame
clean = result.time_data["x"].to_numpy()
```

Your input is never modified. Invalid input raises `ValueError` or `TypeError` in `dsp`, and
a failing step raises `PipelineError` in `Pipeline`.

## Analyse files from Python

```python
from dsp_pipeline import Pipeline, save_results

pipeline = (
    Pipeline()
    .add("detrend", "vibration")
    .add("iir_filter", "vibration", cutoff=100)
    .add("fft", "vibration", window="hann")
)

result = pipeline.process("examples/data/motor.csv")   # one file or a Polars DataFrame
print(result.frequency_data)

results = pipeline.read("examples/data/*.csv").run()   # many files
save_results(results, "results")
```

Try the complete example with `uv run python examples/quickstart.py`.

## Use it without writing code

Describe the steps in a YAML file such as [examples/pipeline.yaml](examples/pipeline.yaml), then run:

```bash
uv run dsp-pipeline run examples/pipeline.yaml -o results
```

The results are saved as `<file>_time.csv`, `<file>_frequency.csv` and so on.

## Find an operation

```bash
uv run dsp-pipeline operations             # list all
uv run dsp-pipeline operations iir_filter  # show the parameters of one
```

## Your data

- CSV files with a header row work as they are. For NPY files and CSV files without a header, pass
  `columns=[...]` to `read()` or `read_data()`.
- The sample rate is taken from a `time` column in seconds. Without one, pass `sample_rate=` in Hz.
- Results are in `time_data`, `frequency_data`, `time_frequency_data` and `statistics_data`, all
  Polars DataFrames.
- Time operations replace the column they process. Add `suffix="_new"` to keep the original
  (not available for `detrend`, `decimate` and `resample`).
- `decimate` and `resample` drop the columns you do not list.

## Add your own algorithm

Write a function and put `@algorithm()` above it. This works in any project; you do not need to
change this package.

```python
import numpy as np
from dsp_pipeline import Pipeline, algorithm


@algorithm()
def moving_rms(x, *, sample_rate, window=0.05):
    """RMS over a sliding window in seconds."""
    size = max(1, round(window * sample_rate))
    return np.sqrt(np.convolve(x**2, np.ones(size) / size, mode="same"))


Pipeline().add("moving_rms", "vibration", window=0.1, suffix="_rms")
```

`x` is one signal as a NumPy array. `sample_rate` is filled in if your function asks for it. Say what
the function returns with the kind:

| Decorator | Return | Stored in |
|---|---|---|
| `@algorithm()` | array as long as `x` | `time_data` |
| `@algorithm("statistic")` | one number | `statistics_data` |
| `@algorithm("frequency")` | dictionary with `frequency` and values | `frequency_data` |
| `@algorithm("time_frequency")` | dictionary with `time`, `frequency` and values | `time_frequency_data` |

To use your algorithms from YAML, list the file they are in. The file is executed, so only run
configurations you trust.

```yaml
algorithms: my_algorithms.py
instructions:
  - operation: moving_rms
    columns: vibration
    kwargs: {window: 0.1, suffix: _rms}
```

See [examples/my_algorithms.py](examples/my_algorithms.py) and
[examples/custom.yaml](examples/custom.yaml).

## Log files

Only warnings and errors are shown by default. For full logs on the console and in `logs/`, create
`dsp_pipeline.logger.Logger()` at the start of your program.

## Develop

```bash
uv run pytest
uv run ruff check src
```

Contributions go through pull requests and should be universal, documented and tested.
