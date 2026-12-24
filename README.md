# dsp_pipeline

[![Tests](https://github.com/Mateuszzx/dsp-pipeline/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Mateuszzx/dsp-pipeline/actions/workflows/tests.yml)
[![Pytest coverage](https://img.shields.io/endpoint?url=https://mateuszzx.github.io/dsp-pipeline/coverage.json&label=pytest%20coverage&logo=pytest)](https://mateuszzx.github.io/dsp-pipeline/coverage/)
[![Documentation coverage](https://mateuszzx.github.io/dsp-pipeline/interrogate_badge.svg)](https://mateuszzx.github.io/dsp-pipeline/)

Signal analysis pipelines in Python: filter, transform and summarise measured signals with a few
lines of code or a YAML file.

**[Documentation](https://mateuszzx.github.io/dsp-pipeline/)** · [Changelog](CHANGELOG.md)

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

### Many files, in parallel

`workers` sets how many files are processed at the same time:

```python
if __name__ == "__main__":
    results = pipeline.read("recordings/*.csv").run(workers=4, processes=True)
```

| | Good for | Cost |
|---|---|---|
| `workers=4` (threads) | filters and `fft` | none |
| `workers=4, processes=True` | `welch`, `medfilt`, plots, your own Python code | about 2 seconds to start, more memory |

Short jobs are fastest without processes. Scripts that use processes need the
`if __name__ == "__main__":` line, and your own algorithms must be in a `.py` file, not a notebook.

For signals that are already in memory, use `process_many`:

```python
results = pipeline.process_many(list_of_arrays, sample_rate=1000, workers=4)
```

`run()` and `process_many()` keep all results in memory. `stream()` takes the same options and gives
the results one by one:

```python
for result in pipeline.read("recordings/*.csv").stream(workers=4):
    save_results(result, "results")
```

On the command line: `dsp-pipeline run pipeline.yaml --workers 4 --processes`.

### Skip bad files

By default the first file that fails stops the run. To continue with the others:

```python
results = pipeline.read("recordings/*.csv").run(on_error="skip")
for failure in pipeline.failures:
    print(failure.id, failure.error)
```

On the command line, add `--skip-errors`. The failed files are listed in `failures.csv` in the
output folder and in the log, and the exit code is 1 if there are any. Mistakes in the setup, such as writing all
files to the same path, still stop the run.

## Plot the results

```python
from dsp_pipeline import Pipeline, plots

result = (
    Pipeline()
    .add("iir_filter", "vibration", cutoff=100, suffix="_clean")
    .add("fft", "vibration")
    .add("stft", "vibration")
    .process("examples/data/motor.csv")
)
plots.signal(result, "vibration", "vibration_clean", overlay=True, path="signal.png")
plots.spectrum(result, "vibration", max_frequency=200, path="spectrum.png")
plots.spectrogram(result, "vibration", path="spectrogram.png")
```

| Plot | Needs this operation first |
|---|---|
| `signal` | none; marks peaks if `peak_finding` was run |
| `histogram` | none |
| `spectrum` | `fft` |
| `psd` | `welch` |
| `spectrogram` | `stft` |
| `scalogram` | `cwt` |
| `bode` | `bode`; pass the output columns |

Without `path`, call `matplotlib.pyplot.show()` to open the plots. Long signals are thinned out for
drawing, but short spikes stay visible.

Plots can also be pipeline steps, in Python or YAML. `{id}` is replaced by the file name, and paths
are relative to the folder you run the command in:

```yaml
  - operation: plot_spectrum
    columns: vibration
    kwargs: {path: "plots/{id}_spectrum.png", max_frequency: 200}
```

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

Parameters are checked as soon as you add a step or load a YAML file, before any data is read:

```
iir_filter: unknown parameter 'cutof', did you mean 'cutoff'?
iir_filter: 'btype' should be 'lowpass', 'highpass', 'bandpass' or 'bandstop', got 'low-pass'
```

What depends on the data is checked for all steps before the first one runs: the columns, the length
of the signal and the sample rate, also after `decimate` and `resample`:

```
Step 3 (iir_filter) cannot work for 'motor': 'cutoff' should be below half the sample rate (50 Hz), got 60 Hz
```

If you pass `sample_rate` to `read()` or `process_many()`, or set it in the YAML file, this happens
before any file is read. The functions in `dsp` make the same checks and raise `ValueError`.

## Your data

- CSV files with a header row work as they are, also with semicolons or tabs between the columns and
  decimal commas. Lines at the top that start with `#` are skipped. For NPY files and CSV files without a header, pass
  `columns=[...]` to `read()` or `read_data()`.
- The sample rate is taken from a `time` column, which holds seconds or dates with times. For other
  units, pass `time_unit="ms"` (or `"us"`, `"ns"`). Without such a column, pass `sample_rate=` in Hz.
- If your time column has another name, pass `time_column="timestamp"`.
- If a number such as -999 stands for a missing value, pass `missing_values=[-999]` to `read()` or
  `read_data()`.
- If the given sample rate and the `time` column disagree by more than 1 %, processing stops. The
  rate that was used is in `result.metadata["sample_rate"]`; check it if you are unsure of the unit.
- Results are in `time_data`, `frequency_data`, `time_frequency_data` and `statistics_data`, all
  Polars DataFrames.
- Time operations replace the column they process. Add `suffix="_new"` to keep the original
  (not available for `detrend`, `decimate` and `resample`).
- `decimate` and `resample` drop the columns you do not list.

### Missing samples

Operations reject signals with missing values. Fill short gaps first:

```python
Pipeline().add("fill_gaps", "vibration", method="linear", max_gap=10).add("fft", "vibration")
```

| `method` | Fills with |
|---|---|
| `"linear"` (default) | a straight line between the samples around the gap |
| `"previous"` | the last value before the gap |
| `"neighbors"` | the mean of the nearest samples (`neighbors=4`), closer ones count more |
| `"median"` | the median of the whole signal |
| `"zero"` | zeros |

A gap longer than `max_gap` samples stops with an error. `result.metadata["filled_samples"]` tells how
many values were filled, and a warning is logged.

Whole rows that are missing are found by jumps in the `time` column. `Pipeline` handles them itself:

- **A few** (at most 10 in one gap and 5 % in total, or a single row) are restored by interpolation. A
  warning is logged, and `result.metadata["restored_rows"]` lists the new rows.
- **More than that,** or times that do not fit the given sample rate, stop with an error.

If a recording has long gaps but the parts between them are fine, process the parts separately:

```python
results = pipeline.read("logs/*.csv", split_gaps=True, min_samples=500).run()
```

The results are called `<file>_part1`, `<file>_part2` and so on; `result.metadata["first_row"]` tells
where each part begins. Parts with fewer than `min_samples` rows are left out with a warning. Files
are also split where the time jumps back. For data in memory, use
`pipeline.process_many(split_at_gaps(data))`.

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

Type hints on the parameters are optional. If you add them, such as `window: float = 0.05`, values of
another type are rejected when the step is added; Pydantic types such as `PositiveFloat` work too.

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

The package logs through `dsp_pipeline.logger`. In your own program, create the logger once at the
start to get colored messages on the console and a file in `logs/`:

```python
import logging
from dsp_pipeline.logger import Logger

log = Logger(logging.INFO)   # logging.DEBUG also shows every step with its duration
log.info("my_program", "Starting")
```

Without it, only warnings and errors are shown and no files are written. `dsp-pipeline run` creates
the logger for you; add `--verbose` for the details. Messages from worker processes
are included, and appear when their file is finished.

## Versions

[CHANGELOG.md](CHANGELOG.md) lists what changed, and what to check in your code when you update.

## Develop

```bash
uv run pytest
uv run pre-commit run --all-files
```

GitHub runs the same tests and checks for every pull request and every push to `main`, on Python 3.12
to 3.14, and tests the newest library versions every Monday.

Contributions go through pull requests and should be universal, documented and tested.

## License

[MIT](LICENSE)
