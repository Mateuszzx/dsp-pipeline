# dsp_pipeline

Signal analysis pipelines in Python: filter, transform and summarise measured signals with a few
lines of code or a YAML file.

## Install

You need [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer. In this folder, run:

```bash
uv sync
```

To use the package in another project, run `uv add /path/to/dsp_pipeline` there. The package is
imported as `data_analysis`.

## Use it from Python

```python
from data_analysis import Pipeline, save_results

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
uv run data-analysis run examples/pipeline.yaml -o results
```

The results are saved as `<file>_time.csv`, `<file>_frequency.csv` and so on.

## Find an operation

```bash
uv run data-analysis operations             # list all
uv run data-analysis operations iir_filter  # show the parameters of one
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

## Add your own operation

```python
import numpy as np
from data_analysis.instructions import register_instruction
from data_analysis.instructions.time_operations import ColumnTransform


@register_instruction
class Clip(ColumnTransform):
    """Limit a signal to a range."""

    instruction_name = "clip"

    def _transform(self, x: np.ndarray, *, limit: float) -> np.ndarray:
        return np.clip(x, -limit, limit)
```

Once the module is imported, `.add("clip", "vibration", limit=2)` works.

## Log files

Only warnings and errors are shown by default. For full logs on the console and in `logs/`, create
`data_analysis.logger.Logger()` at the start of your program.

## Develop

```bash
uv run pytest
uv run ruff check src
```

Contributions go through pull requests and should be universal, documented and tested.
