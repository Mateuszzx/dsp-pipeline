# Changelog

What changed for projects that use `dsp_pipeline`. While the version starts with 0, a new middle
number may need changes in your code; these are listed under "Check your code".

## 0.4.1 - 2026-12-24

No changes in how the library works.

### Added

- The MIT licence.
- The documentation and the test coverage report are published at
  <https://mateuszzx.github.io/dsp-pipeline/>, now with pages for `dsp`, `plots` and the helpers.

## 0.4.0 - 2026-12-23

### Added

- `time_column="timestamp"` for files whose time column has another name.
- `missing_values=[-999]` for files that use a number for "no value".
- `split_at_gaps(data)` and `read(..., split_gaps=True)` process the parts between long gaps separately.
- Comment lines at the top of CSV files, and numbers with spaces around them, can be read.

### Fixed

- The error about uneven times says at which row they are uneven.

### Check your code

- A text column in a CSV file that contains only numbers is now read as numbers.

## 0.3.0 - 2026-12-23

### Added

- `fill_gaps` replaces missing values: `linear`, `previous`, `neighbors`, `median` or `zero`.
- A few rows missing from a recording are restored by interpolation, with a warning in the log.
- CSV files with semicolons or tabs, decimal commas, UTF-16 text, spaces around the column names or
  empty lines at the end can be read.

### Fixed

- CSV files with whole numbers in the first rows and decimals later can be read.
- Log messages from worker processes reach the log file.
- An interrupted `save_results` no longer leaves half a file.
- Errors about missing values, text in a column and unreadable files say where the problem is.

### Check your code

- A recording with many missing rows stops with an error, also if a matching `sample_rate` is given.
- NPY files must have exactly as many columns as `columns=[...]` has names.
- Spaces around column names in CSV files are removed: `" x"` is now `"x"`.
- `Pipeline.process(path)` raises `PipelineError` if a file cannot be read. A missing file is still a
  `FileNotFoundError`.

## 0.2.0 - 2026-12-23

First tagged version: `Pipeline`, `dsp`, `plots`, `@algorithm`, YAML files and the command line.

### Check your code

- The classes `IPipelineBuilder`, `PipelineDirector`, `IDataLoader`, `InstructionLoader`, `ILoader` and
  `CalibrationDataInterface` were removed. Use `Pipeline`.
- The package was renamed from `data_analysis` to `dsp_pipeline`.
