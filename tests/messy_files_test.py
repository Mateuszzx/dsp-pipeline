import numpy as np
import polars as pl
import pytest

from dsp_pipeline import Pipeline, PipelineError, dsp, read_data, save_results
from dsp_pipeline.data import DataInterface
from dsp_pipeline.instructions._columnwise import resolve_sample_rate
from dsp_pipeline.load import CSVFileReader

TIME = np.arange(200) / 100
X = np.round(np.sin(TIME * 30), 5)


def text(separator=",", decimal=".", header=("time", "x"), values=X, end=""):
    rows = [header] if header else []
    rows += [
        (f"{t:.2f}".replace(".", decimal), str(x).replace(".", decimal))
        for t, x in zip(TIME, values, strict=True)
    ]
    return "\n".join(separator.join(row) for row in rows) + "\n" + end


@pytest.mark.parametrize(
    "content", [
        text(),
        text(";"),
        text("\t"),
        text(";", ","),
        text("\t", ","),
        text().replace("\n", "\r\n"),
        text(header=("time ", " x")),
        text(end="\n\n"),
        text(end=",\n,\n"),
        text(";").replace("time;x", '"time";"x"'),
    ],
)
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_csv_variants_give_the_same_data(tmp_path, content, encoding):
    path = tmp_path / "a.csv"
    path.write_bytes(content.encode(encoding))
    frame = read_data(path).time_data
    assert frame.columns == ["time", "x"]
    np.testing.assert_array_equal(frame["time"], TIME)
    np.testing.assert_array_equal(frame["x"], X)


@pytest.mark.parametrize("separator,decimal", [(",", "."), (";", "."), (";", ","), ("\t", ",")])
def test_csv_variants_without_header(tmp_path, separator, decimal):
    path = tmp_path / "a.csv"
    path.write_text(text(separator, decimal, header=None))
    frame = read_data(path, columns=["time", "x"]).time_data
    np.testing.assert_array_equal(frame.to_numpy(), np.column_stack([TIME, X]))


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_decimals_after_many_whole_numbers(tmp_path, encoding):
    values = [*range(190), *np.arange(10) / 4]
    path = tmp_path / "a.csv"
    path.write_text(text(values=values), encoding=encoding)
    np.testing.assert_array_equal(read_data(path).time_data["x"], values)


def test_commas_and_semicolons_in_other_places(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text('x,note\n1.5,"a;b"\n2.5,"c;d"\n')
    assert read_data(path).time_data.rows() == [(1.5, "a;b"), (2.5, "c;d")]
    path.write_text('x;note\n1.5;"a,b"\n2.5;"1,5"\n')
    assert read_data(path).time_data.rows() == [(1.5, "a,b"), (2.5, "1,5")]
    path.write_text("a;b\n1;2\n")
    frame = CSVFileReader().read(path, {"has_header": True}, separator=",")
    assert frame.columns == ["a;b"]


def test_gaps_inside_the_data_are_kept_and_located(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("time,x\n0,1\n1,\n2,\n3,4\n")
    assert read_data(path).time_data["x"].to_list() == [1, None, None, 4]
    with pytest.raises(PipelineError, match="2 of 4, the first at row 1"):
        Pipeline().add("mean", "x").process(path)


def test_text_between_numbers_is_shown(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text(text(values=[*X[:150], "ERR", *X[151:]]))
    with pytest.raises(PipelineError, match="'x' is not numeric.*'ERR'"):
        Pipeline().add("mean", "x").process(path)


def test_unreadable_file_is_named(tmp_path):
    path = tmp_path / "broken.csv"
    path.write_text("")
    with pytest.raises(PipelineError, match="Cannot read .*broken.csv"):
        Pipeline().process(path)
    with pytest.raises(FileNotFoundError):
        Pipeline().process(tmp_path / "missing.csv")


def test_missing_time_column_lists_the_others():
    with pytest.raises(ValueError, match=r"available: \['Time', 'x'\]"):
        resolve_sample_rate(DataInterface("a", {}, pl.DataFrame({"Time": [0, 1], "x": [0, 1]})))


@pytest.mark.parametrize(
    "shape,columns", [
        ((50, 3), ["a", "b"]),
        ((50, 2), ["a", "b", "c"]),
        ((2, 50), ["a"]),
        ((50,), ["a", "b"]),
        ((5, 5, 2), ["a", "b"]),
        ((), ["a"]),
    ],
)
def test_npy_must_fit_the_column_names(tmp_path, shape, columns):
    np.save(tmp_path / "a.npy", np.zeros(shape))
    with pytest.raises(ValueError, match="does not fit"):
        read_data(tmp_path / "a.npy", columns=columns)


@pytest.mark.parametrize("dtype", ["f2", "f4", ">f8", "i2", "u1", "?"])
def test_npy_number_types(tmp_path, dtype):
    values = (np.arange(50) % 2).astype(dtype)
    np.save(tmp_path / "a.npy", np.column_stack([values, values]))
    frame = read_data(tmp_path / "a.npy", columns=["a", "b"]).time_data
    np.testing.assert_array_equal(frame["b"].to_numpy().astype(float), values.astype(float))


def test_interrupted_save_keeps_the_previous_file(tmp_path, monkeypatch):
    result = Pipeline().process(X, sample_rate=100)
    (path,) = save_results(result, tmp_path)
    before = path.read_bytes()

    def fail(self, file):
        file.write_text("half")
        raise OSError("disk full")

    monkeypatch.setattr("polars.DataFrame.write_csv", fail)
    with pytest.raises(OSError, match="disk full"):
        save_results(result, tmp_path)
    assert path.read_bytes() == before


def test_stft_scale_is_half_the_amplitude():
    time = np.arange(4096) / 1024
    table = dsp.stft(3 * np.sin(2 * np.pi * 64 * time), 1024)
    middle = table.filter((table["time"] > 1) & (table["time"] < 3) & (table["frequency"] == 64))
    np.testing.assert_allclose(middle["stft"], 1.5, rtol=1e-6)
