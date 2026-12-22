"""Plot a vibration signal, its spectrum and its spectrogram."""

from pathlib import Path

from dsp_pipeline import Pipeline, plots

here = Path(__file__).parent
folder = here / "results"

result = (
    Pipeline()
    .add("detrend", "vibration")
    .add("iir_filter", "vibration", cutoff=100, suffix="_clean")
    .add("fft", "vibration", window="hann")
    .add("stft", "vibration", nperseg=128)
    .process(here / "data" / "motor.csv")
)
plots.signal(result, "vibration", "vibration_clean", overlay=True, path=folder / "signal.png")
plots.spectrum(result, "vibration", path=folder / "spectrum.png")
plots.spectrogram(result, "vibration", path=folder / "spectrogram.png")
print(f"Plots saved in {folder}")
