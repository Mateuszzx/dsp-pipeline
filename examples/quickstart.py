"""Clean up a vibration signal and find its strongest frequency."""

from pathlib import Path

from data_analysis import Pipeline

pipeline = (
    Pipeline()
    .add("detrend", "vibration")
    .add("iir_filter", "vibration", cutoff=100)
    .add("fft", "vibration", window="hann")
    .add("std", "vibration")
)
result = pipeline.process(Path(__file__).parent / "data" / "motor.csv")

strongest = result.frequency_data.sort("vibration_magnitude")[-1]
print(f"Strongest frequency: {strongest['frequency'][0]:.1f} Hz")
print(result.statistics_data)
