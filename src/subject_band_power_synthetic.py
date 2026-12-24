import numpy as np
import pandas as pd
import glob
from scipy.signal import welch

FS = 250
N = 1000

bands = {
    "Delta": (1, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30)
}

records = []

files = sorted(
    glob.glob("data/processed/synthetic_calibration/*.npz")
)

for filename in files:
    data = np.load(filename)
    eeg = data["eeg"]

    windows = eeg.reshape(2, -1, N).transpose(1, 0, 2)

    for channel_index, channel in enumerate(["Fp1", "Fp2"]):
        powers = {band: [] for band in bands}

        for window in windows:
            freqs, psd = welch(
                window[channel_index],
                fs=FS,
                nperseg=N
            )

            for band, (low, high) in bands.items():
                mask = (freqs >= low) & (freqs <= high)
                power = np.trapezoid(psd[mask], freqs[mask])
                powers[band].append(power)

        for band in bands:
            records.append({
                "Channel": channel,
                "Band": band,
                "Median_power": np.median(powers[band])
            })

df = pd.DataFrame(records)

summary = df.groupby(
    ["Channel", "Band"]
)["Median_power"].agg(["median", "mean", "std"])

print("\nSUBJECT-LEVEL SYNTHETIC EEG BAND POWER")
print(summary.round(3))
