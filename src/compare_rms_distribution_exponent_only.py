import numpy as np
import glob
import os

def get_rms(files, synthetic=False):
    values = []

    for filename in files:
        data = np.load(filename)
        eeg = data["eeg"]

        if synthetic:
            windows = eeg.reshape(2, -1, 1000).transpose(1, 0, 2)
        else:
            windows = eeg

        for window in windows:
            for ch in range(2):
                values.append(np.sqrt(np.mean(window[ch] ** 2)))

    return np.array(values)

real_files = sorted(glob.glob("data/processed/sub-*_eyesclosed.npz"))
real_files = [
    f for f in real_files
    if int(os.path.basename(f).split("_")[0].split("-")[1]) <= 20
]

synthetic_files = sorted(
    glob.glob("data/processed/synthetic_calibration_exponent_only/*.npz")
)

real = get_rms(real_files)
synthetic = get_rms(synthetic_files, synthetic=True)

print("RMS DISTRIBUTION: REAL VS SYNTHETIC")

for p in [10, 25, 50, 75, 90, 95, 99]:
    print(
        f"{p}th percentile | Real: {np.percentile(real,p):.2f}"
        f" | Synthetic: {np.percentile(synthetic,p):.2f}"
    )

print("\nMaximum RMS")
print("Real:", round(np.max(real), 2))
print("Synthetic:", round(np.max(synthetic), 2))
