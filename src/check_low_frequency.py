import numpy as np
from scipy.signal import welch
import glob

FS = 250
N = 1000

files = sorted(glob.glob("data/processed/sub-*_eyesclosed.npz"))
files = [
    f for f in files
    if int(f.split("sub-")[1].split("_")[0]) <= 20
]

results = []

for filename in files:
    data = np.load(filename)

    for window in data["eeg"]:
        for ch in range(2):
            signal = window[ch]

            freqs, psd = welch(signal, fs=FS, nperseg=N)

            delta = np.trapezoid(
                psd[(freqs >= 1) & (freqs <= 4)],
                freqs[(freqs >= 1) & (freqs <= 4)]
            )

            theta = np.trapezoid(
                psd[(freqs >= 4) & (freqs <= 8)],
                freqs[(freqs >= 4) & (freqs <= 8)]
            )

            rms = np.sqrt(np.mean(signal ** 2))
            results.append((delta, theta, rms))

results = np.array(results)

print("Total windows:", len(results))
print("Median delta power:", round(np.median(results[:, 0]), 3))
print("Median theta power:", round(np.median(results[:, 1]), 3))
print("Median RMS:", round(np.median(results[:, 2]), 3))

threshold = np.percentile(results[:, 2], 90)
normal = results[results[:, 2] <= threshold]

print("\nAfter excluding highest-RMS 10% windows:")
print("Windows:", len(normal))
print("Median delta power:", round(np.median(normal[:, 0]), 3))
print("Median theta power:", round(np.median(normal[:, 1]), 3))
print("Median RMS:", round(np.median(normal[:, 2]), 3))
