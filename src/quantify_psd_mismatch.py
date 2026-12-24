import glob
import os
import numpy as np
from scipy.signal import welch

FS = 250
N = 1000

real_files = sorted(glob.glob("data/processed/sub-*_eyesclosed.npz"))
real_files = [
    f for f in real_files
    if int(os.path.basename(f).split("_")[0].split("-")[1]) <= 20
]

synthetic_files = sorted(
    glob.glob("data/processed/synthetic_calibration/*.npz")
)

bands = {
    "Delta/low (1-4 Hz)": (1, 4),
    "Theta (4-8 Hz)": (4, 8),
    "Alpha (8-13 Hz)": (8, 13),
    "Beta (13-30 Hz)": (13, 30),
    "Broadband (1-40 Hz)": (1, 40)
}

real_psds = [[], []]
synthetic_psds = [[], []]

for filename in real_files:
    data = np.load(filename)
    for window in data["eeg"]:
        for ch in range(2):
            freqs, psd = welch(window[ch], fs=FS, nperseg=N)
            real_psds[ch].append(psd)

for filename in synthetic_files:
    data = np.load(filename)
    eeg = data["eeg"]
    windows = eeg.reshape(2, -1, N).transpose(1, 0, 2)

    for window in windows:
        for ch in range(2):
            freqs, psd = welch(window[ch], fs=FS, nperseg=N)
            synthetic_psds[ch].append(psd)

for ch, name in enumerate(["Fp1", "Fp2"]):
    real = np.asarray(real_psds[ch])
    synthetic = np.asarray(synthetic_psds[ch])

    print("\n", "=" * 55)
    print(name)
    print("=" * 55)

    for band, (low, high) in bands.items():
        mask = (freqs >= low) & (freqs < high)

        real_power = np.trapezoid(
            np.median(real, axis=0)[mask], freqs[mask]
        )
        synthetic_power = np.trapezoid(
            np.median(synthetic, axis=0)[mask], freqs[mask]
        )

        ratio = synthetic_power / real_power

        print(f"\n{band}")
        print(f"Real power:      {real_power:.4f}")
        print(f"Synthetic power: {synthetic_power:.4f}")
        print(f"Synthetic/Real:  {ratio:.3f}")
