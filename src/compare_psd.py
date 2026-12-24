import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch

FS = 250
WINDOW_SIZE = 1000
OUTPUT_DIR = "outputs/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

real_files = sorted(glob.glob("data/processed/sub-*_eyesclosed.npz"))
real_files = [
    f for f in real_files
    if int(os.path.basename(f).split("_")[0].split("-")[1]) <= 20
]

synthetic_files = sorted(
    glob.glob("data/processed/synthetic_calibration/*.npz")
)

real_psds = [[], []]
synthetic_psds = [[], []]

for filename in real_files:
    data = np.load(filename)
    eeg = data["eeg"]

    for window in eeg:
        for channel in range(2):
            freqs, psd = welch(
                window[channel], fs=FS, nperseg=1000
            )
            real_psds[channel].append(psd)

for filename in synthetic_files:
    data = np.load(filename)
    eeg = data["eeg"]
    windows = eeg.reshape(2, -1, WINDOW_SIZE).transpose(1, 0, 2)

    for window in windows:
        for channel in range(2):
            freqs, psd = welch(
                window[channel], fs=FS, nperseg=1000
            )
            synthetic_psds[channel].append(psd)

for channel, name in enumerate(["Fp1", "Fp2"]):
    real = np.asarray(real_psds[channel])
    synthetic = np.asarray(synthetic_psds[channel])

    plt.figure(figsize=(10, 6))

    plt.fill_between(
        freqs,
        np.percentile(real, 10, axis=0),
        np.percentile(real, 90, axis=0),
        alpha=0.2,
        label="Real 10–90%"
    )
    plt.plot(freqs, np.median(real, axis=0), label="Real median")

    plt.fill_between(
        freqs,
        np.percentile(synthetic, 10, axis=0),
        np.percentile(synthetic, 90, axis=0),
        alpha=0.2,
        label="Synthetic 10–90%"
    )
    plt.plot(freqs, np.median(synthetic, axis=0),
             label="Synthetic median")

    plt.xlim(1, 40)
    plt.yscale("log")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("PSD (µV²/Hz)")
    plt.title(f"Real vs Synthetic EEG — {name}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    path = f"{OUTPUT_DIR}/real_vs_synthetic_psd_{name}.png"
    plt.savefig(path, dpi=150)
    plt.close()

    print(f"{name}: Real windows={len(real)}, Synthetic windows={len(synthetic)}")
    print("Saved:", path)

print("\nPSD comparison completed.")
