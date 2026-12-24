from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch

DATA_DIR = Path("data/processed")
OUT_DIR = Path("outputs/figures")
TABLE_DIR = Path("outputs/tables")

OUT_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

FS = 250
CHANNELS = ["Fp1", "Fp2"]

all_psds = {ch: [] for ch in CHANNELS}
all_freqs = None

for subject_num in range(1, 21):
    subject = f"sub-{subject_num:02d}"

    for session_num in range(1, 4):
        session = f"session{session_num}"
        filename = DATA_DIR / f"{subject}_{session}_eyesclosed.npz"

        data = np.load(filename)
        eeg = data["eeg"]

        for ch_idx, channel in enumerate(CHANNELS):
            for window in eeg:
                freqs, psd = welch(
                    window[ch_idx],
                    fs=FS,
                    nperseg=1000
                )

                all_psds[channel].append(psd)

        all_freqs = freqs

# Convert lists into arrays: windows x frequencies
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for idx, channel in enumerate(CHANNELS):
    psd_array = np.asarray(all_psds[channel])

    median = np.median(psd_array, axis=0)
    lower = np.percentile(psd_array, 10, axis=0)
    upper = np.percentile(psd_array, 90, axis=0)

    axes[idx].plot(all_freqs, median, label="Median PSD")
    axes[idx].fill_between(
        all_freqs, lower, upper,
        alpha=0.2, label="10th–90th percentile"
    )

    axes[idx].set_xlim(1, 40)
    axes[idx].set_yscale("log")
    axes[idx].set_xlabel("Frequency (Hz)")
    axes[idx].set_ylabel("PSD (µV²/Hz)")
    axes[idx].set_title(channel)
    axes[idx].legend()
    axes[idx].grid(alpha=0.3)

fig.suptitle("Calibration EEG: Median PSD and 10th–90th Percentile")
fig.tight_layout()

fig.savefig(
    OUT_DIR / "calibration_median_psd.png",
    dpi=200
)
plt.close(fig)

print("PSD windows per channel:", len(all_psds["Fp1"]))
print("Expected:", 20 * 3 * 75)
print("Saved: outputs/figures/calibration_median_psd.png")
