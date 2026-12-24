import glob
import os
import numpy as np
from scipy.signal import coherence

FS = 250
N = 1000

real_files = sorted(glob.glob("data/processed/sub-*_eyesclosed.npz"))
real_files = [
    f for f in real_files
    if int(os.path.basename(f).split("_")[0].split("-")[1]) <= 20
]

synthetic_files = sorted(
    glob.glob("data/processed/synthetic_calibration_exponent_only/*.npz")
)

real_coherence = []
synthetic_coherence = []

def calculate_coherence(fp1, fp2):
    freqs, coh = coherence(
        fp1, fp2,
        fs=FS,
        nperseg=N,
        noverlap=N // 2
    )
    return freqs, coh

# Real recordings: concatenate their contiguous 4-second windows
for filename in real_files:
    data = np.load(filename)
    eeg = data["eeg"]

    fp1 = eeg[:, 0, :].reshape(-1)
    fp2 = eeg[:, 1, :].reshape(-1)

    freqs, coh = calculate_coherence(fp1, fp2)

    real_coherence.append(coh)

# Synthetic recordings: use the complete 5-minute recordings
for filename in synthetic_files:
    data = np.load(filename)
    eeg = data["eeg"]

    freqs, coh = calculate_coherence(eeg[0], eeg[1])

    synthetic_coherence.append(coh)

real_coherence = np.asarray(real_coherence)
synthetic_coherence = np.asarray(synthetic_coherence)

bands = {
    "Delta (1-4 Hz)": (1, 4),
    "Theta (4-8 Hz)": (4, 8),
    "Alpha (8-13 Hz)": (8, 13),
    "Beta (13-30 Hz)": (13, 30)
}

print("\nMEDIAN Fp1-Fp2 COHERENCE")

for name, (low, high) in bands.items():
    mask = (freqs >= low) & (freqs <= high)

    real_value = np.nanmedian(
        np.mean(real_coherence[:, mask], axis=1)
    )

    synthetic_value = np.nanmedian(
        np.mean(synthetic_coherence[:, mask], axis=1)
    )

    print(f"\n{name}")
    print(f"Real:       {real_value:.4f}")
    print(f"Synthetic:  {synthetic_value:.4f}")
    print(f"Difference: {synthetic_value-real_value:+.4f}")

print("\nCoherence comparison completed.")
