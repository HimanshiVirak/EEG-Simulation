from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch

file = Path("data/processed/sub-01_session1_eyesclosed.npz")
data = np.load(file)

eeg = data["eeg"]       # windows x channels x samples
fs = int(data["fs"])

print("EEG shape:", eeg.shape)
print("Channels:", data["channels"])
print("Sampling frequency:", fs, "Hz")
print("Units:", data["units"])
print("NaN values:", np.isnan(eeg).sum())
print("Infinite values:", np.isinf(eeg).sum())

for i, channel in enumerate(["Fp1", "Fp2"]):
    signal = eeg[:, i, :].reshape(-1)
    print(
        f"{channel}: mean={np.mean(signal):.3f} µV, "
        f"SD={np.std(signal):.3f} µV, "
        f"min={np.min(signal):.3f} µV, "
        f"max={np.max(signal):.3f} µV"
    )

# Plot the first 10 seconds
samples = 10 * fs
time = np.arange(samples) / fs

fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

for i, channel in enumerate(["Fp1", "Fp2"]):
    signal = eeg[:, i, :].reshape(-1)[:samples]
    axes[i].plot(time, signal, linewidth=0.6)
    axes[i].set_title(channel)
    axes[i].set_ylabel("Amplitude (µV)")
    axes[i].grid(alpha=0.3)

axes[-1].set_xlabel("Time (seconds)")
fig.suptitle("Real EEG: sub-01, session 1")
fig.tight_layout()

output = Path("outputs/figures/real_eeg_sub01_session1.png")
fig.savefig(output, dpi=200)
plt.close(fig)

# Calculate and plot PSD
fig, ax = plt.subplots(figsize=(10, 5))

for i, channel in enumerate(["Fp1", "Fp2"]):
    signal = eeg[:, i, :].reshape(-1)
    frequencies, psd = welch(signal, fs=fs, nperseg=1000)
    ax.semilogy(frequencies, psd, label=channel)

ax.set_xlim(1, 40)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Power spectral density (µV²/Hz)")
ax.set_title("Power Spectral Density: sub-01, session 1")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(
    "outputs/figures/real_eeg_psd_sub01_session1.png",
    dpi=200
)
plt.close(fig)

print("\nFigures saved in outputs/figures/")
