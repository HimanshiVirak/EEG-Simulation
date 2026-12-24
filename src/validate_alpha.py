import numpy as np
from scipy.signal import welch, peak_widths
from simulator import simulate

FS = 250

eeg, truth, masks = simulate(
    person_id="person_01",
    session_id="session_01",
    duration_s=300,
    fs=FS,
    artifacts=False,
    seed=42
)

alpha = truth["alpha_component"]

freqs, psd = welch(
    alpha,
    fs=FS,
    nperseg=2000
)

mask = (freqs >= 7) & (freqs <= 14)
f = freqs[mask]
p = psd[mask]

peak_idx = np.argmax(p)
peak_frequency = f[peak_idx]

width = peak_widths(p, [peak_idx], rel_height=0.5)
bandwidth = width[0][0] * (f[1] - f[0])

measured_power = np.trapezoid(p, f)

print("\nALPHA COMPONENT VALIDATION")
print("True frequency:", round(float(truth["alpha_frequency_hz"]), 3), "Hz")
print("Estimated frequency:", round(float(peak_frequency), 3), "Hz")
print("True bandwidth:", round(float(truth["alpha_bandwidth_hz"]), 3), "Hz")
print("Estimated bandwidth:", round(float(bandwidth), 3), "Hz")
print("True power:", round(float(truth["alpha_power_uv2"]), 3), "µV²")
print("Measured power:", round(float(measured_power), 3), "µV²")
print("Alpha RMS:", round(float(np.sqrt(np.mean(alpha**2))), 3), "µV")

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))
plt.plot(freqs, psd)
plt.xlim(5, 16)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Power spectral density (µV²/Hz)")
plt.title("Isolated Synthetic Alpha Component")
plt.grid(True)
plt.tight_layout()
plt.savefig("outputs/figures/isolated_alpha_spectrum.png", dpi=150)
plt.close()

print("Saved isolated alpha spectrum.")
