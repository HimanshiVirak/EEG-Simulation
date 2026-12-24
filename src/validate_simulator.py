import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import welch
from scipy.stats import linregress

from simulator import simulate

FS = 250
DURATION = 60

results = []

fig, axes = plt.subplots(2, 1, figsize=(12, 7))

for artifacts in [False, True]:

    eeg, truth, masks = simulate(
        person_id="person_01",
        session_id="session_01",
        duration_s=DURATION,
        fs=FS,
        artifacts=artifacts,
        seed=42
    )

    for ch_idx, channel in enumerate(["Fp1", "Fp2"]):

        signal = eeg[ch_idx]

        freqs, psd = welch(
            signal,
            fs=FS,
            nperseg=1000
        )

        # Estimate alpha peak
        alpha_mask = (freqs >= 8) & (freqs <= 13)
        alpha_freqs = freqs[alpha_mask]
        alpha_psd = psd[alpha_mask]

        estimated_alpha = alpha_freqs[np.argmax(alpha_psd)]

        # Estimate 1/f exponent
        fit_mask = (
            (freqs >= 2) &
            (freqs <= 40) &
            ~((freqs >= 8) & (freqs <= 13))
        )

        fit = linregress(
            np.log10(freqs[fit_mask]),
            np.log10(psd[fit_mask] + 1e-20)
        )

        estimated_exponent = -fit.slope

        results.append({
            "artifacts": artifacts,
            "channel": channel,
            "true_alpha_hz": truth["alpha_frequency_hz"],
            "estimated_alpha_hz": estimated_alpha,
            "true_exponent": truth["one_over_f_exponent"],
            "estimated_exponent": estimated_exponent
        })

        axes[ch_idx].plot(
            np.arange(len(signal[:2500])) / FS,
            signal[:2500],
            label=f"Artifacts={artifacts}"
        )

        axes[ch_idx].set_title(channel)
        axes[ch_idx].set_ylabel("Amplitude (µV)")
        axes[ch_idx].legend()
        axes[ch_idx].grid(alpha=0.3)

axes[-1].set_xlabel("Time (seconds)")

fig.tight_layout()
fig.savefig(
    "outputs/figures/simulator_validation.png",
    dpi=200
)
plt.close(fig)

df = pd.DataFrame(results)

print("\nSimulator validation:")
print(df.round(3).to_string(index=False))

df.to_csv(
    "outputs/tables/simulator_validation.csv",
    index=False
)

print("\nSaved validation results and figure.")
