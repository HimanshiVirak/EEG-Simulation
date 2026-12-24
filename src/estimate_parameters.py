from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import linregress

DATA_DIR = Path("data/processed")
OUT_DIR = Path("outputs/tables")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FS = 250
rows = []

for subject_num in range(1, 21):
    subject = f"sub-{subject_num:02d}"

    for session_num in range(1, 4):
        session = f"session{session_num}"

        path = DATA_DIR / f"{subject}_{session}_eyesclosed.npz"
        data = np.load(path)
        eeg = data["eeg"]

        for ch_idx, channel in enumerate(["Fp1", "Fp2"]):
            for window_idx, signal in enumerate(eeg):

                freqs, psd = welch(
                    signal[ch_idx],
                    fs=FS,
                    nperseg=1000
                )

                # Alpha peak: 8–13 Hz
                alpha_mask = (freqs >= 8) & (freqs <= 13)
                alpha_freqs = freqs[alpha_mask]
                alpha_psd = psd[alpha_mask]

                peak_idx = np.argmax(alpha_psd)
                alpha_peak = alpha_freqs[peak_idx]

                # Integrated alpha power
                alpha_power = np.trapezoid(
                    alpha_psd, alpha_freqs
                )

                # Estimate 1/f exponent, excluding alpha band
                fit_mask = (
                    (freqs >= 2) &
                    (freqs <= 40) &
                    ~((freqs >= 8) & (freqs <= 13))
                )

                fit = linregress(
                    np.log10(freqs[fit_mask]),
                    np.log10(psd[fit_mask] + 1e-20)
                )

                exponent = -fit.slope

                rows.append({
                    "subject": subject,
                    "session": session,
                    "channel": channel,
                    "window": window_idx,
                    "alpha_peak_hz": alpha_peak,
                    "alpha_power_uv2": alpha_power,
                    "one_over_f_exponent": exponent
                })

df = pd.DataFrame(rows)

output = OUT_DIR / "calibration_parameters.csv"
df.to_csv(output, index=False)

print("\nTotal parameter estimates:", len(df))

print("\nPopulation summary:")
print(
    df.groupby("channel")[
        ["alpha_peak_hz", "alpha_power_uv2",
         "one_over_f_exponent"]
    ].median().round(3)
)

print("\nSubject-level alpha peak summary:")
print(
    df.groupby(["subject", "channel"])["alpha_peak_hz"]
    .median().unstack().round(2)
)

print("\nSaved:", output)
