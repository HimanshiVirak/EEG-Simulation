import glob
import os
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import wasserstein_distance

FS = 250
N = 1000

bands = {
    "Delta": (1, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30),
    "Broadband": (1, 40)
}

def get_subject(filename):
    return int(os.path.basename(filename).split("_")[0].split("-")[1])

real_files = sorted(glob.glob("data/processed/sub-*_eyesclosed.npz"))
real_files = [f for f in real_files if get_subject(f) <= 20]

synthetic_files = sorted(
    glob.glob("data/processed/synthetic_calibration/*.npz")
)

def extract_band_powers(files, dataset):
    records = []

    for filename in files:
        data = np.load(filename)

        if dataset == "Real":
            windows = data["eeg"]
        else:
            eeg = data["eeg"]
            windows = eeg.reshape(2, -1, N).transpose(1, 0, 2)

        for window_id, window in enumerate(windows):
            for ch, channel in enumerate(["Fp1", "Fp2"]):
                freqs, psd = welch(window[ch], fs=FS, nperseg=N)

                for band, (low, high) in bands.items():
                    mask = (freqs >= low) & (freqs < high)
                    power = np.trapezoid(psd[mask], freqs[mask])

                    records.append({
                        "Dataset": dataset,
                        "File": os.path.basename(filename),
                        "Window": window_id,
                        "Channel": channel,
                        "Band": band,
                        "Power": power
                    })

    return pd.DataFrame(records)

real = extract_band_powers(real_files, "Real")
synthetic = extract_band_powers(synthetic_files, "Synthetic")

results = []

for channel in ["Fp1", "Fp2"]:
    for band in bands:
        r = real[
            (real["Channel"] == channel) &
            (real["Band"] == band)
        ]["Power"].values

        s = synthetic[
            (synthetic["Channel"] == channel) &
            (synthetic["Band"] == band)
        ]["Power"].values

        # Split real subjects into two independent groups
        real_a = real[
            real["File"].str.contains(
                r"sub-(0[1-9]|1[0-9]|20)_"
            ) &
            (real["Channel"] == channel) &
            (real["Band"] == band)
        ]

        subject_ids = sorted(
            real_a["File"].unique(),
            key=lambda x: int(x.split("-")[1].split("_")[0])
        )

        group_a = [
            f for f in subject_ids
            if int(f.split("-")[1].split("_")[0]) <= 10
        ]

        group_b = [
            f for f in subject_ids
            if int(f.split("-")[1].split("_")[0]) > 10
        ]

        a = real[
            real["File"].isin(group_a) &
            (real["Channel"] == channel) &
            (real["Band"] == band)
        ]["Power"].values

        b = real[
            real["File"].isin(group_b) &
            (real["Channel"] == channel) &
            (real["Band"] == band)
        ]["Power"].values

        rs_distance = wasserstein_distance(r, s)
        rr_distance = wasserstein_distance(a, b)

        results.append({
            "Channel": channel,
            "Band": band,
            "Real_vs_Synthetic_Wasserstein": rs_distance,
            "Real_vs_Real_Wasserstein": rr_distance,
            "Mismatch_over_baseline": rs_distance / rr_distance
                if rr_distance > 0 else np.nan
        })

result = pd.DataFrame(results)

os.makedirs("outputs/tables", exist_ok=True)

result.to_csv(
    "outputs/tables/real_vs_synthetic_baseline.csv",
    index=False
)

print("\nREAL VS SYNTHETIC AND REAL VS REAL BASELINE")
print(result.round(4).to_string(index=False))

print("\nSaved outputs/tables/real_vs_synthetic_baseline.csv")
