import numpy as np
import pandas as pd
import glob
import os
from scipy.signal import welch

FS = 250
N = 1000

bands = {
    "Delta": (1, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30)
}

records = []

datasets = {
    "Real": sorted(glob.glob("data/processed/sub-*_eyesclosed.npz")),
    "Synthetic": sorted(glob.glob(
        "data/processed/synthetic_calibration_exponent_only/*.npz"
    ))
}

for dataset, files in datasets.items():

    for filename in files:

        basename = os.path.basename(filename)

        if dataset == "Real":
            person = basename.split("_")[0]
        else:
            person = basename.split("_session_")[0]

        if dataset == "Real":
            if int(person.split("-")[1]) > 20:
                continue

        data = np.load(filename)
        eeg = data["eeg"]

        if dataset == "Synthetic":
            windows = eeg.reshape(2, -1, N).transpose(1, 0, 2)
        else:
            windows = eeg

        for ch, channel in enumerate(["Fp1", "Fp2"]):

            for band, (low, high) in bands.items():

                powers = []

                for window in windows:
                    freqs, psd = welch(
                        window[ch], fs=FS, nperseg=N
                    )

                    mask = (freqs >= low) & (freqs <= high)

                    powers.append(
                        np.trapezoid(psd[mask], freqs[mask])
                    )

                records.append({
                    "Dataset": dataset,
                    "Person": person,
                    "Channel": channel,
                    "Band": band,
                    "Power": np.median(powers)
                })

df = pd.DataFrame(records)

# Aggregate the three sessions for each person first.
person_df = df.groupby(
    ["Dataset", "Person", "Channel", "Band"],
    as_index=False
)["Power"].median()

summary = person_df.groupby(
    ["Dataset", "Channel", "Band"]
)["Power"].agg(
    Q25=lambda x: x.quantile(0.25),
    Median="median",
    Q75=lambda x: x.quantile(0.75)
)

print("\nBETWEEN-PERSON POWER DISTRIBUTION")
print(summary.round(3))

os.makedirs("outputs/tables", exist_ok=True)

person_df.to_csv(
    "outputs/tables/person_level_band_power_exponent_only.csv",
    index=False
)

summary.to_csv(
    "outputs/tables/person_level_band_power_exponent_only_summary.csv"
)

print("\nSaved person-level comparison.")
