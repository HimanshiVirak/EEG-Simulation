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
        "data/processed/synthetic_calibration/*.npz"
    ))
}

for dataset, files in datasets.items():

    for filename in files:
        basename = os.path.basename(filename)

        if dataset == "Real":
            person = basename.split("_")[0]
            if int(person.split("-")[1]) > 20:
                continue
        else:
            person = basename.split("_session_")[0]

        data = np.load(filename)
        eeg = data["eeg"]

        if dataset == "Synthetic":
            windows = eeg.reshape(2, -1, N).transpose(1, 0, 2)
        else:
            windows = eeg

        for ch, channel in enumerate(["Fp1", "Fp2"]):
            psds = []

            for window in windows:
                freqs, psd = welch(
                    window[ch], fs=FS, nperseg=N
                )
                psds.append(psd)

            median_psd = np.median(np.asarray(psds), axis=0)

            for band, (low, high) in bands.items():
                mask = (freqs >= low) & (freqs < high)

                power = np.trapezoid(
                    median_psd[mask], freqs[mask]
                )

                records.append({
                    "Dataset": dataset,
                    "Person": person,
                    "Channel": channel,
                    "Band": band,
                    "Power": power
                })

df = pd.DataFrame(records)

summary = df.groupby(
    ["Dataset", "Channel", "Band"]
)["Power"].agg(
    Q25=lambda x: x.quantile(0.25),
    Median="median",
    Q75=lambda x: x.quantile(0.75)
)

print("\nPERSON-LEVEL MEDIAN PSD BAND POWER")
print(summary.round(3))

df.to_csv("outputs/tables/person_median_psd.csv", index=False)
summary.to_csv("outputs/tables/person_median_psd_summary.csv")

print("\nSaved consistent person-level PSD comparison.")
