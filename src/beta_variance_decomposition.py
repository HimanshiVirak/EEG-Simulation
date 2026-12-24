import numpy as np
import pandas as pd
import glob
import os
from scipy.signal import welch

FS = 250
N = 1000
BETA_LOW = 13
BETA_HIGH = 30

records = []

datasets = {
    "Real": sorted(glob.glob("data/processed/sub-*_eyesclosed.npz")),
    "Synthetic": sorted(glob.glob("data/processed/synthetic_calibration/*.npz"))
}

for dataset, files in datasets.items():
    for filename in files:
        basename = os.path.basename(filename)

        if dataset == "Real":
            person = basename.split("_")[0]
            if int(person.split("-")[1]) > 20:
                continue
            session = "all"
        else:
            person = basename.split("_session_")[0]
            session = basename.split("_session_")[1].replace(".npz", "")

        data = np.load(filename)
        eeg = data["eeg"]

        if dataset == "Synthetic":
            windows = eeg.reshape(2, -1, N).transpose(1, 0, 2)
        else:
            windows = eeg

        for ch, channel in enumerate(["Fp1", "Fp2"]):
            for window_id, window in enumerate(windows):
                freqs, psd = welch(window[ch], fs=FS, nperseg=N)
                mask = (freqs >= BETA_LOW) & (freqs <= BETA_HIGH)

                beta_power = np.trapezoid(psd[mask], freqs[mask])

                records.append({
                    "Dataset": dataset,
                    "Person": person,
                    "Session": session,
                    "Channel": channel,
                    "Window": window_id,
                    "Beta_power": beta_power
                })

df = pd.DataFrame(records)
results = []

for dataset in ["Real", "Synthetic"]:
    for channel in ["Fp1", "Fp2"]:
        subset = df[
            (df["Dataset"] == dataset) &
            (df["Channel"] == channel)
        ].copy()

        session_means = (
            subset.groupby(["Person", "Session"])["Beta_power"]
            .mean().reset_index()
        )

        person_means = (
            session_means.groupby("Person")["Beta_power"].mean()
        )

        between_person = person_means.var(ddof=1)

        merged = session_means.merge(
            person_means.rename("Person_mean"),
            on="Person"
        )

        between_session = (
            merged["Beta_power"] - merged["Person_mean"]
        ).var(ddof=1)

        window_data = subset.merge(
            session_means.rename(columns={"Beta_power": "Session_mean"}),
            on=["Person", "Session"]
        )

        within_session = (
            window_data["Beta_power"] -
            window_data["Session_mean"]
        ).var(ddof=1)

        total = between_person + between_session + within_session

        results.append({
            "Dataset": dataset,
            "Channel": channel,
            "Between_person_variance": between_person,
            "Between_session_variance": between_session,
            "Within_session_variance": within_session,
            "Between_person_percent": 100 * between_person / total,
            "Between_session_percent": 100 * between_session / total,
            "Within_session_percent": 100 * within_session / total
        })

result_df = pd.DataFrame(results)
os.makedirs("outputs/tables", exist_ok=True)

result_df.to_csv(
    "outputs/tables/beta_variance_decomposition.csv",
    index=False
)

print("\nBETA POWER VARIANCE DECOMPOSITION")
print(result_df.round(3).to_string(index=False))
print("\nSaved outputs/tables/beta_variance_decomposition.csv")
