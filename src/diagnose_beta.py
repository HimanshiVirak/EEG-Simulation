import numpy as np
import pandas as pd
from scipy.signal import welch
from simulator import simulate

FS = 250
DURATION = 300

bands = {
    "Delta": (1, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30),
    "High_beta": (30, 40)
}

results = []

for person in range(1, 21):
    for session in range(1, 4):

        for artifacts in [False, True]:

            eeg, truth, masks = simulate(
                person_id=f"person_{person:02d}",
                session_id=f"session_{session:02d}",
                duration_s=DURATION,
                fs=FS,
                artifacts=artifacts,
                seed=0
            )

            for ch, channel in enumerate(["Fp1", "Fp2"]):

                freqs, psd = welch(
                    eeg[ch],
                    fs=FS,
                    nperseg=1000,
                    noverlap=500
                )

                for band, (low, high) in bands.items():
                    mask = (freqs >= low) & (freqs < high)

                    power = np.trapezoid(
                        psd[mask],
                        freqs[mask]
                    )

                    results.append({
                        "Person": person,
                        "Session": session,
                        "Artifacts": artifacts,
                        "Channel": channel,
                        "Band": band,
                        "Power": power
                    })

df = pd.DataFrame(results)

summary = df.groupby(
    ["Artifacts", "Channel", "Band"]
)["Power"].median().unstack("Artifacts")

summary.columns = ["Artifacts_Off", "Artifacts_On"]

summary["Change_percent"] = (
    (summary["Artifacts_On"] - summary["Artifacts_Off"])
    / summary["Artifacts_Off"] * 100
)

print("\nARTIFACT CONTRIBUTION TO BAND POWER")
print(summary.round(3))

df.to_csv(
    "outputs/tables/beta_artifact_diagnostic.csv",
    index=False
)

print("\nSaved beta_artifact_diagnostic.csv")
