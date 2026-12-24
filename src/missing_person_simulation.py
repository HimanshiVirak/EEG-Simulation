from pathlib import Path
import numpy as np
import pandas as pd

from simulator import simulate
from part3_session_prediction import (
    extract_session_features, load_calibration_effects, FS, WINDOW
)

OUT = Path("outputs/missing_person")
OUT.mkdir(parents=True, exist_ok=True)

N_PEOPLE = 10
DURATION = 300

# A distinct phenotype grounded in calibration ranges
PHENOTYPE = {
    "alpha_frequency_hz": 10.75,
    "alpha_power_uv2": 3.5,
    "one_over_f_exponent": 1.80,
    "alpha_bandwidth_hz": 1.5
}

calibration = load_calibration_effects()
rng = np.random.default_rng(20261224)

rows = []

for person_num in range(1, N_PEOPLE + 1):
    person_id = f"missing_type_{person_num:02d}"

    # Modest individual variation around the shared phenotype
    parameters = {
        "alpha_frequency_hz": float(np.clip(
            rng.normal(PHENOTYPE["alpha_frequency_hz"], 0.15),
            8.0, 12.5
        )),
        "alpha_power_uv2": float(
            PHENOTYPE["alpha_power_uv2"] *
            np.exp(rng.normal(0, 0.12))
        ),
        "one_over_f_exponent": float(np.clip(
            rng.normal(PHENOTYPE["one_over_f_exponent"], 0.08),
            0.7, 2.2
        )),
        "alpha_bandwidth_hz": PHENOTYPE["alpha_bandwidth_hz"]
    }

    for session in (1, 2, 3):
        if session == 1:
            effects = {
                "alpha_frequency_change": 0.0,
                "log_alpha_power_change": 0.0,
                "exponent_change": 0.0
            }
        else:
            distributions = calibration[session]
            effects = {
                name: float(rng.normal(mean, sd))
                for name, (mean, sd) in distributions.items()
            }

        eeg, truth, masks = simulate(
            person_id=person_id,
            session_id=f"session{session}",
            duration_s=DURATION,
            fs=FS,
            artifacts=True,
            seed=person_num * 100 + session,
            person_parameters=parameters,
            session_effects=effects
        )

        filename = OUT / f"{person_id}_session{session}.npz"
        np.savez_compressed(
            filename,
            eeg=eeg,
            fs=FS,
            truth=truth,
            masks=masks
        )

        windows = eeg.reshape(2, -1, WINDOW).transpose(1, 0, 2)
        features = extract_session_features(windows)

        rows.append({
            "person": person_id,
            "session": session,
            **parameters,
            **features,
            "session_alpha_frequency_change":
                effects["alpha_frequency_change"],
            "session_log_alpha_power_change":
                effects["log_alpha_power_change"],
            "session_exponent_change":
                effects["exponent_change"]
        })

        print(f"Generated {person_id}, session {session}")

df = pd.DataFrame(rows)
df.to_csv(OUT / "missing_person_features.csv", index=False)

print("\nMISSING-PERSON SIMULATION COMPLETE")
print("Participants:", N_PEOPLE)
print("Sessions:", N_PEOPLE * 3)
print("Saved:", OUT)
print("\nFeature summary:")
print(
    df.groupby("session")[
        ["alpha_peak_hz", "alpha_power_uv2",
         "one_over_f_exponent", "alpha_coherence"]
    ].median().round(3)
)
