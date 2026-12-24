import os
import numpy as np
from simulator import simulate

OUTPUT_DIR = "data/processed/synthetic_calibration"
os.makedirs(OUTPUT_DIR, exist_ok=True)

FS = 250
DURATION = 300

for person in range(1, 21):
    for session in range(1, 4):

        person_id = f"person_{person:02d}"
        session_id = f"session_{session:02d}"

        eeg, truth, masks = simulate(
            person_id=person_id,
            session_id=session_id,
            duration_s=DURATION,
            fs=FS,
            artifacts=True,
            seed=42
        )

        filename = f"{person_id}_{session_id}.npz"

        np.savez_compressed(
            os.path.join(OUTPUT_DIR, filename),
            eeg=eeg,
            fs=FS,
            truth=truth,
            masks=masks
        )

        print(f"Generated: {filename}")

print("\nSynthetic calibration dataset generated.")
