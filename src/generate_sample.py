from pathlib import Path
import numpy as np
from simulator import simulate

OUTPUT_DIR = Path("sample_data/synthetic_eeg")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FS = 250
DURATION = 60

for person in range(1, 6):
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

        filename = OUTPUT_DIR / f"{person_id}_{session_id}.npz"

        np.savez_compressed(
            filename,
            eeg=eeg,
            fs=FS,
            truth=truth,
            masks=masks
        )

        print(f"Saved {filename} | shape={eeg.shape}")

print("\nSample dataset generated: 5 people x 3 sessions x 60 seconds.")
