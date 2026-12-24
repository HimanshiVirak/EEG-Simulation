# Two-Channel Resting EEG Simulator

A reproducible Python project for generating synthetic two-channel resting-state EEG and evaluating its spectral, temporal and cross-channel properties against real EEG recordings.

## Project overview

The simulator generates two-channel EEG recordings at 250 Hz, with:

- Person-level variation in alpha frequency, alpha power, alpha bandwidth and 1/f exponent.
- Session-level variation in alpha frequency, power, background noise and channel gains.
- Shared and channel-specific background activity.
- Alpha activity with a waxing-and-waning amplitude envelope.
- Optional eye-movement, muscle and electrode-drift artifacts.
- Ground-truth parameters and sample-level artifact masks.

The main implementation is `src/simulator.py`.

## Installation

Python 3.9 or compatible environment is recommended.

Create and activate a virtual environment:

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

## Dataset

The real EEG dataset used in this project is OpenNeuro dataset ds004148.

The full dataset and processed recordings are not included in this repository.

Place downloaded and preprocessed recordings in `data/processed/`.

The calibration analysis uses subjects 01–20. Test subjects 21–30 must remain held out for final evaluation.
## Generate synthetic calibration recordings

Run:

    python src/generate_calibration_synthetic.py

This generates 20 simulated people across 3 sessions, with 300 seconds per session.

Output: `data/processed/synthetic_calibration/`

## Generate the sample dataset

Run:

    python src/generate_sample.py

This creates 15 recordings (5 people × 3 sessions × 60 seconds).

Output: `sample_data/synthetic_eeg/`

Each `.npz` file contains:

- `eeg`: two-channel EEG array in microvolts.
- `fs`: sampling frequency.
- `truth`: simulator ground-truth parameters.
- `masks`: artifact sample masks.

## Run the simulator directly

    python src/simulator.py

The simulator API is:

    simulate(person_id, session_id, duration_s, fs=250, artifacts=True, seed=0)

It returns the EEG array, ground-truth dictionary and artifact masks.

## Reproduce the main analyses

Run from the project root after preparing the real and synthetic calibration data.

    python src/compare_spectral_features.py
    python src/compare_coherence.py
    python src/compare_rms_distribution.py
    python src/variance_decomposition.py
    python src/alpha_envelope_autocorrelation.py
    python src/real_vs_synthetic_baseline.py

Main outputs are saved under `outputs/figures/` and `outputs/tables/`.

## Reproducibility

The simulator uses deterministic seeds derived from person and session identifiers. The sample generator uses seed 42.

## Limitations and evaluation status

The simulator is a controlled generative model, not a complete physiological model of EEG.

Calibration analyses use subjects 01–20. Evaluation on held-out subjects 21–30, including session-1 adaptation and prediction of later sessions, must be reported separately.

Experimental simulator variants are retained for diagnostic comparison. `src/simulator.py` is the reference implementation.

## AI assistance

AI assistance was used for code review, debugging, analysis planning and documentation. The implementation, experimental decisions, execution and interpretation should be reviewed and verified by the project author.


## Missing-person phenotype simulation

The experiment generates 10 virtual participants, each with three 300-second EEG sessions. Each recording contains two channels (Fp1/Fp2), sampled at 250 Hz, with saved ground-truth parameters and artifact masks.

The simulated phenotype combines:
- Relatively high alpha peak frequency (10.75 Hz).
- Low alpha component power (3.5 µV²).
- A relatively steep 1/f exponent (1.80).
- Alpha bandwidth of 1.5 Hz.

Individual variation is added around these phenotype parameters. Session changes are sampled from distributions estimated using calibration participants. This is a simulation hypothesis, not an established clinical subtype.

Run the experiment with:

    python src/missing_person_simulation.py

Outputs are written to outputs/missing_person/, including 30 compressed EEG recordings and missing_person_features.csv.

### Assumptions and falsification

The simulation assumes that the selected spectral characteristics can co-occur and that session-to-session changes are reasonably represented by calibration-derived distributions.

An independent recording could challenge this hypothesis if, after matching the acquisition and preprocessing protocol, repeated-session alpha peak, alpha power, 1/f exponent, or alpha coherence consistently falls outside the simulated prediction ranges. This would motivate revising the phenotype parameters or session-variability model.

## Part 3: Held-out future-session prediction

Run:

    python src/part3_session_prediction.py

The analysis uses session 1 from held-out participants 21–30 to estimate
individual parameters and generates 100 possible future sessions for
sessions 2 and 3. Session-change distributions are estimated using
calibration participants 01–20.

Outputs:
- outputs/part3/calibration_session_changes.csv
- outputs/part3/prediction_intervals.csv
- outputs/part3/coverage_summary.csv

Observed coverage of the 90% prediction intervals:

| Feature | Session 2 | Session 3 |
|---|---:|---:|
| Alpha peak | 80% | 100% |
| Alpha power | 60% | 70% |
| 1/f exponent | 80% | 90% |
| Alpha coherence | 80% | 80% |

Alpha-power prediction remains a limitation and requires further calibration.
