import pandas as pd
import numpy as np
import os

df = pd.read_csv(
    "outputs/tables/spectral_features_comparison.csv"
)

features = [
    "Alpha_peak_Hz",
    "Alpha_power",
    "One_over_f_exponent"
]

results = []

for dataset in ["Real", "Synthetic"]:
    for channel in ["Fp1", "Fp2"]:
        subset = df[
            (df["Dataset"] == dataset) &
            (df["Channel"] == channel)
        ].copy()

        for feature in features:
            # Average windows within each person-session
            session_means = (
                subset.groupby(
                    ["Person_ID", "Session_ID"]
                )[feature].mean().reset_index()
            )

            # Average sessions within each person
            person_means = (
                session_means.groupby("Person_ID")[feature]
                .mean()
            )

            # Overall mean
            grand_mean = session_means[feature].mean()

            # Between-person variance
            between_person = person_means.var(ddof=1)

            # Between-session variance after removing person mean
            merged = session_means.merge(
                person_means.rename("Person_mean"),
                on="Person_ID"
            )

            session_residual = (
                merged[feature] - merged["Person_mean"]
            )

            between_session = session_residual.var(ddof=1)

            # Within-session variance from individual windows
            window_data = subset.merge(
                session_means.rename(
                    columns={feature: "Session_mean"}
                ),
                on=["Person_ID", "Session_ID"]
            )

            within_session = (
                window_data[feature] -
                window_data["Session_mean"]
            ).var(ddof=1)

            total = (
                between_person +
                between_session +
                within_session
            )

            results.append({
                "Dataset": dataset,
                "Channel": channel,
                "Feature": feature,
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
    "outputs/tables/variance_decomposition.csv",
    index=False
)

print("\nVARIANCE DECOMPOSITION")
print(result_df.round(3).to_string(index=False))

print("\nSaved outputs/tables/variance_decomposition.csv")
