
import pandas as pd
from pathlib import Path

path = Path(
    "data/raw/FINAL_MULTIMODAL/ADNI_multimodal_ML_ready.csv"
)

df = pd.read_csv(path)

# Convert visit codes into chronological month numbers
visit_order = {
    "bl": 0,
    "m12": 12,
    "m24": 24,
    "m36": 36,
    "m48": 48,
    "m60": 60
}

df["MONTH"] = df["VISCODE"].map(visit_order)

if df["MONTH"].isna().any():
    print("WARNING: Unrecognized visit codes:")
    print(df.loc[df["MONTH"].isna(), "VISCODE"].unique())

df = df.dropna(subset=["MONTH"]).copy()
df["MONTH"] = df["MONTH"].astype(int)

df = df.sort_values(["RID", "MONTH"])

print("=" * 70)
print("CHRONOLOGICAL DIAGNOSIS TRANSITION ANALYSIS")
print("=" * 70)

# Keep adjacent observed visits for each participant
df["NEXT_DIAGNOSIS"] = (
    df.groupby("RID")["DIAGNOSIS_LABEL"].shift(-1)
)

df["NEXT_VISIT"] = (
    df.groupby("RID")["VISCODE"].shift(-1)
)

transitions = df.dropna(
    subset=["NEXT_DIAGNOSIS"]
).copy()

transitions["TRANSITION"] = (
    transitions["DIAGNOSIS_LABEL"]
    + " -> "
    + transitions["NEXT_DIAGNOSIS"]
)

print("\n1. ADJACENT OBSERVED VISIT TRANSITIONS")
print(
    transitions["TRANSITION"]
    .value_counts()
    .to_string()
)

print("\n2. MCI PARTICIPANTS WITH A LATER DEMENTIA DIAGNOSIS")

mci_to_dementia = transitions[
    (transitions["DIAGNOSIS_LABEL"] == "MCI")
    & (transitions["NEXT_DIAGNOSIS"] == "Dementia")
]

print("Transition records:", len(mci_to_dementia))
print("Unique participants:", mci_to_dementia["RID"].nunique())

print(
    mci_to_dementia[
        ["RID", "VISCODE", "NEXT_VISIT",
         "DIAGNOSIS_LABEL", "NEXT_DIAGNOSIS"]
    ].to_string(index=False)
)

print("\n3. CN PARTICIPANTS WITH A LATER MCI DIAGNOSIS")

cn_to_mci = transitions[
    (transitions["DIAGNOSIS_LABEL"] == "CN")
    & (transitions["NEXT_DIAGNOSIS"] == "MCI")
]

print("Transition records:", len(cn_to_mci))
print("Unique participants:", cn_to_mci["RID"].nunique())

print(
    cn_to_mci[
        ["RID", "VISCODE", "NEXT_VISIT",
         "DIAGNOSIS_LABEL", "NEXT_DIAGNOSIS"]
    ].to_string(index=False)
)

print("\n4. PARTICIPANTS WITH COMPLETE CHRONOLOGICAL DIAGNOSIS HISTORY")

for rid, group in df.groupby("RID"):
    group = group.sort_values("MONTH")

    if group["DIAGNOSIS_LABEL"].nunique() > 1:
        history = " -> ".join(
            group["DIAGNOSIS_LABEL"].astype(str)
        )

        visits = " -> ".join(
            group["VISCODE"].astype(str)
        )

        print(f"RID {rid}: {history} | Visits: {visits}")

print("\n5. SAVE TRANSITION REPORT")

output_dir = Path("data/processed/diagnosis_analysis")
output_dir.mkdir(parents=True, exist_ok=True)

transitions.to_csv(
    output_dir / "chronological_transitions.csv",
    index=False
)

print("Saved:", output_dir / "chronological_transitions.csv")

print("\nANALYSIS COMPLETE")

