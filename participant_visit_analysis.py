
import pandas as pd
from pathlib import Path

path = Path(
    "data/raw/FINAL_MULTIMODAL/ADNI_multimodal_ML_ready.csv"
)

df = pd.read_csv(path)

print("=" * 70)
print("PARTICIPANT-LEVEL VISIT ANALYSIS")
print("=" * 70)

# Visits per participant
visits = (
    df.groupby("RID")
    .agg(
        visit_count=("VISCODE", "nunique"),
        visits=("VISCODE", lambda x: ", ".join(x)),
        diagnosis_count=("DIAGNOSIS_LABEL", "nunique"),
        diagnoses=("DIAGNOSIS_LABEL", lambda x: ", ".join(sorted(x.unique())))
    )
    .reset_index()
)

print("\nVISIT COUNT DISTRIBUTION")
print(visits["visit_count"].value_counts().sort_index())

print("\nPARTICIPANTS WITH MULTIPLE VISITS")
print(
    visits[visits["visit_count"] > 1]
    .sort_values("visit_count", ascending=False)
    .head(20)
    .to_string(index=False)
)

print("\nDIAGNOSIS CHANGES PER PARTICIPANT")
print(visits["diagnosis_count"].value_counts().sort_index())

print("\nPARTICIPANTS WITH CHANGING DIAGNOSIS")
print(
    visits[visits["diagnosis_count"] > 1]
    .head(20)
    .to_string(index=False)
)

print("\nTOTAL PARTICIPANTS:", len(visits))
print("TOTAL OBSERVATIONS:", len(df))

print("\nANALYSIS COMPLETE")

