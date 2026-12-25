import pandas as pd
import pyreadr
from pathlib import Path

cohort_path = Path(
    "data/processed/mci_progression/"
    "MCI_24month_multimodal_features.csv"
)

demog_path = Path(
    "data/raw/ADNIMERGE/ADNIMERGE2/data/PTDEMOG.rda"
)

cohort = pd.read_csv(cohort_path)

demog = pyreadr.read_r(str(demog_path))["PTDEMOG"].copy()

cohort["RID"] = pd.to_numeric(
    cohort["RID"], errors="coerce"
).astype("Int64")

demog["RID"] = pd.to_numeric(
    demog["RID"], errors="coerce"
).astype("Int64")

print("=" * 75)
print("PROGRESSION COHORT DEMOGRAPHIC SOURCE AUDIT")
print("=" * 75)

print("\n1. SOURCE INFORMATION")
print("Cohort participants:", cohort["RID"].nunique())
print("PTDEMOG shape:", demog.shape)
print("PTDEMOG columns:")
print(demog.columns.tolist())

required = [
    "RID", "VISCODE", "VISDATE",
    "PTDOBYY", "PTGENDER", "PTEDUCAT"
]

missing = [c for c in required if c not in demog.columns]

if missing:
    raise ValueError(f"Missing expected fields: {missing}")

print("\n2. TARGET INDEX VISITS")
print(
    cohort[["RID", "INDEX_VISIT", "TARGET"]]
    .sort_values("RID")
    .to_string(index=False)
)

print("\n3. SOURCE DUPLICATES")
print(
    "Duplicate RID + VISCODE:",
    demog.duplicated(["RID", "VISCODE"]).sum()
)

target_rids = set(cohort["RID"].dropna())
target_visits = set(cohort["INDEX_VISIT"].dropna())

matched = demog[
    demog["RID"].isin(target_rids)
    & demog["VISCODE"].astype(str).str.lower().isin(target_visits)
].copy()

print("\n4. EXACT PARTICIPANT + VISIT MATCHING")
print("Expected cohort records:", len(cohort))
print("Matched source records:", len(matched))
print(
    "Matched unique participants:",
    matched["RID"].nunique()
)

print("\n5. MATCHING STATUS PER PARTICIPANT")

for _, row in cohort.iterrows():
    records = demog[
        (demog["RID"] == row["RID"])
        & (
            demog["VISCODE"].astype(str).str.lower()
            == str(row["INDEX_VISIT"]).lower()
        )
    ]

    print(
        f"RID={row['RID']} "
        f"INDEX_VISIT={row['INDEX_VISIT']} "
        f"matches={len(records)}"
    )

print("\n6. MATCHED DEMOGRAPHIC RECORDS")

columns = [
    "RID", "VISCODE", "VISDATE",
    "PTDOBYY", "PTGENDER", "PTEDUCAT"
]

print(
    matched[columns]
    .sort_values(["RID", "VISDATE"])
    .to_string(index=False)
)

print("\n7. DEMOGRAPHIC CONFLICTS IN MATCHED RECORDS")

for col in ["PTGENDER", "PTEDUCAT", "PTDOBYY"]:
    conflicts = matched.groupby("RID")[col].nunique(
        dropna=True
    )
    conflicts = conflicts[conflicts > 1]

    print(f"{col} conflicts:", len(conflicts))

print("\n8. SOURCE VISIT CODE DISTRIBUTION")
print(
    matched["VISCODE"]
    .value_counts(dropna=False)
    .to_string()
)

print("\nDEMOGRAPHIC SOURCE AUDIT COMPLETE")
