import pandas as pd
import pyreadr
from pathlib import Path

cohort = pd.read_csv(
    "data/processed/mci_progression/"
    "MCI_24month_multimodal_features.csv"
)

demog = pyreadr.read_r(
    "data/raw/ADNIMERGE/ADNIMERGE2/data/PTDEMOG.rda"
)["PTDEMOG"].copy()

cohort["RID"] = pd.to_numeric(
    cohort["RID"], errors="coerce"
).astype("Int64")

demog["RID"] = pd.to_numeric(
    demog["RID"], errors="coerce"
).astype("Int64")

for col in ["VISCODE", "VISCODE2"]:
    demog[col] = demog[col].astype("string").str.strip().str.lower()

print("=" * 75)
print("PTDEMOG VISIT CODE INVESTIGATION")
print("=" * 75)

print("\n1. VISCODE DISTRIBUTION")
print(demog["VISCODE"].value_counts(dropna=False).head(30))

print("\n2. VISCODE2 DISTRIBUTION")
print(demog["VISCODE2"].value_counts(dropna=False).head(30))

print("\n3. VISCODE / VISCODE2 CROSS-TABULATION")
print(pd.crosstab(
    demog["VISCODE"],
    demog["VISCODE2"],
    dropna=False
).to_string())

print("\n4. MATCHING USING VISCODE2")

for _, row in cohort.sort_values("RID").iterrows():
    records = demog[
        (demog["RID"] == row["RID"])
        & (demog["VISCODE2"] == str(row["INDEX_VISIT"]).lower())
    ]

    print(
        f"RID={row['RID']} "
        f"INDEX={row['INDEX_VISIT']} "
        f"MATCHES={len(records)}"
    )

print("\n5. ALL SOURCE RECORDS FOR FIRST FIVE COHORT PARTICIPANTS")

for rid in cohort["RID"].head(5):
    print(f"\nRID {rid}")

    records = demog[demog["RID"] == rid]

    columns = [
        "RID", "VISCODE", "VISCODE2", "VISDATE",
        "PTDOBYY", "PTGENDER", "PTEDUCAT",
        "ORIGPROT", "COLPROT"
    ]

    print(
        records[columns]
        .sort_values("VISDATE")
        .to_string(index=False)
    )

print("\n6. SOURCE RECORDS FOR TWO PREVIOUS MATCHES")

for rid in [448, 855]:
    print(f"\nRID {rid}")

    records = demog[demog["RID"] == rid]

    print(
        records[
            [
                "RID", "VISCODE", "VISCODE2", "VISDATE",
                "PTDOBYY", "PTGENDER", "PTEDUCAT",
                "ORIGPROT", "COLPROT"
            ]
        ].to_string(index=False)
    )

print("\nVISIT CODE INVESTIGATION COMPLETE")
