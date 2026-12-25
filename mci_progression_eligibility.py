
import pandas as pd
from pathlib import Path

path = Path(
    "data/raw/FINAL_MULTIMODAL/ADNI_multimodal_ML_ready.csv"
)

df = pd.read_csv(path, low_memory=False)

visit_order = {
    "bl": 0,
    "m12": 12,
    "m24": 24,
    "m36": 36,
    "m48": 48,
    "m60": 60
}

df = df.copy()
df["MONTH"] = df["VISCODE"].map(visit_order)

df = df.dropna(subset=["MONTH"]).copy()
df["MONTH"] = df["MONTH"].astype(int)
df = df.sort_values(["RID", "MONTH"])

# Identify MRI, CSF and APOE features
id_cols = ["RID", "VISCODE", "MONTH", "DIAGNOSIS_LABEL"]

mri_cols = [
    c for c in df.columns
    if c.startswith("ST") and c not in id_cols
]

csf_cols = [
    c for c in ["ABETA", "TAU", "PTAU"]
    if c in df.columns
]

apoe_cols = [
    c for c in ["APOE_GENOTYPE"]
    if c in df.columns
]

records = []

for rid, group in df.groupby("RID"):

    group = group.sort_values("MONTH").reset_index(drop=True)

    mci_rows = group[
        group["DIAGNOSIS_LABEL"] == "MCI"
    ]

    if mci_rows.empty:
        continue

    # Earliest observed MCI visit = index visit
    index_row = mci_rows.iloc[0]

    later_rows = group[
        group["MONTH"] > index_row["MONTH"]
    ]

    later_dementia = later_rows[
        later_rows["DIAGNOSIS_LABEL"] == "Dementia"
    ]

    later_cn = later_rows[
        later_rows["DIAGNOSIS_LABEL"] == "CN"
    ]

    if not later_dementia.empty:
        first_dementia = later_dementia.iloc[0]

        outcome = "MCI_TO_DEMENTIA"
        followup_months = (
            first_dementia["MONTH"] - index_row["MONTH"]
        )
        dementia_visit = first_dementia["VISCODE"]

    elif not later_cn.empty:
        outcome = "MCI_TO_CN_OR_RECLASSIFICATION"
        followup_months = (
            group.iloc[-1]["MONTH"] - index_row["MONTH"]
        )
        dementia_visit = None

    elif len(later_rows) > 0:
        outcome = "MCI_NO_DEMENTIA_OBSERVED"
        followup_months = (
            group.iloc[-1]["MONTH"] - index_row["MONTH"]
        )
        dementia_visit = None

    else:
        outcome = "NO_FOLLOWUP_AFTER_MCI"
        followup_months = 0
        dementia_visit = None

    # Feature availability at the index MCI visit
    mri_available = (
        index_row[mri_cols].notna().sum()
        if mri_cols else 0
    )

    csf_available = (
        index_row[csf_cols].notna().sum()
        if csf_cols else 0
    )

    apoe_available = (
        index_row[apoe_cols].notna().sum()
        if apoe_cols else 0
    )

    records.append({
        "RID": rid,
        "INDEX_VISIT": index_row["VISCODE"],
        "INDEX_MONTH": index_row["MONTH"],
        "OUTCOME_GROUP": outcome,
        "FOLLOWUP_MONTHS": followup_months,
        "FIRST_DEMENTIA_VISIT": dementia_visit,
        "MRI_AVAILABLE": mri_available,
        "MRI_TOTAL": len(mri_cols),
        "CSF_AVAILABLE": csf_available,
        "CSF_TOTAL": len(csf_cols),
        "APOE_AVAILABLE": apoe_available,
        "APOE_TOTAL": len(apoe_cols),
        "TOTAL_VISITS": len(group)
    })

cohort = pd.DataFrame(records)

print("=" * 75)
print("MCI PROGRESSION COHORT ELIGIBILITY")
print("=" * 75)

print("\n1. PARTICIPANTS WITH AN OBSERVED MCI VISIT")
print(len(cohort))

print("\n2. OUTCOME GROUP DISTRIBUTION")
print(cohort["OUTCOME_GROUP"].value_counts().to_string())

print("\n3. FOLLOW-UP DURATION BY OUTCOME")
print(
    cohort.groupby("OUTCOME_GROUP")["FOLLOWUP_MONTHS"]
    .describe()
    .round(2)
    .to_string()
)

print("\n4. INDEX-VISIT FEATURE AVAILABILITY")

for modality in ["MRI", "CSF", "APOE"]:

    available = f"{modality}_AVAILABLE"
    total = f"{modality}_TOTAL"

    if total in cohort.columns and cohort[total].iloc[0] > 0:
        print(
            f"{modality}: "
            f"{(cohort[available] == cohort[total]).sum()} "
            f"participants have all {modality} features"
        )

print("\n5. MCI-TO-DEMENTIA PARTICIPANTS")

print(
    cohort[
        cohort["OUTCOME_GROUP"] == "MCI_TO_DEMENTIA"
    ].sort_values("FOLLOWUP_MONTHS")[
        [
            "RID",
            "INDEX_VISIT",
            "FIRST_DEMENTIA_VISIT",
            "FOLLOWUP_MONTHS",
            "MRI_AVAILABLE",
            "CSF_AVAILABLE",
            "APOE_AVAILABLE",
            "TOTAL_VISITS"
        ]
    ].to_string(index=False)
)

print("\n6. POTENTIAL CONTROL PARTICIPANTS")

controls = cohort[
    cohort["OUTCOME_GROUP"] == "MCI_NO_DEMENTIA_OBSERVED"
]

print("Participants with later visits but no observed Dementia:",
      len(controls))

print("\n7. SAVE ELIGIBILITY REPORT")

output_dir = Path("data/processed/diagnosis_analysis")
output_dir.mkdir(parents=True, exist_ok=True)

cohort.to_csv(
    output_dir / "mci_progression_eligibility.csv",
    index=False
)

print(
    "Saved:",
    output_dir / "mci_progression_eligibility.csv"
)

print("\nANALYSIS COMPLETE")

