
import pandas as pd
from pathlib import Path

source_path = Path(
    "data/raw/FINAL_MULTIMODAL/ADNI_multimodal_ML_ready.csv"
)

cohort_path = Path(
    "data/processed/diagnosis_analysis/"
    "mci_24month_candidate_cohort.csv"
)

output_dir = Path("data/processed/mci_progression")
output_dir.mkdir(parents=True, exist_ok=True)

# Load original measurements and candidate participants
source = pd.read_csv(source_path, low_memory=False)
cohort = pd.read_csv(cohort_path, low_memory=False)

print("=" * 70)
print("BUILDING MCI MULTIMODAL FEATURE DATASET")
print("=" * 70)

# Identify modality columns
mri_cols = [
    c for c in source.columns
    if c.startswith("ST")
]

csf_cols = [
    c for c in ["ABETA", "TAU", "PTAU"]
    if c in source.columns
]

apoe_cols = [
    c for c in ["APOE_GENOTYPE"]
    if c in source.columns
]

feature_cols = mri_cols + csf_cols + apoe_cols

print("\n1. FEATURE INVENTORY")
print("MRI features:", len(mri_cols))
print("CSF features:", len(csf_cols))
print("APOE features:", len(apoe_cols))
print("Total predictors:", len(feature_cols))

# Verify source participant-visit key uniqueness
print("\n2. VERIFY SOURCE KEYS")

print(
    "Duplicate source RID + VISCODE:",
    source.duplicated(["RID", "VISCODE"]).sum()
)

print(
    "Duplicate candidate RID + INDEX_VISIT:",
    cohort.duplicated(["RID", "INDEX_VISIT"]).sum()
)

# Select only the MCI index visit measurements
index_data = source[
    ["RID", "VISCODE", "DIAGNOSIS_LABEL"] + feature_cols
].copy()

# Match candidate records to their actual index visit
merged = cohort.merge(
    index_data,
    left_on=["RID", "INDEX_VISIT"],
    right_on=["RID", "VISCODE"],
    how="left",
    validate="one_to_one",
    indicator=True
)

print("\n3. MATCHING RESULTS")
print(merged["_merge"].value_counts().to_string())

if not (merged["_merge"] == "both").all():
    raise ValueError(
        "Some candidate participants could not be matched "
        "to their original index-visit measurements."
    )

if not (merged["DIAGNOSIS_LABEL"] == "MCI").all():
    raise ValueError(
        "At least one matched index visit is not labelled MCI."
    )

# Check that measurements are complete
missing = merged[feature_cols].isna().sum()

print("\n4. MISSING FEATURE VALUES")
print("Total missing:", missing.sum())

if missing.sum() > 0:
    print(missing[missing > 0].to_string())

    raise ValueError(
        "Missing predictor values detected. "
        "Do not proceed until investigated."
    )

# Construct model dataset
model_df = merged[
    ["RID", "INDEX_VISIT", "TARGET"] + feature_cols
].copy()

# Check target distribution
print("\n5. TARGET DISTRIBUTION")
print(model_df["TARGET"].value_counts().sort_index())

# Check APOE encoding
print("\n6. APOE VALUES")
print(model_df["APOE_GENOTYPE"].value_counts(dropna=False))

# Identify non-numeric predictors
non_numeric = model_df[
    feature_cols
].select_dtypes(exclude="number").columns.tolist()

print("\n7. NON-NUMERIC PREDICTORS")
print(non_numeric)

# Save feature dataset
output_path = output_dir / "MCI_24month_multimodal_features.csv"

model_df.to_csv(output_path, index=False)

print("\n8. FINAL DATASET")
print("Shape:", model_df.shape)
print("Participants:", model_df["RID"].nunique())
print("Predictors:", len(feature_cols))
print("Saved:", output_path)

print("\nBUILD COMPLETE")

