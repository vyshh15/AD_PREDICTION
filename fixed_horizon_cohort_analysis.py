
import pandas as pd
from pathlib import Path

path = Path(
    "data/processed/diagnosis_analysis/"
    "mci_progression_eligibility.csv"
)

df = pd.read_csv(path)

HORIZON = 24

print("=" * 70)
print("24-MONTH MCI PROGRESSION COHORT ANALYSIS")
print("=" * 70)

# Positive cases: Dementia diagnosed within 24 months
cases = df[
    (df["OUTCOME_GROUP"] == "MCI_TO_DEMENTIA")
    & (df["FOLLOWUP_MONTHS"] <= HORIZON)
].copy()

# Potential controls: At least 24 months of follow-up
# without an observed Dementia diagnosis
controls = df[
    (df["OUTCOME_GROUP"] == "MCI_NO_DEMENTIA_OBSERVED")
    & (df["FOLLOWUP_MONTHS"] >= HORIZON)
].copy()

print("\n1. INITIAL ELIGIBLE COHORT")
print("Positive cases:", len(cases))
print("Potential controls:", len(controls))
print("Total:", len(cases) + len(controls))

print("\n2. POSITIVE CASES BY TIME TO DEMENTIA")
print(
    cases["FOLLOWUP_MONTHS"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\n3. CONTROL FOLLOW-UP DISTRIBUTION")
print(
    controls["FOLLOWUP_MONTHS"]
    .value_counts()
    .sort_index()
    .to_string()
)

# Complete MRI means all 323 features available
cases["MRI_COMPLETE"] = (
    cases["MRI_AVAILABLE"] == cases["MRI_TOTAL"]
)

controls["MRI_COMPLETE"] = (
    controls["MRI_AVAILABLE"] == controls["MRI_TOTAL"]
)

print("\n4. MRI COMPLETENESS")
print("Cases with complete MRI:",
      cases["MRI_COMPLETE"].sum(), "/", len(cases))

print("Controls with complete MRI:",
      controls["MRI_COMPLETE"].sum(), "/", len(controls))

# All three modalities available
for group_name, group in [
    ("CASES", cases),
    ("CONTROLS", controls)
]:
    complete = (
        (group["MRI_COMPLETE"])
        & (group["CSF_AVAILABLE"] == group["CSF_TOTAL"])
        & (group["APOE_AVAILABLE"] == group["APOE_TOTAL"])
    )

    print(
        f"{group_name} with complete MRI + CSF + APOE:",
        complete.sum(), "/", len(group)
    )

# Strict multimodal cohort
cases_mm = cases[
    cases["MRI_COMPLETE"]
    & (cases["CSF_AVAILABLE"] == cases["CSF_TOTAL"])
    & (cases["APOE_AVAILABLE"] == cases["APOE_TOTAL"])
].copy()

controls_mm = controls[
    controls["MRI_COMPLETE"]
    & (controls["CSF_AVAILABLE"] == controls["CSF_TOTAL"])
    & (controls["APOE_AVAILABLE"] == controls["APOE_TOTAL"])
].copy()

final_cohort = pd.concat(
    [
        cases_mm.assign(TARGET=1),
        controls_mm.assign(TARGET=0)
    ],
    ignore_index=True
)

print("\n5. COMPLETE MULTIMODAL COHORT")
print("Positive:", len(cases_mm))
print("Negative:", len(controls_mm))
print("Total:", len(final_cohort))

print("\n6. PARTICIPANT IDS")
print("Positive RIDs:", cases_mm["RID"].tolist())
print("Negative RIDs:", controls_mm["RID"].tolist())

output_dir = Path("data/processed/diagnosis_analysis")
output_dir.mkdir(parents=True, exist_ok=True)

final_cohort.to_csv(
    output_dir / "mci_24month_candidate_cohort.csv",
    index=False
)

print("\nSaved candidate cohort:")
print(
    output_dir / "mci_24month_candidate_cohort.csv"
)

print("\nANALYSIS COMPLETE")

