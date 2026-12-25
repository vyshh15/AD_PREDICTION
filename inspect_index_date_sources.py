import pandas as pd

cohort_path = (
    "data/processed/mci_progression/"
    "MCI_24month_multimodal_features.csv"
)

source_path = (
    "data/raw/FINAL_MULTIMODAL/"
    "ADNI_multimodal_ML_ready.csv"
)

cohort = pd.read_csv(cohort_path)
source = pd.read_csv(source_path)

cohort["RID"] = pd.to_numeric(
    cohort["RID"], errors="coerce"
).astype("Int64")

source["RID"] = pd.to_numeric(
    source["RID"], errors="coerce"
).astype("Int64")

print("=" * 75)
print("INDEX VISIT DATE SOURCE INVESTIGATION")
print("=" * 75)

print("\n1. SOURCE DATASET SHAPE")
print(source.shape)

print("\n2. DATE / VISIT RELATED SOURCE COLUMNS")
date_cols = [
    c for c in source.columns
    if any(word in c.lower() for word in [
        "date", "exam", "visit", "month"
    ])
]
print(date_cols)

print("\n3. SOURCE RECORDS FOR THE 42 INDEX VISITS")

for _, row in cohort.sort_values("RID").iterrows():
    records = source[
        (source["RID"] == row["RID"])
        & (
            source["VISCODE"].astype(str).str.lower()
            == str(row["INDEX_VISIT"]).lower()
        )
    ]

    print(
        f"\nRID={row['RID']} "
        f"INDEX={row['INDEX_VISIT']} "
        f"MATCHES={len(records)}"
    )

    if len(records):
        available = [
            c for c in [
                "RID", "VISCODE", "EXAMDATE",
                "EXAM_DATE", "VISDATE", "DIAGNOSIS_LABEL"
            ]
            if c in records.columns
        ]
        print(records[available].to_string(index=False))

print("\n4. SAMPLE DATE VALUES")
for col in date_cols:
    print(f"\n{col}")
    print(source[col].dropna().head(10).to_list())

print("\nDATE SOURCE INVESTIGATION COMPLETE")
