
import pandas as pd
import numpy as np
from pathlib import Path

path = Path(
    "data/processed/mci_progression/"
    "MCI_24month_multimodal_features.csv"
)

df = pd.read_csv(path, low_memory=False)

output_dir = Path("data/processed/mci_progression/feature_audit")
output_dir.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("MCI MULTIMODAL FEATURE QUALITY AUDIT")
print("=" * 70)

# Separate metadata, target and predictors
metadata = ["RID", "INDEX_VISIT", "TARGET"]

feature_cols = [
    c for c in df.columns
    if c not in metadata
]

X = df[feature_cols].copy()

print("\n1. DATASET INFORMATION")
print("Shape:", df.shape)
print("Participants:", df["RID"].nunique())
print("Predictors:", len(feature_cols))

print("\n2. DATA TYPES")
print(X.dtypes.value_counts())

print("\n3. CONSTANT FEATURES")

constant_cols = [
    c for c in X.columns
    if X[c].nunique(dropna=False) <= 1
]

print("Constant feature count:", len(constant_cols))
print(constant_cols)

print("\n4. DUPLICATE FEATURE COLUMNS")

duplicate_cols = []

for i, col in enumerate(X.columns):
    for previous in X.columns[:i]:
        if X[col].equals(X[previous]):
            duplicate_cols.append((previous, col))

print("Duplicate feature pairs:", len(duplicate_cols))

for pair in duplicate_cols[:30]:
    print(pair)

print("\n5. NUMERIC FEATURE SUMMARY")

numeric = X.select_dtypes(include=np.number)

summary = numeric.describe().T
summary["missing"] = numeric.isna().sum()
summary["unique_values"] = numeric.nunique()

print(summary.head(15).round(3).to_string())

print("\n6. NON-NUMERIC FEATURES")

non_numeric = X.select_dtypes(
    exclude=np.number
)

for col in non_numeric.columns:
    print(f"\n{col}")
    print(non_numeric[col].value_counts(dropna=False))

print("\n7. INFINITE VALUES")

infinite_count = np.isinf(
    numeric.to_numpy(dtype=float)
).sum()

print("Infinite values:", infinite_count)

print("\n8. TARGET DISTRIBUTION BY INDEX VISIT")

print(
    pd.crosstab(
        df["INDEX_VISIT"],
        df["TARGET"],
        margins=True
    )
)

print("\n9. MRI FEATURE VARIANCE")

mri_cols = [
    c for c in numeric.columns
    if c.startswith("ST")
]

variance = numeric[mri_cols].var().sort_values()

print("MRI feature count:", len(mri_cols))
print("\nLowest 20 MRI variances:")
print(variance.head(20).round(6).to_string())

print("\n10. HIGHLY CORRELATED NUMERIC FEATURES")

corr = numeric.corr().abs()

upper = corr.where(
    np.triu(
        np.ones(corr.shape),
        k=1
    ).astype(bool)
)

high_corr = (
    upper.stack()
    .reset_index()
)

high_corr.columns = [
    "FEATURE_1",
    "FEATURE_2",
    "CORRELATION"
]

high_corr = high_corr[
    high_corr["CORRELATION"] >= 0.98
].sort_values(
    "CORRELATION",
    ascending=False
)

print("Pairs with correlation >= 0.98:", len(high_corr))
print(high_corr.head(30).to_string(index=False))

# Save audit reports
summary.to_csv(output_dir / "numeric_feature_summary.csv")

pd.DataFrame({
    "constant_feature": constant_cols
}).to_csv(
    output_dir / "constant_features.csv",
    index=False
)

high_corr.to_csv(
    output_dir / "high_correlation_pairs.csv",
    index=False
)

pd.DataFrame(
    duplicate_cols,
    columns=["FEATURE_1", "FEATURE_2"]
).to_csv(
    output_dir / "duplicate_feature_pairs.csv",
    index=False
)

print("\n11. REPORTS SAVED")
print(output_dir.resolve())

print("\nFEATURE AUDIT COMPLETE")

