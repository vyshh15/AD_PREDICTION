import pandas as pd
from pathlib import Path

source = Path(
    "data/processed/mci_progression/"
    "MCI_24month_multimodal_features.csv"
)

output_dir = Path(
    "data/processed/mci_progression/feature_audit"
)
output_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(source)

remove_features = ["ST152SV", "ST149SV"]

for feature in remove_features:
    if feature not in df.columns:
        raise ValueError(f"Expected feature missing: {feature}")

reduced = df.drop(columns=remove_features)

output = output_dir / "MCI_24month_multimodal_features_reduced.csv"
reduced.to_csv(output, index=False)

print("=" * 65)
print("REDUCED DATASET CREATED")
print("=" * 65)

print("Original shape:", df.shape)
print("Reduced shape:", reduced.shape)
print("Removed features:", remove_features)
print("Original predictors:", len(df.columns) - 3)
print("Reduced predictors:", len(reduced.columns) - 3)
print("Participants:", reduced["RID"].nunique())

print("\nTarget distribution:")
print(reduced["TARGET"].value_counts().sort_index())

print("\nMissing values:", int(reduced.isna().sum().sum()))

print("\nSaved to:")
print(output.resolve())
