import pandas as pd
from pathlib import Path

dictionary_path = Path("data/raw/DATA_DICTIONARY.csv")
dataset_path = Path(
    "data/processed/mci_progression/"
    "MCI_24month_multimodal_features.csv"
)

output_dir = Path(
    "data/processed/mci_progression/feature_audit"
)
output_dir.mkdir(parents=True, exist_ok=True)

dictionary = pd.read_csv(dictionary_path, low_memory=False)
data = pd.read_csv(dataset_path, low_memory=False)

required = ["TBLNAME", "FLDNAME", "TEXT", "UNITS"]
missing = [c for c in required if c not in dictionary.columns]

if missing:
    raise ValueError(f"Dictionary missing columns: {missing}")

for col in ["TBLNAME", "FLDNAME", "TEXT", "UNITS"]:
    dictionary[col] = dictionary[col].fillna("").astype(str).str.strip()

dictionary["TABLE_NORM"] = dictionary["TBLNAME"].str.upper()
dictionary["FIELD_NORM"] = dictionary["FLDNAME"].str.upper()

mri_features = [
    c for c in data.columns
    if c.upper().startswith("ST")
]

print("=" * 75)
print("PROGRESSION DATASET MRI MAPPING AUDIT")
print("=" * 75)

print("MRI features in dataset:", len(mri_features))

# Restrict mappings to the exact UCSFFSX7 table.
source = dictionary[
    dictionary["TABLE_NORM"] == "UCSFFSX7"
].copy()

rows = []

for feature in mri_features:
    matches = source[
        source["FIELD_NORM"] == feature.upper()
    ][["TBLNAME", "FLDNAME", "TEXT", "UNITS"]].drop_duplicates()

    if len(matches) == 0:
        rows.append({
            "Feature": feature,
            "Status": "UNMATCHED",
            "Source_Table": "",
            "Dictionary_Field": "",
            "Description": "",
            "Units": ""
        })

    elif len(matches) > 1:
        rows.append({
            "Feature": feature,
            "Status": f"AMBIGUOUS ({len(matches)} definitions)",
            "Source_Table": "UCSFFSX7",
            "Dictionary_Field": " | ".join(matches["FLDNAME"]),
            "Description": " | ".join(matches["TEXT"]),
            "Units": " | ".join(matches["UNITS"])
        })

    else:
        match = matches.iloc[0]
        rows.append({
            "Feature": feature,
            "Status": "MAPPED",
            "Source_Table": match["TBLNAME"],
            "Dictionary_Field": match["FLDNAME"],
            "Description": match["TEXT"],
            "Units": match["UNITS"]
        })

result = pd.DataFrame(rows)

print("\nMAPPING STATUS")
print(result["Status"].value_counts().to_string())

print("\nUNMATCHED FEATURES")
print(
    result[result["Status"] == "UNMATCHED"][
        ["Feature"]
    ].to_string(index=False)
)

print("\nAMBIGUOUS FEATURES")
print(
    result[result["Status"].str.startswith("AMBIGUOUS")][
        ["Feature", "Description", "Units"]
    ].to_string(index=False)
)

# Inspect the seven high-correlation pairs from the previous audit.
pairs = [
    ("ST151SV", "ST152SV"),
    ("ST150SV", "ST152SV"),
    ("ST150SV", "ST151SV"),
    ("ST148SV", "ST149SV"),
    ("ST147SV", "ST149SV"),
    ("ST28SA", "ST87sa"),
    ("ST149SV", "ST154SV"),
]

print("\n" + "=" * 75)
print("HIGH-CORRELATION FEATURE DEFINITIONS")
print("=" * 75)

for a, b in pairs:
    print(f"\nPAIR: {a} / {b}")

    for feature in [a, b]:
        item = result[
            result["Feature"].str.upper() == feature.upper()
        ]

        if item.empty:
            print(feature, "NOT FOUND IN CURRENT DATASET")
        else:
            print(item.to_string(index=False))

output_path = output_dir / "progression_mri_anatomical_mapping.csv"
result.to_csv(output_path, index=False)

print("\nMAPPING FILE SAVED:")
print(output_path.resolve())

print("\nMRI MAPPING AUDIT COMPLETE")
