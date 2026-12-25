import pandas as pd
import numpy as np
from pathlib import Path
import pytest

path = Path(
    "data/processed/mci_progression/"
    "MCI_24month_multimodal_features.csv"
)

if not path.exists():
    pytest.skip(
        f"Missing genuine ADNI feature dataset: {path}",
        allow_module_level=True,
    )

df = pd.read_csv(path)

relationships = [
    ("ST150SV", "ST151SV", "ST152SV",
     "Cortical white matter volume"),
    ("ST147SV", "ST148SV", "ST149SV",
     "Cortical grey matter volume"),
]

print("=" * 75)
print("MRI LEFT + RIGHT = TOTAL VALIDATION")
print("=" * 75)

for left, right, total, label in relationships:

    print(f"\n{label}")
    print("-" * 60)

    calculated_total = df[left] + df[right]
    difference = df[total] - calculated_total

    print("Left feature:", left)
    print("Right feature:", right)
    print("Total feature:", total)

    print("Mean absolute difference:",
          round(difference.abs().mean(), 6))

    print("Maximum absolute difference:",
          round(difference.abs().max(), 6))

    print("Exact equality:",
          int(np.isclose(
              calculated_total,
              df[total],
              rtol=0,
              atol=0.01
          ).sum()),
          "/", len(df))

    print("Correlation (calculated vs recorded total):",
          round(calculated_total.corr(df[total]), 6))

    print("\nFirst five comparisons:")
    comparison = pd.DataFrame({
        "Left": df[left],
        "Right": df[right],
        "Calculated_Total": calculated_total,
        "Recorded_Total": df[total],
        "Difference": difference
    })

    print(comparison.head().round(3).to_string(index=False))

print("\n" + "=" * 75)
print("HEMISPHERIC SURFACE AREA RELATIONSHIP")
print("=" * 75)

left = "ST28SA"
right = "ST87sa"

print("Left hemisphere white matter surface area:", left)
print("Right hemisphere white matter surface area:", right)
print("Correlation:", round(df[left].corr(df[right]), 6))

print("\nMRI VOLUME RELATIONSHIP TEST COMPLETE")
