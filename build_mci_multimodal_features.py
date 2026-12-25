"""Build the model-ready MCI multimodal feature dataset."""

from __future__ import annotations

from pathlib import Path

from src.adni_pipeline import prepare_data


OUTPUT_PATH = Path(
    "data/processed/mci_progression/MCI_24month_multimodal_features.csv"
)


def main() -> None:
    model_data = prepare_data()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    model_data.to_csv(OUTPUT_PATH, index=False)
    print(f"Shape: {model_data.shape}")
    print(f"Participants: {model_data['RID'].nunique()}")
    print(f"Target distribution: {model_data['TARGET'].value_counts().sort_index().to_dict()}")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
