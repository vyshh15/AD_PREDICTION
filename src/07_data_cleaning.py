"""Validate and clean the model-ready ADNI table."""

import pandas as pd

from adni_pipeline import MODEL_DATA_PATH, clean_model_data


def main() -> None:
    if not MODEL_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing model-ready data: {MODEL_DATA_PATH}. Run 05_extract_features.py."
        )
    cleaned = clean_model_data(pd.read_csv(MODEL_DATA_PATH, low_memory=False))
    cleaned.to_csv(MODEL_DATA_PATH, index=False)
    print(cleaned["TARGET"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()