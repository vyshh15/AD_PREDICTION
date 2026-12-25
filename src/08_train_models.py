"""Train and compare all requested models and feature groups."""

import pandas as pd

from adni_pipeline import MODEL_DATA_PATH, prepare_data
from modeling import MODEL_PATH, train_and_save, train_clinical_model


def main() -> None:
    if MODEL_DATA_PATH.exists():
        data = pd.read_csv(MODEL_DATA_PATH, low_memory=False)
    else:
        data = prepare_data()
    artifact = train_and_save(data)
    clinical_artifact = train_clinical_model(data)
    print(f"Selected model: {artifact['model_name']}")
    print(f"Selected feature group: {artifact['feature_group']}")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Clinical model: {clinical_artifact['model_name']}")


if __name__ == "__main__":
    main()