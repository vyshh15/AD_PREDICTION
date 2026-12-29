"""Extract baseline features for the eligible MCI cohort."""

from adni_pipeline import (
    COHORT_PATH,
    MODEL_DATA_PATH,
    build_mci_cohort,
    clean_model_data,
    extract_features,
    load_adni_dataset,
)


def main() -> None:
    source = load_adni_dataset()
    cohort = build_mci_cohort(source)
    model_data = clean_model_data(extract_features(source, cohort))
    MODEL_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    model_data.to_csv(MODEL_DATA_PATH, index=False)
    cohort.to_csv(COHORT_PATH, index=False)
    print(f"Model-ready rows: {len(model_data)}")
    print(f"Saved: {MODEL_DATA_PATH}")


if __name__ == "__main__":
    main()