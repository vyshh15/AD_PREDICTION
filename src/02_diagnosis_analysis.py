"""Summarize observed diagnosis labels in the available ADNI source."""

from adni_pipeline import load_adni_dataset


def main() -> None:
    frame = load_adni_dataset()
    if "DIAGNOSIS_LABEL" not in frame:
        raise ValueError("ADNI source is missing DIAGNOSIS_LABEL")
    print(frame["DIAGNOSIS_LABEL"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()