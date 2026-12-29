"""Create the fixed-horizon eligible MCI cohort."""

from adni_pipeline import COHORT_PATH, build_mci_cohort, load_adni_dataset


def main() -> None:
    source = load_adni_dataset()
    cohort = build_mci_cohort(source)
    COHORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(COHORT_PATH, index=False)
    print(cohort["TARGET"].value_counts().sort_index().to_string())
    print(f"Saved: {COHORT_PATH}")


if __name__ == "__main__":
    main()