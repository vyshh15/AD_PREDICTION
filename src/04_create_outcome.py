"""Construct the 24-month progression target for eligible MCI participants."""

from adni_pipeline import COHORT_PATH, build_mci_cohort, load_adni_dataset


def main() -> None:
    cohort = build_mci_cohort(load_adni_dataset())
    COHORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(COHORT_PATH, index=False)
    print(cohort[["RID", "INDEX_VISIT", "FOLLOWUP_MONTHS", "TARGET"]].to_string(index=False))


if __name__ == "__main__":
    main()