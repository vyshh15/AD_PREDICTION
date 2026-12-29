"""Audit available ADNI inputs and report exact missing sources."""

from adni_pipeline import PREMERGED_PATH, audit_sources, load_adni_dataset


def main() -> None:
    print("=" * 60)
    print("ADNI ALZHEIMER'S PROJECT - DATA AUDIT")
    print("=" * 60)
    if PREMERGED_PATH.exists():
        frame = load_adni_dataset(PREMERGED_PATH)
        print(f"Premerged source: {PREMERGED_PATH}")
        print(f"Rows: {len(frame)}")
        print(f"Participants: {frame['RID'].nunique()}")
        return

    missing = audit_sources()
    print("No premerged ADNI dataset was found.")
    print("Expected raw source patterns:")
    for path in missing:
        print(path)
    print("Raw ADNI data is required before training.")


if __name__ == "__main__":
    main()