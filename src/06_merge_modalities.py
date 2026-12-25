"""Load and merge available ADNI modalities."""

from adni_pipeline import load_adni_dataset


def main() -> None:
    frame = load_adni_dataset()
    print(f"Rows: {len(frame)}")
    print(f"Participants: {frame['RID'].nunique()}")
    print("Available feature columns:")
    for column in frame.columns:
        if column.startswith("ST") or column in {
            "ABETA",
            "TAU",
            "PTAU",
            "APOE_GENOTYPE",
            "AGE",
            "PTGENDER",
            "PTEDUCAT",
        }:
            print(column)


if __name__ == "__main__":
    main()