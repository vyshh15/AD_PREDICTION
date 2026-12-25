"""Extract the ADNI source files supplied in the datasets directory."""

from __future__ import annotations

import argparse
import io
import tarfile
import zipfile
from pathlib import Path
from typing import Final


ROOT: Final = Path(__file__).resolve().parents[1]
DEFAULT_DATASETS_DIR: Final = ROOT / "datsets" / "datsets"
DEFAULT_RAW_DIR: Final = ROOT / "data" / "raw"

CSV_ARCHIVES: Final = {
    "APOE.zip": ("APOE", "APOERES_"),
    "BIOMARKERS.zip": ("BIOMARKERS", "UPENNBIOMK_MASTER_"),
    "DIAGNOSTIC_SUMMARY.zip": ("DIAGNOSTIC_SUMMARY", "DXSUM_"),
    "ROSTER.zip": ("ROSTER", "ROSTER_"),
    "UCSFFSX7.zip": ("UCSFFSX7", "All_Subjects_UCSFFSX7_"),
}


def _write_member(
    source: io.BufferedIOBase,
    destination: Path,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as output:
        while chunk := source.read(1024 * 1024):
            output.write(chunk)


def extract_datasets(
    datasets_dir: Path = DEFAULT_DATASETS_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> list[Path]:
    """Extract required ADNI CSVs and the PTDEMOG R data file."""
    if not datasets_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {datasets_dir}")

    extracted: list[Path] = []
    for archive_name, (source_name, csv_prefix) in CSV_ARCHIVES.items():
        archive_path = datasets_dir / archive_name
        if not archive_path.exists():
            raise FileNotFoundError(f"Missing ADNI archive: {archive_path}")

        with zipfile.ZipFile(archive_path) as archive:
            csv_members = [
                name
                for name in archive.namelist()
                if name.endswith(".csv") and Path(name).name.startswith(csv_prefix)
            ]
            if len(csv_members) != 1:
                raise ValueError(
                    f"Expected one {csv_prefix} CSV in {archive_path}, "
                    f"found {len(csv_members)}"
                )
            member = csv_members[0]
            destination = raw_dir / source_name / Path(member).name
            with archive.open(member) as source:
                _write_member(source, destination)
            extracted.append(destination)

    adnimerge_path = datasets_dir / "ADNIMERGE.zip"
    if not adnimerge_path.exists():
        raise FileNotFoundError(f"Missing ADNI archive: {adnimerge_path}")
    pt_demog_member = "ADNIMERGE2/data/PTDEMOG.rda"
    pt_demog_destination = (
        raw_dir / "ADNIMERGE" / "ADNIMERGE2" / "data" / "PTDEMOG.rda"
    )
    with zipfile.ZipFile(adnimerge_path) as archive:
        nested_tar = archive.read("ADNIMERGE2.tar.gz")
    with tarfile.open(fileobj=io.BytesIO(nested_tar), mode="r:gz") as tar:
        member = tar.extractfile(pt_demog_member)
        if member is None:
            raise ValueError(
                f"{pt_demog_member} was not found in {adnimerge_path}"
            )
        _write_member(member, pt_demog_destination)
    extracted.append(pt_demog_destination)

    return extracted


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract the supplied ADNI archives into data/raw."
    )
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=DEFAULT_DATASETS_DIR,
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
    )
    args = parser.parse_args()
    for path in extract_datasets(args.datasets_dir, args.raw_dir):
        print(path)


if __name__ == "__main__":
    main()
