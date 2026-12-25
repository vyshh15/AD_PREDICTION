"""Shared paths and data-normalization helpers for the analysis scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pandas as pd


ROOT: Final = Path(__file__).resolve().parents[1]
RAW_DIR: Final = ROOT / "data" / "raw"
INTERIM_DIR: Final = ROOT / "data" / "interim"
PROCESSED_DIR: Final = ROOT / "data" / "processed"
RESULTS_DIR: Final = ROOT / "results"
MODELS_DIR: Final = ROOT / "models"

SOURCE_PATTERNS: Final = {
    "dxsum": Path("DIAGNOSTIC_SUMMARY") / "DXSUM_*.csv",
    "apoe": Path("APOE") / "APOERES_*.csv",
    "csf": Path("BIOMARKERS") / "UPENNBIOMK_MASTER_*.csv",
    "mri": Path("UCSFFSX7") / "All_Subjects_UCSFFSX7_*.csv",
    "roster": Path("ROSTER") / "ROSTER_*.csv",
}


def source_path(name: str) -> Path:
    """Return the newest matching raw-data CSV or fail with a useful message."""
    try:
        pattern = SOURCE_PATTERNS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown raw-data source: {name}") from exc

    matches = sorted((RAW_DIR / pattern.parent).glob(pattern.name))
    if not matches:
        raise FileNotFoundError(
            f"No CSV found for source '{name}' at {RAW_DIR / pattern}"
        )
    return matches[-1]


def read_source(name: str, **kwargs: object) -> pd.DataFrame:
    """Read one of the project raw-data CSVs."""
    kwargs.setdefault("low_memory", False)
    return pd.read_csv(source_path(name), **kwargs)


def normalize_rid(values: pd.Series) -> pd.Series:
    """Normalize participant roster IDs so CSV type inference cannot break joins."""
    return (
        values.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .replace("", pd.NA)
    )


def visit_codes(frame: pd.DataFrame) -> pd.Series:
    """Use VISCODE2 when available and fall back to VISCODE row by row."""
    if "VISCODE2" in frame:
        codes = frame["VISCODE2"].astype("string").str.strip()
        if "VISCODE" in frame:
            fallback = frame["VISCODE"].astype("string").str.strip()
            codes = codes.mask(codes.isna() | codes.eq(""), fallback)
    elif "VISCODE" in frame:
        codes = frame["VISCODE"].astype("string").str.strip()
    else:
        raise ValueError("Expected a VISCODE or VISCODE2 column")
    return codes.str.lower().replace("", pd.NA)


def diagnosis_classes(frame: pd.DataFrame) -> pd.Series:
    """Map available DXSUM diagnoses to CN, MCI, or DEMENTIA."""
    numeric = pd.to_numeric(frame.get("DIAGNOSIS"), errors="coerce")
    diagnosis = numeric.map({1: "CN", 2: "MCI", 3: "DEMENTIA"}).astype("string")

    for column, label in (
        ("DXNORM", "CN"),
        ("DXMCI", "MCI"),
        ("DXAD", "DEMENTIA"),
    ):
        if column in frame:
            affirmative = pd.to_numeric(frame[column], errors="coerce").eq(1)
            diagnosis = diagnosis.mask(diagnosis.isna() & affirmative, label)
    return diagnosis


def ensure_directories(*directories: Path) -> None:
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def require_columns(frame: pd.DataFrame, columns: set[str], source: str) -> None:
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(f"{source} is missing required columns: {sorted(missing)}")
