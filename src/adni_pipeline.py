"""ADNI data loading, cohort construction, and feature extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import pyreadr
import re


ROOT: Final = Path(__file__).resolve().parents[1]
RAW_DIR: Final = ROOT / "data" / "raw"
PROCESSED_DIR: Final = ROOT / "data" / "processed"
MCI_DIR: Final = PROCESSED_DIR / "mci_progression"
PREMERGED_PATH: Final = (
    RAW_DIR / "FINAL_MULTIMODAL" / "ADNI_multimodal_ML_ready.csv"
)
DEMOGRAPHICS_PATH: Final = (
    RAW_DIR / "ADNIMERGE" / "ADNIMERGE2" / "data" / "PTDEMOG.rda"
)
MODEL_DATA_PATH: Final = MCI_DIR / "MCI_24month_modeling_dataset_v1.csv"
COHORT_PATH: Final = MCI_DIR / "mci_24month_candidate_cohort.csv"

SOURCE_PATTERNS: Final = {
    "dxsum": Path("DIAGNOSTIC_SUMMARY") / "DXSUM_*.csv",
    "apoe": Path("APOE") / "APOERES_*.csv",
    "csf": Path("BIOMARKERS") / "UPENNBIOMK_MASTER_*.csv",
    "mri": Path("UCSFFSX7") / "All_Subjects_UCSFFSX7_*.csv",
    "roster": Path("ROSTER") / "ROSTER_*.csv",
}

CLINICAL_FEATURES: Final = ["AGE", "PTGENDER", "PTEDUCAT"]
CSF_FEATURES: Final = ["ABETA", "TAU", "PTAU"]
APOE_FEATURES: Final = ["APOE_GENOTYPE"]
TARGET_COLUMN: Final = "TARGET"
IDENTIFIER_COLUMNS: Final = ["RID", "INDEX_VISIT"]


def source_path(name: str) -> Path:
    """Return the newest matching ADNI source CSV."""
    try:
        pattern = SOURCE_PATTERNS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown ADNI source: {name}") from exc

    matches = sorted((RAW_DIR / pattern.parent).glob(pattern.name))
    if not matches:
        raise FileNotFoundError(
            f"No CSV found for source '{name}' at {RAW_DIR / pattern}"
        )
    return matches[-1]


def read_source(name: str) -> pd.DataFrame:
    return pd.read_csv(source_path(name), low_memory=False)


def normalize_rid(values: pd.Series) -> pd.Series:
    return (
        values.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .replace("", pd.NA)
    )


def visit_codes(frame: pd.DataFrame) -> pd.Series:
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


def normalize_diagnosis(frame: pd.DataFrame) -> pd.Series:
    """Normalize DXSUM diagnosis fields to CN, MCI, or DEMENTIA."""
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

    if "DIAGNOSIS_LABEL" in frame:
        labels = frame["DIAGNOSIS_LABEL"].astype("string").str.strip().str.upper()
        labels = labels.replace(
            {
                "DEMENTIA": "DEMENTIA",
                "AD": "DEMENTIA",
                "ALZHEIMER'S": "DEMENTIA",
                "MCI": "MCI",
                "CN": "CN",
                "NORMAL": "CN",
            }
        )
        diagnosis = diagnosis.fillna(labels)
    return diagnosis


def _prepare_visit_key(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if "RID" not in result:
        raise ValueError("ADNI source is missing RID")
    result["RID"] = normalize_rid(result["RID"])
    result["VISCODE"] = visit_codes(result)
    return result


def _deduplicate_visit_rows(
    frame: pd.DataFrame,
    *,
    prefer_median_csf: bool = False,
) -> pd.DataFrame:
    """Keep one deterministic record per participant and visit."""
    result = frame.copy()
    if "update_stamp" in result:
        result["_UPDATE_ORDER"] = pd.to_datetime(
            result["update_stamp"], errors="coerce"
        )
    else:
        result["_UPDATE_ORDER"] = pd.NaT

    if prefer_median_csf and "BATCH" in result:
        result["_BATCH_PRIORITY"] = (
            result["BATCH"].astype("string").str.upper().eq("MEDIAN")
        )
        result = result.sort_values(
            ["_BATCH_PRIORITY", "_UPDATE_ORDER"],
            na_position="first",
        )
    else:
        result = result.sort_values("_UPDATE_ORDER", na_position="first")

    result = result.drop_duplicates(["RID", "VISCODE"], keep="last")
    return result.drop(columns=["_UPDATE_ORDER", "_BATCH_PRIORITY"], errors="ignore")


def load_premerged_dataset(path: Path | None = None) -> pd.DataFrame:
    """Load the existing premerged ADNI file when available."""
    candidate = path or PREMERGED_PATH
    if not candidate.exists():
        raise FileNotFoundError(
            f"Missing ADNI dataset: {candidate}. "
            "Place the premerged ADNI file there or provide the raw ADNI CSVs."
        )
    frame = pd.read_csv(candidate, low_memory=False)
    return _prepare_visit_key(frame)


def load_raw_adni() -> pd.DataFrame:
    """Merge the existing raw ADNI source tables by participant and visit."""
    dxsum = _deduplicate_visit_rows(_prepare_visit_key(read_source("dxsum")))
    dxsum["DIAGNOSIS_LABEL"] = normalize_diagnosis(dxsum)
    if "DIAGNOSIS_LABEL" not in dxsum:
        raise ValueError("DXSUM data contains no diagnosis fields")

    base_columns = [
        "RID",
        "VISCODE",
        "DIAGNOSIS_LABEL",
    ]
    optional = [
        "VISDATE",
        "EXAMDATE",
        "EXAM_DATE",
        "PTDOBYY",
        "AGE",
        "PTAGE",
        "PTGENDER",
        "PTEDUCAT",
    ]
    base_columns += [c for c in optional if c in dxsum]
    merged = dxsum[base_columns].copy()

    demographic_sources: list[tuple[str, pd.DataFrame]] = []
    try:
        roster = read_source("roster")
        if "VISCODE" in roster or "VISCODE2" in roster:
            demographic_sources.append(
                ("visit", _prepare_visit_key(roster))
            )
    except (FileNotFoundError, ValueError):
        pass
    if DEMOGRAPHICS_PATH.exists():
        demographics = pyreadr.read_r(str(DEMOGRAPHICS_PATH))
        if "PTDEMOG" not in demographics:
            raise ValueError(
                f"{DEMOGRAPHICS_PATH} does not contain the PTDEMOG table"
            )
        pt_demog = _prepare_visit_key(demographics["PTDEMOG"])
        pt_demog["_VISDATE_ORDER"] = pd.to_datetime(
            pt_demog["VISDATE"], errors="coerce"
        )
        pt_demog["_UPDATE_ORDER"] = pd.to_datetime(
            pt_demog["update_stamp"], errors="coerce"
        )
        pt_demog = (
            pt_demog.sort_values(
                ["RID", "_VISDATE_ORDER", "_UPDATE_ORDER"],
                na_position="last",
            )
            .drop_duplicates("RID", keep="first")
            .drop(columns=["_VISDATE_ORDER", "_UPDATE_ORDER"], errors="ignore")
        )
        demographic_sources.append(("participant", pt_demog))

    demographic_cols = [
        c
        for c in [
            "VISDATE",
            "EXAMDATE",
            "EXAM_DATE",
            "PTDOBYY",
            "AGE",
            "PTAGE",
            "PTGENDER",
            "PTEDUCAT",
        ]
    ]
    for merge_type, source in demographic_sources:
        available = [c for c in demographic_cols if c in source]
        if available:
            if merge_type == "participant":
                merged = merged.merge(
                    source[["RID", *available]],
                    on="RID",
                    how="left",
                    suffixes=("", "_DEMOGRAPHICS"),
                    validate="many_to_one",
                )
            else:
                merged = merged.merge(
                    source[["RID", "VISCODE", *available]],
                    on=["RID", "VISCODE"],
                    how="left",
                    suffixes=("", "_DEMOGRAPHICS"),
                    validate="one_to_one",
                )

    for source_name in ("apoe", "csf", "mri"):
        try:
            source = _prepare_visit_key(read_source(source_name))
        except FileNotFoundError:
            continue
        source = _deduplicate_visit_rows(
            source,
            prefer_median_csf=source_name == "csf",
        )
        if source_name == "apoe" and "GENOTYPE" in source:
            source["APOE_GENOTYPE"] = source["GENOTYPE"]
        available = [
            c
            for c in source.columns
            if c not in {"RID", "VISCODE"}
            and (
                source_name == "mri"
                and re.match(r"^ST\d", c, re.IGNORECASE)
                or source_name == "csf"
                and c in CSF_FEATURES
                or source_name == "apoe"
                and c in APOE_FEATURES
            )
        ]
        if not available:
            raise ValueError(f"{source_name} source contains no expected feature columns")
        if source_name == "apoe":
            source = source.drop_duplicates("RID", keep="last")
            merged = merged.merge(
                source[["RID", *available]],
                on="RID",
                how="left",
                validate="many_to_one",
            )
        else:
            merged = merged.merge(
                source[["RID", "VISCODE", *available]],
                on=["RID", "VISCODE"],
                how="left",
                validate="one_to_one",
            )

    return merged


def load_adni_dataset(path: Path | None = None) -> pd.DataFrame:
    """Load a premerged file if supplied; otherwise merge raw ADNI sources."""
    if path is not None:
        return load_premerged_dataset(path)
    if PREMERGED_PATH.exists():
        return load_premerged_dataset(PREMERGED_PATH)
    return load_raw_adni()


def visit_month(frame: pd.DataFrame) -> pd.Series:
    """Convert available visit dates/codes to elapsed months."""
    if "MONTH" in frame:
        return pd.to_numeric(frame["MONTH"], errors="coerce")

    codes = visit_codes(frame)
    month_map = {
        "bl": 0,
        "v00": 0,
        "m12": 12,
        "m24": 24,
        "m36": 36,
        "m48": 48,
        "m60": 60,
    }
    months = codes.map(month_map)
    parsed = codes.str.extract(r"(?:m|month)?(\d+)", expand=False)
    parsed_months = pd.to_numeric(parsed, errors="coerce")
    months = months.fillna(parsed_months)
    return months


def build_mci_cohort(frame: pd.DataFrame) -> pd.DataFrame:
    """Construct the existing fixed-horizon MCI progression cohort."""
    required = {"RID", "VISCODE", "DIAGNOSIS_LABEL"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"ADNI data missing required columns: {sorted(missing)}")

    data = frame.copy()
    data["RID"] = normalize_rid(data["RID"])
    data["VISCODE"] = visit_codes(data)
    data["MONTH"] = visit_month(data)
    data["DIAGNOSIS_LABEL"] = (
        data["DIAGNOSIS_LABEL"].astype("string").str.strip().str.upper()
    )
    data["DIAGNOSIS_LABEL"] = data["DIAGNOSIS_LABEL"].replace(
        {"AD": "DEMENTIA", "ALZHEIMER'S": "DEMENTIA"}
    )
    data = data.dropna(subset=["RID", "VISCODE", "MONTH", "DIAGNOSIS_LABEL"])
    data = data.sort_values(["RID", "MONTH", "VISCODE"])

    records: list[dict[str, object]] = []
    for rid, group in data.groupby("RID", sort=False):
        mci_rows = group[group["DIAGNOSIS_LABEL"] == "MCI"]
        if mci_rows.empty:
            continue
        index_row = mci_rows.iloc[0]
        later = group[group["MONTH"] > index_row["MONTH"]]
        later_dementia = later[later["DIAGNOSIS_LABEL"] == "DEMENTIA"]

        if not later_dementia.empty:
            first_dementia = later_dementia.iloc[0]
            followup = first_dementia["MONTH"] - index_row["MONTH"]
            if followup <= 24:
                target = 1
            else:
                continue
        else:
            followup = later["MONTH"].max() - index_row["MONTH"] if not later.empty else 0
            if followup < 24:
                continue
            target = 0

        records.append(
            {
                "RID": rid,
                "INDEX_VISIT": index_row["VISCODE"],
                "INDEX_MONTH": int(index_row["MONTH"]),
                "FOLLOWUP_MONTHS": int(followup),
                "TARGET": target,
            }
        )

    cohort = pd.DataFrame.from_records(records)
    if cohort.empty:
        raise ValueError("No eligible MCI participants were found")
    if cohort["RID"].duplicated().any():
        raise ValueError("Cohort contains duplicate participant IDs")
    return cohort


def _derive_age(frame: pd.DataFrame) -> pd.Series:
    for name in ("AGE", "PTAGE", "AGE_AT_VISIT", "AGE_AT_SCAN"):
        if name in frame:
            age = pd.to_numeric(frame[name], errors="coerce")
            if age.notna().any():
                return age

    if "PTDOBYY" not in frame:
        return pd.Series(np.nan, index=frame.index)
    date_column = next(
        (
            column
            for column in ("VISDATE", "EXAMDATE", "EXAM_DATE", "VISIT_DATE")
            if column in frame
        ),
        None,
    )
    if date_column is None:
        return pd.Series(np.nan, index=frame.index)
    visit_year = pd.to_datetime(frame[date_column], errors="coerce").dt.year
    birth_year = pd.to_numeric(frame["PTDOBYY"], errors="coerce")
    if birth_year.notna().sum() == 0:
        birth_year = pd.to_datetime(frame["PTDOBYY"], errors="coerce").dt.year
    return visit_year - birth_year


def feature_inventory(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Identify available model features without using future information."""
    features: dict[str, list[str]] = {
        "clinical_demographic": [],
        "clinical_csf": [],
        "clinical_apoe": [],
        "mri_only": [],
        "multimodal": [],
    }
    clinical = [
        name
        for name in ("AGE", "PTAGE", "AGE_AT_VISIT", "AGE_AT_SCAN")
        if name in frame
    ]
    if "PTDOBYY" in frame:
        clinical = ["AGE"] + clinical
    clinical += [name for name in ("PTGENDER", "PTEDUCAT") if name in frame]
    clinical = list(dict.fromkeys(clinical))
    csf = [name for name in CSF_FEATURES if name in frame]
    apoe = [name for name in APOE_FEATURES if name in frame]
    mri = [
        name
        for name in frame.columns
        if re.match(r"^ST\d", name, re.IGNORECASE)
        and frame[name].notna().any()
    ]

    features["clinical_demographic"] = clinical
    features["clinical_csf"] = clinical + csf
    features["clinical_apoe"] = clinical + apoe
    features["mri_only"] = mri
    features["multimodal"] = clinical + csf + apoe + mri
    return features


def extract_features(frame: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    """Extract baseline features for each eligible participant."""
    data = frame.copy()
    data["RID"] = normalize_rid(data["RID"])
    data["VISCODE"] = visit_codes(data)
    data["MONTH"] = visit_month(data)
    data["DIAGNOSIS_LABEL"] = (
        data["DIAGNOSIS_LABEL"].astype("string").str.strip().str.upper()
    )
    data["AGE"] = _derive_age(data)

    baseline = cohort.merge(
        data,
        left_on=["RID", "INDEX_VISIT"],
        right_on=["RID", "VISCODE"],
        how="left",
        validate="one_to_one",
    )
    if baseline["VISCODE"].isna().any():
        raise ValueError("Cohort contains a participant without a baseline row")

    inventory = feature_inventory(baseline)
    feature_columns = list(
        dict.fromkeys(
            [
                feature
                for group in inventory.values()
                for feature in group
            ]
        )
    )
    if not feature_columns:
        raise ValueError("No supported model features are available")

    for feature in feature_columns:
        if feature not in {"PTGENDER", "APOE_GENOTYPE"}:
            baseline[feature] = pd.to_numeric(baseline[feature], errors="coerce")

    columns = ["RID", "INDEX_VISIT", TARGET_COLUMN, *feature_columns]
    result = baseline[columns].copy()
    result[TARGET_COLUMN] = pd.to_numeric(result[TARGET_COLUMN], errors="coerce")
    return result


def clean_model_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the model-ready table and remove unusable rows."""
    required = {"RID", "INDEX_VISIT", TARGET_COLUMN}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Model data missing columns: {sorted(missing)}")
    result = frame.copy()
    result["RID"] = normalize_rid(result["RID"])
    result[TARGET_COLUMN] = pd.to_numeric(result[TARGET_COLUMN], errors="coerce")
    result = result.dropna(subset=["RID", TARGET_COLUMN])
    result = result[result[TARGET_COLUMN].isin([0, 1])]
    result = result.drop_duplicates("RID", keep="first")

    feature_columns = [
        c for c in result.columns if c not in {"RID", "INDEX_VISIT", TARGET_COLUMN}
    ]
    result = result.dropna(subset=feature_columns, how="all")
    if result.empty:
        raise ValueError("No participants remain after cleaning")
    if set(result[TARGET_COLUMN].unique()) != {0, 1}:
        raise ValueError("Target must contain both progression classes")
    return result


def prepare_data(path: Path | None = None) -> pd.DataFrame:
    """Run the complete data pipeline and save model-ready data."""
    source = load_adni_dataset(path)
    cohort = build_mci_cohort(source)
    model_data = clean_model_data(extract_features(source, cohort))
    MCI_DIR.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(COHORT_PATH, index=False)
    model_data.to_csv(MODEL_DATA_PATH, index=False)
    return model_data


def audit_sources() -> list[str]:
    """Return expected source paths that are missing."""
    if PREMERGED_PATH.exists():
        return []
    missing: list[str] = []
    for pattern in SOURCE_PATTERNS.values():
        matches = sorted((RAW_DIR / pattern.parent).glob(pattern.name))
        if not matches:
            missing.append(str(RAW_DIR / pattern))
    if not DEMOGRAPHICS_PATH.exists():
        missing.append(str(DEMOGRAPHICS_PATH))
    return missing
