"""Training, evaluation, persistence, prediction, and explainability."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    precision_recall_curve,
    roc_curve,
    roc_auc_score,
)
from sklearn.calibration import calibration_curve
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


ROOT: Final = Path(__file__).resolve().parents[1]
RESULTS_DIR: Final = ROOT / "results"
MODELS_DIR: Final = ROOT / "models"
MODEL_PATH: Final = MODELS_DIR / "best_model.joblib"
CLINICAL_MODEL_PATH: Final = MODELS_DIR / "clinical_model.joblib"
CLINICAL_MODEL_METADATA_PATH: Final = (
    MODELS_DIR / "clinical_model_metadata.json"
)
MRI_IMAGE_MODEL_PATH: Final = MODELS_DIR / "mri_image_model.joblib"
COMBINED_MODEL_PATH: Final = MODELS_DIR / "combined_model.joblib"
RANDOM_STATE: Final = 42
CATEGORICAL_FEATURES: Final = {"PTGENDER", "APOE_GENOTYPE"}
CLINICAL_FEATURES: Final = [
    "ABETA",
    "TAU",
    "PTAU",
    "PTEDUCAT",
    "APOE_GENOTYPE",
    "PTGENDER",
]


def make_preprocessor(feature_names: list[str]) -> ColumnTransformer:
    categorical = [name for name in feature_names if name in CATEGORICAL_FEATURES]
    numeric = [name for name in feature_names if name not in categorical]
    transformers = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers, remainder="drop")


def model_estimators() -> dict[str, Any]:
    return {
        "DummyClassifier": DummyClassifier(strategy="most_frequent"),
        "LogisticRegression": LogisticRegression(
            C=1.0,
            solver="lbfgs",
            class_weight="balanced",
            max_iter=5000,
            random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "SVM": CalibratedClassifierCV(
            estimator=SVC(
                C=1.0,
                kernel="rbf",
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            cv=2,
            ensemble=False,
        ),
        "GradientBoosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def build_pipeline(
    feature_names: list[str],
    estimator_name: str,
    feature_group: str,
) -> Pipeline:
    steps: list[tuple[str, Any]] = [
        ("preprocessing", make_preprocessor(feature_names)),
    ]
    if feature_group in {"mri_only", "multimodal"}:
        steps.append(
            (
                "feature_selection",
                SelectKBest(
                    score_func=f_classif,
                    k=min(10, len(feature_names)),
                ),
            )
        )
    steps.append(("model", model_estimators()[estimator_name]))
    return Pipeline(steps)


def feature_groups(frame: pd.DataFrame) -> dict[str, list[str]]:
    clinical = [
        name
        for name in ("AGE", "PTGENDER", "PTEDUCAT")
        if name in frame
    ]
    csf = [name for name in ("ABETA", "TAU", "PTAU") if name in frame]
    apoe = [name for name in ("APOE_GENOTYPE",) if name in frame]
    mri = [
        name
        for name in frame.columns
        if re.match(r"^ST\d", name, re.IGNORECASE)
        and frame[name].notna().any()
    ]

    groups: dict[str, list[str]] = {}
    if clinical:
        groups["clinical_demographic"] = clinical
    if clinical and csf:
        groups["clinical_csf"] = clinical + csf
    if clinical and apoe:
        groups["clinical_apoe"] = clinical + apoe
    if mri:
        groups["mri_only"] = mri
    if clinical and (csf or apoe or mri):
        groups["multimodal"] = clinical + csf + apoe + mri
    return groups


def _metrics(y_true: pd.Series, predicted: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "roc_auc": (
            float(roc_auc_score(y_true, probability))
            if y_true.nunique() == 2
            else float("nan")
        ),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1_score": float(f1_score(y_true, predicted, zero_division=0)),
        "brier_score": float(brier_score_loss(y_true, probability)),
    }


def evaluate_models(
    data: pd.DataFrame,
    *,
    n_splits: int = 5,
    n_repeats: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run participant-level repeated CV and select the best experiment."""
    if "TARGET" not in data:
        raise ValueError("Training data is missing TARGET")
    y = pd.to_numeric(data["TARGET"], errors="coerce").astype(int)
    class_counts = y.value_counts()
    if len(class_counts) != 2:
        raise ValueError("Training requires both progression classes")
    feasible_splits = min(n_splits, int(class_counts.min()))
    if feasible_splits < 2:
        raise ValueError(
            "At least 2 participants from each class are required for cross-validation"
        )
    if n_repeats > 1 and feasible_splits >= 2:
        cv = RepeatedStratifiedKFold(
            n_splits=feasible_splits,
            n_repeats=n_repeats,
            random_state=RANDOM_STATE,
        )
    else:
        cv = StratifiedKFold(
            n_splits=feasible_splits,
            shuffle=True,
            random_state=RANDOM_STATE,
        )
    rows: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []

    for group_name, features in feature_groups(data).items():
        X = data[features]
        for estimator_name in model_estimators():
            for fold, (train_idx, test_idx) in enumerate(
                cv.split(X, y), start=1
            ):
                model = build_pipeline(features, estimator_name, group_name)
                model.fit(X.iloc[train_idx], y.iloc[train_idx])
                predicted = model.predict(X.iloc[test_idx])
                probability = model.predict_proba(X.iloc[test_idx])[:, 1]
                metrics = _metrics(y.iloc[test_idx], predicted, probability)
                rows.append(
                    {
                        "feature_group": group_name,
                        "model": estimator_name,
                        "fold": fold,
                        **metrics,
                    }
                )
                for position, row_index in enumerate(test_idx):
                    predictions.append(
                        {
                            "feature_group": group_name,
                            "model": estimator_name,
                            "fold": fold,
                            "RID": data.iloc[row_index]["RID"],
                            "actual": int(y.iloc[row_index]),
                            "predicted": int(predicted[position]),
                            "probability": float(probability[position]),
                        }
                    )

    fold_metrics = pd.DataFrame(rows)
    prediction_rows = pd.DataFrame(predictions)
    metric_columns = [
        "roc_auc",
        "accuracy",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
        "precision",
        "recall",
        "f1_score",
        "brier_score",
    ]
    summary = (
        fold_metrics.groupby(["feature_group", "model"])[metric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(column).strip("_") for column in summary.columns.to_flat_index()
    ]
    summary = summary.sort_values(
        ["roc_auc_mean", "balanced_accuracy_mean"],
        ascending=False,
        na_position="last",
    )
    best = summary.iloc[0]
    best_group = str(best["feature_group"])
    best_model = str(best["model"])
    best_features = feature_groups(data)[best_group]
    pipeline = build_pipeline(best_features, best_model, best_group)
    pipeline.fit(data[best_features], y)

    artifact = {
        "pipeline": pipeline,
        "feature_names": best_features,
        "feature_group": best_group,
        "model_name": best_model,
        "feature_schema": {
            feature: (
                "categorical"
                if feature in CATEGORICAL_FEATURES
                else "numeric"
            )
            for feature in best_features
        },
        "selection_criterion": "Highest mean ROC-AUC, then balanced accuracy",
        "validation": {
            "n_splits": feasible_splits,
            "n_repeats": n_repeats if isinstance(cv, RepeatedStratifiedKFold) else 1,
            "participant_count": len(data),
            "class_counts": class_counts.astype(int).to_dict(),
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metrics": summary.iloc[0].to_dict(),
    }
    return fold_metrics, prediction_rows, artifact


def save_results(
    fold_metrics: pd.DataFrame,
    prediction_rows: pd.DataFrame,
    artifact: dict[str, Any],
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    summary = (
        fold_metrics.groupby(["feature_group", "model"])
        .agg(
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            accuracy_mean=("accuracy", "mean"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            sensitivity_mean=("sensitivity", "mean"),
            specificity_mean=("specificity", "mean"),
            precision_mean=("precision", "mean"),
            recall_mean=("recall", "mean"),
            f1_score_mean=("f1_score", "mean"),
            brier_score_mean=("brier_score", "mean"),
        )
        .reset_index()
        .sort_values(["roc_auc_mean", "balanced_accuracy_mean"], ascending=False)
    )
    summary.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    fold_metrics.to_csv(RESULTS_DIR / "evaluation_folds.csv", index=False)
    prediction_rows.to_csv(RESULTS_DIR / "oof_predictions.csv", index=False)

    mean_predictions = (
        prediction_rows.groupby(["feature_group", "model", "RID"])
        .agg(actual=("actual", "first"), probability=("probability", "mean"))
        .reset_index()
    )
    mean_predictions["predicted"] = (mean_predictions["probability"] >= 0.5).astype(int)
    best_predictions = mean_predictions[
        (mean_predictions["feature_group"] == artifact["feature_group"])
        & (mean_predictions["model"] == artifact["model_name"])
    ]
    cm = confusion_matrix(
        best_predictions["actual"],
        best_predictions["predicted"],
        labels=[0, 1],
    )
    pd.DataFrame(
        cm,
        index=["0", "1"],
        columns=["predicted_0", "predicted_1"],
    ).rename_axis("actual").reset_index().to_csv(
        RESULTS_DIR / "confusion_matrix.csv",
        index=False,
    )

    fpr, tpr, thresholds = roc_curve(
        best_predictions["actual"],
        best_predictions["probability"],
    )
    pd.DataFrame(
        {"false_positive_rate": fpr, "true_positive_rate": tpr, "threshold": thresholds}
    ).to_csv(RESULTS_DIR / "roc_curve.csv", index=False)

    precision, recall, pr_thresholds = precision_recall_curve(
        best_predictions["actual"],
        best_predictions["probability"],
    )
    pd.DataFrame(
        {
            "precision": precision,
            "recall": recall,
            "threshold": np.append(pr_thresholds, np.nan),
        }
    ).to_csv(RESULTS_DIR / "precision_recall_curve.csv", index=False)

    if len(best_predictions) >= 2:
        calibration_probability, calibration_actual = calibration_curve(
            best_predictions["actual"],
            best_predictions["probability"],
            n_bins=min(5, len(best_predictions)),
            strategy="uniform",
        )
    else:
        calibration_probability = np.array([])
        calibration_actual = np.array([])
    pd.DataFrame(
        {
            "mean_predicted_probability": calibration_probability,
            "observed_fraction": calibration_actual,
        }
    ).to_csv(RESULTS_DIR / "calibration.csv", index=False)

    joblib.dump(artifact, MODEL_PATH)
    with (MODELS_DIR / "model_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                key: value
                for key, value in artifact.items()
                if key != "pipeline"
            },
            handle,
            indent=2,
            default=str,
        )


def train_and_save(data: pd.DataFrame) -> dict[str, Any]:
    fold_metrics, prediction_rows, artifact = evaluate_models(data)
    save_results(fold_metrics, prediction_rows, artifact)
    save_feature_importance(data, artifact)
    return artifact


def _clinical_input_constraints(data: pd.DataFrame) -> dict[str, dict[str, Any]]:
    constraints: dict[str, dict[str, Any]] = {}
    for feature in CLINICAL_FEATURES:
        if feature in {"PTGENDER", "APOE_GENOTYPE"}:
            constraints[feature] = {
                "type": "categorical",
                "options": sorted(data[feature].dropna().astype(str).unique()),
            }
        else:
            values = pd.to_numeric(data[feature], errors="coerce").dropna()
            constraints[feature] = {
                "type": "numeric",
                "min": float(values.min()),
                "max": float(values.max()),
            }
    constraints["ABETA"]["unit"] = "pg/mL"
    constraints["TAU"]["unit"] = "pg/mL"
    constraints["PTAU"]["unit"] = "pg/mL"
    constraints["PTEDUCAT"]["unit"] = "years"
    return constraints


def train_clinical_model(
    data: pd.DataFrame,
    *,
    n_splits: int = 5,
    n_repeats: int = 10,
) -> dict[str, Any]:
    """Train and save the exact six-feature clinical-values model."""
    missing = set(CLINICAL_FEATURES).difference(data.columns)
    if missing:
        raise ValueError(
            f"Clinical model data is missing features: {sorted(missing)}"
        )
    y = pd.to_numeric(data["TARGET"], errors="coerce").astype(int)
    class_counts = y.value_counts()
    if len(class_counts) != 2:
        raise ValueError("Clinical training requires both progression classes")
    feasible_splits = min(n_splits, int(class_counts.min()))
    if feasible_splits < 2:
        raise ValueError(
            "At least 2 participants from each class are required for cross-validation"
        )
    cv = RepeatedStratifiedKFold(
        n_splits=feasible_splits,
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
    )
    rows: list[dict[str, Any]] = []
    X = data[CLINICAL_FEATURES]
    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
        pipeline = build_pipeline(
            CLINICAL_FEATURES,
            "LogisticRegression",
            "clinical_values",
        )
        pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
        predicted = pipeline.predict(X.iloc[test_idx])
        probability = pipeline.predict_proba(X.iloc[test_idx])[:, 1]
        rows.append(
            {
                "feature_group": "clinical_values",
                "model": "LogisticRegression",
                "fold": fold,
                **_metrics(y.iloc[test_idx], predicted, probability),
            }
        )

    fold_metrics = pd.DataFrame(rows)
    metric_columns = [
        "roc_auc",
        "accuracy",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
        "precision",
        "recall",
        "f1_score",
        "brier_score",
    ]
    summary = (
        fold_metrics.groupby(["feature_group", "model"])[metric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(column).strip("_") for column in summary.columns.to_flat_index()
    ]
    best = summary.iloc[0]
    pipeline = build_pipeline(
        CLINICAL_FEATURES,
        "LogisticRegression",
        "clinical_values",
    )
    pipeline.fit(X, y)
    artifact = {
        "pipeline": pipeline,
        "feature_names": CLINICAL_FEATURES,
        "feature_group": "clinical_values",
        "model_name": "LogisticRegression",
        "input_type": "clinical_values",
        "feature_schema": {
            feature: (
                "categorical"
                if feature in CATEGORICAL_FEATURES
                else "numeric"
            )
            for feature in CLINICAL_FEATURES
        },
        "input_constraints": _clinical_input_constraints(data),
        "selection_criterion": "Highest mean ROC-AUC, then balanced accuracy",
        "validation": {
            "n_splits": feasible_splits,
            "n_repeats": n_repeats,
            "participant_count": len(data),
            "class_counts": class_counts.astype(int).to_dict(),
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metrics": best.to_dict(),
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, CLINICAL_MODEL_PATH)
    with CLINICAL_MODEL_METADATA_PATH.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                key: value
                for key, value in artifact.items()
                if key != "pipeline"
            },
            handle,
            indent=2,
            default=str,
        )

    comparison_path = RESULTS_DIR / "model_comparison.csv"
    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path)
        comparison = comparison[
            ~(
                (comparison["feature_group"] == "clinical_values")
                & (comparison["model"] == "LogisticRegression")
            )
        ]
        row = {
            "feature_group": "clinical_values",
            "model": "LogisticRegression",
            "roc_auc_mean": best["roc_auc_mean"],
            "roc_auc_std": best["roc_auc_std"],
            "accuracy_mean": best["accuracy_mean"],
            "balanced_accuracy_mean": best["balanced_accuracy_mean"],
            "sensitivity_mean": best["sensitivity_mean"],
            "specificity_mean": best["specificity_mean"],
            "precision_mean": best["precision_mean"],
            "recall_mean": best["recall_mean"],
            "f1_score_mean": best["f1_score_mean"],
            "brier_score_mean": best["brier_score_mean"],
        }
        pd.concat([comparison, pd.DataFrame([row])], ignore_index=True).to_csv(
            comparison_path,
            index=False,
        )
    return artifact


def load_model(path: Path = MODEL_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model found at {path}. Run the training pipeline first."
        )
    return joblib.load(path)


def validate_patient_input(
    artifact: dict[str, Any],
    values: dict[str, Any],
) -> pd.DataFrame:
    feature_names = artifact["feature_names"]
    unknown = set(values).difference(feature_names)
    if unknown:
        raise ValueError(f"Unsupported input features: {sorted(unknown)}")
    row: dict[str, Any] = {}
    for feature in feature_names:
        value = values.get(feature)
        if value is None or value == "":
            row[feature] = np.nan
        elif artifact["feature_schema"][feature] == "numeric":
            try:
                row[feature] = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{feature} must be numeric") from exc
        else:
            row[feature] = str(value)
        constraints = artifact.get("input_constraints", {}).get(feature)
        if constraints:
            if constraints["type"] == "numeric":
                numeric_value = float(row[feature])
                minimum = constraints.get("min")
                maximum = constraints.get("max")
                if minimum is not None and numeric_value < minimum:
                    raise ValueError(
                        f"{feature} must be at least {minimum}"
                    )
                if maximum is not None and numeric_value > maximum:
                    raise ValueError(
                        f"{feature} must be at most {maximum}"
                    )
            elif constraints["type"] == "categorical":
                options = constraints.get("options", [])
                if str(row[feature]) not in options:
                    raise ValueError(
                        f"{feature} must be one of: {', '.join(options)}"
                    )
    return pd.DataFrame([row], columns=feature_names)


def predict_from_artifact(
    artifact: dict[str, Any],
    values: dict[str, Any],
) -> dict[str, Any]:
    frame = validate_patient_input(artifact, values)
    pipeline = artifact["pipeline"]
    prediction = int(pipeline.predict(frame)[0])
    probabilities = pipeline.predict_proba(frame)[0]
    classes = list(pipeline.classes_)
    class_probability = {
        int(label): float(probability)
        for label, probability in zip(classes, probabilities)
    }
    return {
        "prediction": prediction,
        "probability_progression": class_probability.get(1, float("nan")),
        "probability_non_progression": class_probability.get(0, float("nan")),
        "model_name": artifact["model_name"],
        "feature_group": artifact["feature_group"],
    }


def explain_prediction(
    artifact: dict[str, Any],
    values: dict[str, Any],
) -> list[dict[str, float | str]]:
    """Return logistic-regression coefficient contributions where supported."""
    if artifact["model_name"] != "LogisticRegression":
        return []
    frame = validate_patient_input(artifact, values)
    pipeline = artifact["pipeline"]
    transformed = pipeline.named_steps["preprocessing"].transform(frame)
    feature_names = pipeline.named_steps["preprocessing"].get_feature_names_out()
    if "feature_selection" in pipeline.named_steps:
        selector = pipeline.named_steps["feature_selection"]
        mask = selector.get_support()
        feature_names = feature_names[mask]
        transformed = transformed[:, mask]
    coefficients = pipeline.named_steps["model"].coef_[0]
    contributions = np.asarray(transformed).ravel() * coefficients
    order = np.argsort(np.abs(contributions))[::-1][:5]
    return [
        {
            "feature": str(feature_names[index]),
            "contribution": float(contributions[index]),
        }
        for index in order
    ]


def save_feature_importance(
    data: pd.DataFrame,
    artifact: dict[str, Any],
) -> None:
    """Save coefficient/tree importance and held-out permutation importance."""
    features = artifact["feature_names"]
    pipeline = artifact["pipeline"]
    X = data[features]
    y = pd.to_numeric(data["TARGET"], errors="coerce").astype(int)
    rows: list[dict[str, Any]] = []

    model = pipeline.named_steps["model"]
    transformed_names = pipeline.named_steps["preprocessing"].get_feature_names_out()
    if "feature_selection" in pipeline.named_steps:
        transformed_names = transformed_names[
            pipeline.named_steps["feature_selection"].get_support()
        ]
    if hasattr(model, "coef_"):
        for name, value in zip(transformed_names, model.coef_[0]):
            rows.append({"feature": name, "importance": float(value), "method": "coefficient"})
    elif hasattr(model, "feature_importances_"):
        for name, value in zip(transformed_names, model.feature_importances_):
            rows.append({"feature": name, "importance": float(value), "method": "tree"})

    class_counts = y.value_counts()
    feasible_splits = min(5, int(class_counts.min()))
    if feasible_splits < 2:
        return
    cv = RepeatedStratifiedKFold(
        n_splits=feasible_splits,
        n_repeats=10,
        random_state=RANDOM_STATE,
    )
    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
        fold_pipeline = build_pipeline(
            features,
            artifact["model_name"],
            artifact["feature_group"],
        )
        fold_pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
        result = permutation_importance(
            fold_pipeline,
            X.iloc[test_idx],
            y.iloc[test_idx],
            scoring="roc_auc",
            n_repeats=5,
            random_state=RANDOM_STATE + fold,
            n_jobs=1,
        )
        for feature, importance in zip(features, result.importances_mean):
            rows.append(
                {
                    "feature": feature,
                    "importance": float(importance),
                    "method": "permutation",
                    "fold": fold,
                }
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "feature_importance.csv", index=False)
