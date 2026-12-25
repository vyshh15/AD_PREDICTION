from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT
    / "data/processed/mci_progression/"
    / "MCI_24month_modeling_dataset_v1.csv"
)

OUTPUT_DIR = ROOT / "results/baseline_models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

print("=" * 70)
print("ADNI MCI 24-MONTH PROGRESSION: BASELINE MODELLING")
print("=" * 70)
print("scikit-learn:", sklearn.__version__)

df = pd.read_csv(DATA_PATH)

# ---------------------------------------------------------
# 1. Validate dataset
# ---------------------------------------------------------

assert "TARGET" in df.columns
assert "RID" in df.columns

df["TARGET"] = pd.to_numeric(df["TARGET"], errors="raise").astype(int)

assert set(df["TARGET"].unique()) == {0, 1}
assert df["RID"].is_unique, "Expected one row per participant."

y = df["TARGET"]
participant_ids = df["RID"]

# ---------------------------------------------------------
# 2. Define predictors
# ---------------------------------------------------------

mri_features = [
    col for col in df.columns
    if col.startswith("ST")
]

clinical_numeric = [
    "ABETA",
    "TAU",
    "PTAU",
    "PTEDUCAT",
]

clinical_categorical = [
    "APOE_GENOTYPE",
    "PTGENDER",
]

clinical_features = clinical_numeric + clinical_categorical

multimodal_features = clinical_features + mri_features

for col in clinical_numeric:
    assert col in df.columns, f"Missing column: {col}"

for col in clinical_categorical:
    assert col in df.columns, f"Missing column: {col}"

assert len(mri_features) == 321, (
    f"Expected 321 MRI features, found {len(mri_features)}"
)

assert len(multimodal_features) == 327

print("\nDataset shape:", df.shape)
print("Participants:", len(df))
print("\nTarget distribution:")
print(y.value_counts().sort_index())

print("\nClinical predictors:", len(clinical_features))
print("MRI predictors:", len(mri_features))
print("Multimodal predictors:", len(multimodal_features))

# ---------------------------------------------------------
# 3. Preprocessing
# ---------------------------------------------------------

def make_preprocessor(feature_names):
    numeric = [
        c for c in feature_names
        if c not in clinical_categorical
    ]

    categorical = [
        c for c in feature_names
        if c in clinical_categorical
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical),
    ])

# ---------------------------------------------------------
# 4. Models
# ---------------------------------------------------------

def make_logistic_pipeline(features):
    return Pipeline([
        ("preprocessing", make_preprocessor(features)),
        ("model", LogisticRegression(
            alpha=100,
            l1_ratio=0.0,
            solver="lbfgs",
            class_weight="balanced",
            max_iter=5000,
            random_state=RANDOM_STATE,
        )),
    ])


# ---------------------------------------------------------
# 5. Repeated stratified cross-validation
# ---------------------------------------------------------

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=10,
    random_state=RANDOM_STATE,
)

experiments = {
    "Dummy_baseline": None,
    "Clinical_demographic_LR": clinical_features,
    "Multimodal_LR": multimodal_features,
}

fold_results = []
prediction_results = []

print("\nStarting 5-fold × 10-repeat cross-validation...")
print("Total participant-level test predictions per model: 400")

for model_name, features in experiments.items():

    print(f"\nRunning: {model_name}")

    for fold_number, (train_idx, test_idx) in enumerate(
        cv.split(df, y),
        start=1
    ):

        X_train = df.iloc[train_idx]
        X_test = df.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        if model_name == "Dummy_baseline":
            model = DummyClassifier(strategy="most_frequent")
            model.fit(X_train[["RID"]], y_train)

            predictions = model.predict(X_test[["RID"]])
            probabilities = model.predict_proba(
                X_test[["RID"]]
            )[:, 1]

        else:
            model = make_logistic_pipeline(features)
            model.fit(X_train[features], y_train)

            predictions = model.predict(X_test[features])
            probabilities = model.predict_proba(
                X_test[features]
            )[:, 1]

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        ).ravel()

        sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
        specificity = tn / (tn + fp) if (tn + fp) else np.nan

        auc = roc_auc_score(y_test, probabilities)

        fold_results.append({
            "model": model_name,
            "fold": fold_number,
            "accuracy": accuracy_score(y_test, predictions),
            "balanced_accuracy": balanced_accuracy_score(
                y_test, predictions
            ),
            "roc_auc": auc,
            "sensitivity": sensitivity,
            "specificity": specificity,
        })

        for i, row_index in enumerate(test_idx):
            prediction_results.append({
                "model": model_name,
                "fold": fold_number,
                "RID": participant_ids.iloc[row_index],
                "actual": y.iloc[row_index],
                "predicted": predictions[i],
                "probability_class_1": probabilities[i],
            })

    print("Completed:", model_name)

# ---------------------------------------------------------
# 6. Save results
# ---------------------------------------------------------

fold_df = pd.DataFrame(fold_results)
predictions_df = pd.DataFrame(prediction_results)

summary_df = (
    fold_df.groupby("model")
    .agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_std=("balanced_accuracy", "std"),
        roc_auc_mean=("roc_auc", "mean"),
        roc_auc_std=("roc_auc", "std"),
        sensitivity_mean=("sensitivity", "mean"),
        specificity_mean=("specificity", "mean"),
    )
    .reset_index()
)

fold_df.to_csv(
    OUTPUT_DIR / "baseline_fold_metrics.csv",
    index=False
)

predictions_df.to_csv(
    OUTPUT_DIR / "baseline_predictions.csv",
    index=False
)

summary_df.to_csv(
    OUTPUT_DIR / "baseline_model_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("BASELINE MODELLING COMPLETE")
print("=" * 70)

print("\nSummary:")
print(summary_df.to_string(index=False))

print("\nSaved files:")
for path in sorted(OUTPUT_DIR.glob("baseline_*.csv")):
    print(path.relative_to(ROOT))
