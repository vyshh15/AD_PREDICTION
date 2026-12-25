from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = (
    ROOT / "data/processed/mci_progression/"
    "MCI_24month_modeling_dataset_v1.csv"
)
OUTPUT_DIR = ROOT / "results/baseline_models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

df = pd.read_csv(DATA_PATH)
y = df["TARGET"].astype(int)

clinical_numeric = ["ABETA", "TAU", "PTAU", "PTEDUCAT"]
clinical_categorical = ["APOE_GENOTYPE", "PTGENDER"]
clinical_features = clinical_numeric + clinical_categorical
mri_features = [c for c in df.columns if c.startswith("ST")]

assert len(df) == 40
assert len(mri_features) == 321
assert y.value_counts().to_dict() == {0: 21, 1: 19}

# Clinical preprocessing
clinical_preprocessor = ColumnTransformer([
    (
        "numeric",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]),
        clinical_numeric,
    ),
    (
        "categorical",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]),
        clinical_categorical,
    ),
])

# MRI preprocessing and selection.
# SelectKBest is fitted separately inside every training fold.
def make_model(k=None):
    if k is None:
        features = clinical_preprocessor
    else:
        combined_features = FeatureUnion([
            (
                "clinical",
                clinical_preprocessor,
            ),
            (
                "selected_mri",
                Pipeline([
                    ("select_columns", ColumnTransformer([
                        ("mri", "passthrough", mri_features),
                    ])),
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("selection", SelectKBest(
                        score_func=f_classif,
                        k=k,
                    )),
                ]),
            ),
        ])
        features = combined_features

    return Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(
            alpha=100,
            l1_ratio=0.0,
            solver="lbfgs",
            class_weight="balanced",
            max_iter=5000,
            random_state=RANDOM_STATE,
        )),
    ])


experiments = {
    "Clinical_only": None,
    "Clinical_plus_top10_MRI": 10,
    "Clinical_plus_top25_MRI": 25,
    "Clinical_plus_top50_MRI": 50,
}

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=10,
    random_state=RANDOM_STATE,
)

results = []

print("=" * 70)
print("LEAKAGE-SAFE MRI FEATURE SELECTION")
print("=" * 70)
print("scikit-learn:", sklearn.__version__)
print("Participants:", len(df))
print("Available MRI features:", len(mri_features))
print("Clinical features:", len(clinical_features))
print("CV: 5 folds x 10 repeats")

for model_name, k in experiments.items():
    print(f"\nRunning {model_name}...")

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(df, y), start=1
    ):
        X_train = df.iloc[train_idx]
        X_test = df.iloc[test_idx]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        model = make_model(k)

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        results.append({
            "model": model_name,
            "fold": fold,
            "selected_mri_features": 0 if k is None else k,
            "accuracy": accuracy_score(y_test, predictions),
            "balanced_accuracy": balanced_accuracy_score(
                y_test, predictions
            ),
            "roc_auc": roc_auc_score(y_test, probabilities),
        })

    print("Completed:", model_name)

fold_df = pd.DataFrame(results)

summary = (
    fold_df.groupby("model")
    .agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_std=("balanced_accuracy", "std"),
        roc_auc_mean=("roc_auc", "mean"),
        roc_auc_std=("roc_auc", "std"),
    )
    .reset_index()
)

fold_df.to_csv(
    OUTPUT_DIR / "mri_feature_selection_fold_metrics.csv",
    index=False,
)

summary.to_csv(
    OUTPUT_DIR / "mri_feature_selection_summary.csv",
    index=False,
)

print("\n" + "=" * 70)
print("FEATURE SELECTION RESULTS")
print("=" * 70)
print(summary.to_string(index=False))

print("\nSaved:")
print(OUTPUT_DIR / "mri_feature_selection_fold_metrics.csv")
print(OUTPUT_DIR / "mri_feature_selection_summary.csv")
