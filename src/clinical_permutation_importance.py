from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/mci_progression/MCI_24month_modeling_dataset_v1.csv"
OUT = ROOT / "results/baseline_models"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)

numeric = ["ABETA", "TAU", "PTAU", "PTEDUCAT"]
categorical = ["APOE_GENOTYPE", "PTGENDER"]
features = numeric + categorical

X = df[features]
y = df["TARGET"].astype(int)

preprocessor = ColumnTransformer([
    ("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), numeric),
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]), categorical),
])

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=10,
    random_state=42,
)

fold_importances = []

print("=" * 70)
print("CLINICAL FEATURE PERMUTATION IMPORTANCE")
print("=" * 70)

for fold, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", LogisticRegression(
            alpha=100,
            l1_ratio=0.0,
            solver="lbfgs",
            class_weight="balanced",
            max_iter=5000,
            random_state=42,
        )),
    ])

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    model.fit(X_train, y_train)

    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=42 + fold,
        n_jobs=1,
    )

    for i, feature in enumerate(features):
        fold_importances.append({
            "fold": fold,
            "feature": feature,
            "importance_mean": result.importances_mean[i],
            "importance_std": result.importances_std[i],
        })

    if fold % 10 == 0:
        print(f"Completed {fold}/50 folds")

raw = pd.DataFrame(fold_importances)

summary = raw.groupby("feature").agg(
    importance_mean=("importance_mean", "mean"),
    importance_std_across_folds=("importance_mean", "std"),
    positive_fold_count=("importance_mean", lambda x: int((x > 0).sum())),
    negative_fold_count=("importance_mean", lambda x: int((x < 0).sum())),
).reset_index()

summary = summary.sort_values(
    "importance_mean",
    ascending=False
)

raw.to_csv(
    OUT / "clinical_permutation_importance_by_fold.csv",
    index=False
)

summary.to_csv(
    OUT / "clinical_permutation_importance_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("FEATURE IMPORTANCE SUMMARY")
print("=" * 70)
print(summary.to_string(index=False))

print("\nSaved permutation importance results in:", OUT)
