from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
)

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

models = {
    "Clinical_Logistic_Regression": LogisticRegression(
        alpha=100,
        l1_ratio=0.0,
        solver="lbfgs",
        class_weight="balanced",
        max_iter=5000,
        random_state=42,
    ),

    "Clinical_Random_Forest": RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    ),

    "Clinical_SVM": SVC(
        kernel="rbf",
        C=1.0,
        class_weight="balanced",
        decision_function_shape="ovr",
    ),
}

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=10,
    random_state=42,
)

results = []

print("=" * 70)
print("CLINICAL-ONLY MODEL COMPARISON")
print("=" * 70)
print("Participants:", len(df))
print("Predictors:", len(features))
print("CV: 5 folds x 10 repeats")

for name, estimator in models.items():
    print("\nRunning:", name)

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, y), start=1
    ):
        model = Pipeline([
            ("preprocessing", preprocessor),
            ("classifier", estimator),
        ])

        model.fit(X.iloc[train_idx], y.iloc[train_idx])

        predictions = model.predict(X.iloc[test_idx])

        classifier = model.named_steps["classifier"]

        if hasattr(classifier, "predict_proba"):
            scores = model.predict_proba(X.iloc[test_idx])[:, 1]
        else:
            scores = model.decision_function(X.iloc[test_idx])

        tn, fp, fn, tp = confusion_matrix(
            y.iloc[test_idx],
            predictions,
            labels=[0, 1],
        ).ravel()

        results.append({
            "model": name,
            "fold": fold,
            "accuracy": accuracy_score(y.iloc[test_idx], predictions),
            "balanced_accuracy": balanced_accuracy_score(
                y.iloc[test_idx], predictions
            ),
            "roc_auc": roc_auc_score(y.iloc[test_idx], scores),
            "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
            "specificity": tn / (tn + fp) if tn + fp else np.nan,
        })

    print("Completed:", name)

fold_df = pd.DataFrame(results)

summary = fold_df.groupby("model").agg(
    accuracy_mean=("accuracy", "mean"),
    accuracy_std=("accuracy", "std"),
    balanced_accuracy_mean=("balanced_accuracy", "mean"),
    balanced_accuracy_std=("balanced_accuracy", "std"),
    roc_auc_mean=("roc_auc", "mean"),
    roc_auc_std=("roc_auc", "std"),
    sensitivity_mean=("sensitivity", "mean"),
    specificity_mean=("specificity", "mean"),
).reset_index()

fold_df.to_csv(OUT / "clinical_algorithm_fold_metrics.csv", index=False)
summary.to_csv(OUT / "clinical_algorithm_summary.csv", index=False)

print("\n" + "=" * 70)
print("CLINICAL MODEL COMPARISON RESULTS")
print("=" * 70)
print(summary.to_string(index=False))

print("\nSaved results in:", OUT)
