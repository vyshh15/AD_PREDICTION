from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd()
RESULTS = ROOT / "results" / "baseline_models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

REPORTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

required_files = [
    "baseline_model_summary.csv",
    "clinical_algorithm_summary.csv",
    "mri_feature_selection_summary.csv",
    "clinical_permutation_importance_summary.csv",
    "paired_model_comparison.csv",
    "MRI_feature_variance_audit.csv",
]

for filename in required_files:
    if not (RESULTS / filename).exists():
        raise FileNotFoundError(f"Missing required file: {RESULTS / filename}")

baseline = pd.read_csv(RESULTS / "baseline_model_summary.csv")
algorithms = pd.read_csv(RESULTS / "clinical_algorithm_summary.csv")
mri = pd.read_csv(RESULTS / "mri_feature_selection_summary.csv")
importance = pd.read_csv(RESULTS / "clinical_permutation_importance_summary.csv")
paired = pd.read_csv(RESULTS / "paired_model_comparison.csv")
variance = pd.read_csv(RESULTS / "MRI_feature_variance_audit.csv")

# Validate expected result structures.
assert len(importance) == 6, "Expected six clinical features."
assert len(variance) == 321, "Expected 321 MRI features."
assert len(paired) == 50, "Expected 50 paired CV folds."

def markdown_table(df, columns=None, digits=3):
    """Create a Markdown table without requiring the tabulate package."""
    if columns is not None:
        df = df[columns].copy()
    else:
        df = df.copy()

    def cell(value):
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value).replace("|", "\\|")

    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for _, row in df.iterrows():
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")

    return "\n".join(lines)


def save_metric_plot(df, label_col, title, filename):
    metrics = [
        ("accuracy_mean", "Accuracy"),
        ("balanced_accuracy_mean", "Balanced accuracy"),
        ("roc_auc_mean", "ROC-AUC"),
    ]

    fig, ax = plt.subplots(figsize=(11, 6))
    x = range(len(df))
    width = 0.24

    for i, (column, label) in enumerate(metrics):
        positions = [v + (i - 1) * width for v in x]
        ax.bar(
            positions,
            df[column],
            width=width,
            label=label
        )

    ax.set_xticks(list(x))
    ax.set_xticklabels(df[label_col], rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean score")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


# Figure 1: Clinical vs multimodal vs dummy baseline.
save_metric_plot(
    baseline,
    "model",
    "Baseline Model Performance",
    "01_baseline_model_performance.png"
)

# Figure 2: Clinical algorithm comparison.
save_metric_plot(
    algorithms,
    "model",
    "Clinical Algorithm Comparison",
    "02_clinical_algorithm_comparison.png"
)

# Figure 3: MRI feature-selection experiment.
save_metric_plot(
    mri,
    "model",
    "Clinical Model With Selected MRI Features",
    "03_mri_feature_selection.png"
)

# Figure 4: Clinical permutation importance.
importance_plot = importance.sort_values("importance_mean")

fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(
    importance_plot["feature"],
    importance_plot["importance_mean"],
    xerr=importance_plot["importance_std_across_folds"],
    capsize=4
)
ax.axvline(0, linewidth=1)
ax.set_xlabel("Mean decrease in held-out ROC-AUC after permutation")
ax.set_title("Clinical Feature Permutation Importance")
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(
    FIGURES / "04_clinical_permutation_importance.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

# Paired comparison: positive difference means clinical model performed better.
paired_summary = pd.DataFrame([
    {
        "Metric": "ROC-AUC",
        "Mean clinical - multimodal": paired["roc_auc_difference"].mean(),
        "Median difference": paired["roc_auc_difference"].median(),
        "Clinical wins": int((paired["roc_auc_difference"] > 0).sum()),
        "Multimodal wins": int((paired["roc_auc_difference"] < 0).sum()),
        "Ties": int((paired["roc_auc_difference"] == 0).sum()),
    },
    {
        "Metric": "Balanced accuracy",
        "Mean clinical - multimodal": paired["balanced_accuracy_difference"].mean(),
        "Median difference": paired["balanced_accuracy_difference"].median(),
        "Clinical wins": int((paired["balanced_accuracy_difference"] > 0).sum()),
        "Multimodal wins": int((paired["balanced_accuracy_difference"] < 0).sum()),
        "Ties": int((paired["balanced_accuracy_difference"] == 0).sum()),
    },
    {
        "Metric": "Accuracy",
        "Mean clinical - multimodal": paired["accuracy_difference"].mean(),
        "Median difference": paired["accuracy_difference"].median(),
        "Clinical wins": int((paired["accuracy_difference"] > 0).sum()),
        "Multimodal wins": int((paired["accuracy_difference"] < 0).sum()),
        "Ties": int((paired["accuracy_difference"] == 0).sum()),
    },
])

# Prepare compact tables.
baseline_table = baseline.rename(columns={
    "accuracy_mean": "Accuracy",
    "balanced_accuracy_mean": "Balanced accuracy",
    "roc_auc_mean": "ROC-AUC",
    "sensitivity_mean": "Sensitivity",
    "specificity_mean": "Specificity",
})[[
    "model", "Accuracy", "Balanced accuracy", "ROC-AUC",
    "Sensitivity", "Specificity"
]]

algorithm_table = algorithms.rename(columns={
    "accuracy_mean": "Accuracy",
    "balanced_accuracy_mean": "Balanced accuracy",
    "roc_auc_mean": "ROC-AUC",
    "sensitivity_mean": "Sensitivity",
    "specificity_mean": "Specificity",
})[[
    "model", "Accuracy", "Balanced accuracy", "ROC-AUC",
    "Sensitivity", "Specificity"
]]

mri_table = mri.rename(columns={
    "accuracy_mean": "Accuracy",
    "balanced_accuracy_mean": "Balanced accuracy",
    "roc_auc_mean": "ROC-AUC",
})[[
    "model", "Accuracy", "Balanced accuracy", "ROC-AUC"
]]

importance_table = importance.rename(columns={
    "feature": "Feature",
    "importance_mean": "Mean importance",
    "importance_std_across_folds": "Fold standard deviation",
    "positive_fold_count": "Positive folds",
    "negative_fold_count": "Negative folds",
})[[
    "Feature", "Mean importance", "Fold standard deviation",
    "Positive folds", "Negative folds"
]]

paired_table = paired_summary.rename(columns={
    "Metric": "Metric",
    "Mean clinical - multimodal": "Mean difference",
    "Median difference": "Median difference",
})

report = f"""# ADNI Multimodal Machine Learning Study
## Exploratory prediction of 24-month progression from MCI

**Report type:** Experimental research summary  
**Cohort size:** 40 participants  
**Outcome distribution:** 21 class 0, 19 class 1  
**Validation:** Repeated stratified 5-fold cross-validation, 10 repeats

---

## 1. Study overview

This project investigates whether clinical, demographic, CSF biomarker,
genetic, and MRI-derived FreeSurfer measurements can help distinguish
participants with MCI who meet the project's defined 24-month progression
outcome from those who do not.

The modelling dataset contains 40 participants and 338 columns. The target
distribution is 21 participants in class 0 and 19 in class 1.

The analysis compares:
- Clinical and demographic predictors.
- Clinical, demographic, and MRI predictors.
- Different clinical machine-learning algorithms.
- Clinical models augmented with selected MRI features.
- Permutation importance of the clinical predictors.

These results are exploratory because the cohort is small and an independent
external validation cohort was not used.

## 2. Outcome and cohort construction

The strict cohort was created using actual diagnosis dates from the DXSUM
source. The index diagnosis date was used to define the 24-month observation
window. Participants without sufficient follow-up were excluded, and
participants whose qualifying progression event occurred after the cutoff
were not labelled as progressors within the defined window.

The final strict cohort contains 40 participants:
- Class 0: 21
- Class 1: 19

The project uses participant-level grouping in the dataset. Repeated
cross-validation reuses participants across different repetitions; therefore,
the 50 fold results are not 50 independent cohorts.

## 3. Data sources and predictor groups

The modelling dataset combines:

| Predictor group | Variables |
|---|---|
| CSF biomarkers | ABETA, TAU, PTAU |
| Genetic | APOE genotype |
| Demographic | Gender, education |
| MRI | 321 FreeSurfer numeric features |

Identifiers, target labels, visit codes, dates, protocol fields, and audit
flags were excluded from model predictors.

The clinical-only model uses six predictors:
ABETA, TAU, PTAU, education, APOE genotype, and gender.

The multimodal model combines these clinical predictors with 321 MRI features.

## 4. Validation and modelling methodology

The experiments used repeated stratified 5-fold cross-validation with
10 repeats (50 folds).

Preprocessing was fitted within each training fold:
- Numeric variables: median imputation and scaling.
- Categorical variables: most-frequent imputation and one-hot encoding.
- MRI feature selection: SelectKBest using the training fold only.
- Model evaluation: held-out fold predictions.

The baseline and clinical algorithm experiments report accuracy, balanced
accuracy, ROC-AUC, sensitivity, and specificity.

The MRI feature-selection experiment evaluated the clinical model with
the top 10, 25, and 50 MRI features selected inside each training fold.

Permutation importance was calculated on held-out fold data using ROC-AUC
as the scoring metric. Each raw clinical feature was permuted as a group.

## 5. Baseline model comparison

{markdown_table(baseline_table)}

![Baseline model performance](figures/01_baseline_model_performance.png)

The clinical Logistic Regression model achieved a mean ROC-AUC of
{baseline.loc[baseline["model"] == "Clinical_demographic_LR", "roc_auc_mean"].iloc[0]:.3f}.
The multimodal Logistic Regression model did not outperform the clinical
model in this experiment. The dummy classifier provides a reference baseline.

## 6. Clinical algorithm comparison

{markdown_table(algorithm_table)}

![Clinical algorithm comparison](figures/02_clinical_algorithm_comparison.png)

Logistic Regression achieved the highest mean ROC-AUC among the evaluated
clinical algorithms. SVM achieved the highest mean accuracy and balanced
accuracy in this experiment. The choice of a preferred model depends on the
evaluation priority; neither result establishes a definitive best algorithm
for a cohort of this size.

## 7. MRI feature-selection experiment

{markdown_table(mri_table)}

![MRI feature selection](figures/03_mri_feature_selection.png)

Adding the tested selected MRI feature sets did not improve the clinical-only
model's mean performance. This finding should not be interpreted as evidence
that MRI has no predictive value. The sample is small relative to the number
of MRI features, and the source MRI quality-control status requires caution.

## 8. Paired clinical versus multimodal comparison

The following differences are calculated as clinical model score minus
multimodal model score. A positive value favours the clinical model.

{markdown_table(paired_table)}

These paired folds reuse the same 40 participants across repeated
cross-validation. Win counts and fold differences are descriptive and should
not be treated as independent statistical tests.

## 9. Clinical feature permutation importance

{markdown_table(importance_table)}

![Clinical permutation importance](figures/04_clinical_permutation_importance.png)

ABETA and education had the largest positive mean permutation importance
in this experiment. TAU had a smaller positive mean. PTAU, APOE genotype,
and gender had slightly negative mean importance.

Permutation importance measures the change in model performance after
shuffling a feature. It does not establish causation or independent clinical
association. Correlated predictors and the small held-out fold sizes can
make these estimates unstable.

Education was taken from the earliest screening record. Its date may not
exactly match the MRI index visit, so its temporal provenance should be
considered when interpreting this result.

## 10. MRI feature audit and quality-control limitation

The MRI feature audit identified {len(variance)} numeric FreeSurfer features.
The variance audit found
{int((variance["variance"] == 0).sum())} constant features and
{int(variance["missing_values"].sum())} missing feature values across the
audited cohort.

The exact MRI source records reproducing the prepared features were
identified for all 40 participants. However, all 40 matching records had
`STATUS = partial`, which the source documentation defines as not QC-finalized.
The overall and regional QC fields were missing.

Therefore:
- MRI feature provenance was traced to source records.
- MRI QC was not confirmed as passed.
- The MRI features should be treated as non-final / QC-unverified.
- The absence of a QC failure flag must not be interpreted as a QC pass.

## 11. Important limitations

1. **Small cohort:** Only 40 participants were included. Performance
   estimates can be highly variable.
2. **High-dimensional MRI data:** There are 321 MRI features for 40
   participants, creating a substantial overfitting risk.
3. **No external validation:** The reported performance has not been
   validated on an independent cohort.
4. **Repeated cross-validation:** Participants recur across repetitions;
   fold-level results are not independent observations.
5. **MRI quality control:** All matched MRI source records were marked
   partial and were not QC-finalized.
6. **Demographic timing:** Screening demographics may not be measured on
   the exact index MRI date.
7. **CSF provenance:** The prepared CSF values were traced to source
   summary rows. The exact source calculation and rounding rules were not
   independently established.
8. **Exploratory feature importance:** Permutation importance is not a
   causal analysis and is unstable with small test folds.

## 12. Conclusion

In this exploratory 40-participant cohort, the clinical Logistic Regression
model achieved the strongest mean ROC-AUC among the tested baseline and
clinical algorithm models. The clinical model also outperformed the tested
multimodal model and MRI feature-selection variants.

ABETA and education showed the largest positive mean permutation importance.
These findings are hypothesis-generating rather than definitive.

The results do not establish clinical readiness or demonstrate that MRI
features lack value. Larger cohorts, finalized MRI quality control,
pre-specified feature handling, and independent external validation are
required before drawing stronger conclusions.

---

## 13. Generated artifacts

The figures accompanying this report are stored in `reports/figures/`.
The underlying fold metrics and summary CSV files remain in
`results/baseline_models/`.

"""

report_path = REPORTS / "ADNI_MCI_24month_progression_report.md"
report_path.write_text(report, encoding="utf-8")

print("=" * 70)
print("FINAL RESEARCH REPORT GENERATED")
print("=" * 70)
print(f"Report: {report_path.resolve()}")
print(f"Figures directory: {FIGURES.resolve()}")
print("\nGenerated figures:")
for path in sorted(FIGURES.glob("*.png")):
    print(f" - {path.name} ({path.stat().st_size / 1024:.1f} KB)")

print("\nReport size:", f"{report_path.stat().st_size / 1024:.1f} KB")
print("All source result CSV files were preserved.")
