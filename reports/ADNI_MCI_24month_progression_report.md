# ADNI MCI 24-Month Progression Prediction

## Current experimental result

This report describes the completed pipeline run against the ADNI source
archives supplied in `datsets/datsets`.

- Cohort: 872 eligible MCI participants
- Target: 595 non-progressors and 277 progressors
- Model-ready shape: 872 rows by 335 columns
- Predictor features: 332
- MRI features: 325
- Validation: repeated stratified 5-fold cross-validation, 10 repeats
- Selected model: Logistic Regression with the multimodal feature group
- Mean held-out ROC-AUC: 0.753

## Cohort and feature construction

The pipeline constructs the 24-month outcome from the diagnostic summary,
using the first MCI visit as the index visit. A participant is labelled as a
progressor when dementia is observed within 24 months. Participants with at
least 24 months of later follow-up and no dementia within the window are
labelled as non-progressors.

The model-ready table contains:

- Age, gender, and education
- ABETA, TAU, and PTAU
- APOE genotype
- FreeSurfer UCSFFSX7 measurements
- Participant ID, index visit, and target label

The source loader normalizes repeated participant-visit rows, prefers the
median CSF assay record, uses the latest updated diagnosis and MRI records,
and merges participant-level APOE and baseline demographic information.

## Validation

The model comparison used participant-level repeated stratified
cross-validation. Preprocessing was fitted inside each training fold:

- Numeric features: median imputation and standardization
- Categorical features: most-frequent imputation and one-hot encoding
- MRI groups: SelectKBest with 10 features
- Models: Dummy, Logistic Regression, Random Forest, SVM, and Gradient Boosting

The current model artifact is the highest mean ROC-AUC experiment in the
comparison.

## Model comparison

| Feature group | Model | Mean ROC-AUC | Mean balanced accuracy |
|---|---|---:|---:|
| Multimodal | Logistic Regression | 0.753 | 0.698 |
| Multimodal | SVM | 0.728 | 0.638 |
| Multimodal | Random Forest | 0.728 | 0.683 |
| Multimodal | Gradient Boosting | 0.727 | 0.613 |
| Clinical + CSF | Logistic Regression | 0.726 | 0.657 |

The complete comparison is stored in `results/model_comparison.csv`.

## Generated artifacts

- `data/processed/mci_progression/MCI_24month_multimodal_features.csv`
- `data/processed/mci_progression/MCI_24month_modeling_dataset_v1.csv`
- `models/best_model.joblib`
- `models/model_metadata.json`
- `results/evaluation_folds.csv`
- `results/oof_predictions.csv`
- `results/model_comparison.csv`
- `results/feature_importance.csv`

## Limitations

1. This is an experimental research model, not a medical diagnosis tool.
2. The result has no independent external validation cohort.
3. Repeated cross-validation folds reuse participants across repetitions.
4. MRI quality-control status must be independently confirmed before clinical use.
5. The current multimodal model includes sparse MRI features and may be sensitive
   to source-data coverage and feature-selection choices.
6. Performance estimates should be interpreted with the target prevalence and
   cohort construction in mind.

Larger, externally validated cohorts and finalized MRI quality control are
required before any clinical interpretation or deployment.
