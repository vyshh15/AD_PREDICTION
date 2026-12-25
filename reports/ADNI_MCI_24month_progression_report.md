# ADNI Multimodal Machine Learning Study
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

| model | Accuracy | Balanced accuracy | ROC-AUC | Sensitivity | Specificity |
| --- | --- | --- | --- | --- | --- |
| Clinical_demographic_LR | 0.698 | 0.699 | 0.752 | 0.753 | 0.644 |
| Dummy_baseline | 0.525 | 0.500 | 0.500 | 0.000 | 1.000 |
| Multimodal_LR | 0.568 | 0.568 | 0.624 | 0.552 | 0.584 |

![Baseline model performance](figures/01_baseline_model_performance.png)

The clinical Logistic Regression model achieved a mean ROC-AUC of
0.752.
The multimodal Logistic Regression model did not outperform the clinical
model in this experiment. The dummy classifier provides a reference baseline.

## 6. Clinical algorithm comparison

| model | Accuracy | Balanced accuracy | ROC-AUC | Sensitivity | Specificity |
| --- | --- | --- | --- | --- | --- |
| Clinical_Logistic_Regression | 0.698 | 0.699 | 0.752 | 0.753 | 0.644 |
| Clinical_Random_Forest | 0.600 | 0.600 | 0.654 | 0.612 | 0.588 |
| Clinical_SVM | 0.705 | 0.708 | 0.690 | 0.800 | 0.616 |

![Clinical algorithm comparison](figures/02_clinical_algorithm_comparison.png)

Logistic Regression achieved the highest mean ROC-AUC among the evaluated
clinical algorithms. SVM achieved the highest mean accuracy and balanced
accuracy in this experiment. The choice of a preferred model depends on the
evaluation priority; neither result establishes a definitive best algorithm
for a cohort of this size.

## 7. MRI feature-selection experiment

| model | Accuracy | Balanced accuracy | ROC-AUC |
| --- | --- | --- | --- |
| Clinical_only | 0.698 | 0.699 | 0.752 |
| Clinical_plus_top10_MRI | 0.540 | 0.542 | 0.596 |
| Clinical_plus_top25_MRI | 0.525 | 0.527 | 0.593 |
| Clinical_plus_top50_MRI | 0.562 | 0.565 | 0.626 |

![MRI feature selection](figures/03_mri_feature_selection.png)

Adding the tested selected MRI feature sets did not improve the clinical-only
model's mean performance. This finding should not be interpreted as evidence
that MRI has no predictive value. The sample is small relative to the number
of MRI features, and the source MRI quality-control status requires caution.

## 8. Paired clinical versus multimodal comparison

The following differences are calculated as clinical model score minus
multimodal model score. A positive value favours the clinical model.

| Metric | Mean difference | Median difference | Clinical wins | Multimodal wins | Ties |
| --- | --- | --- | --- | --- | --- |
| ROC-AUC | 0.129 | 0.096 | 30 | 13 | 7 |
| Balanced accuracy | 0.131 | 0.125 | 32 | 11 | 7 |
| Accuracy | 0.130 | 0.125 | 31 | 10 | 9 |

These paired folds reuse the same 40 participants across repeated
cross-validation. Win counts and fold differences are descriptive and should
not be treated as independent statistical tests.

## 9. Clinical feature permutation importance

| Feature | Mean importance | Fold standard deviation | Positive folds | Negative folds |
| --- | --- | --- | --- | --- |
| ABETA | 0.076 | 0.089 | 39 | 10 |
| PTEDUCAT | 0.066 | 0.085 | 39 | 9 |
| TAU | 0.014 | 0.081 | 27 | 20 |
| PTAU | -0.006 | 0.062 | 19 | 26 |
| APOE_GENOTYPE | -0.006 | 0.028 | 9 | 15 |
| PTGENDER | -0.006 | 0.015 | 2 | 16 |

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

The MRI feature audit identified 321 numeric FreeSurfer features.
The variance audit found
0 constant features and
0 missing feature values across the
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

