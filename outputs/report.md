# Income model audit

A small decision tree fitted on historical Adult Census Income data.

## Setup

Training rows: 26,045; validation rows: 6,516; test rows: 16,281.
The supplied training/test assignment is preserved. Identical full training records are grouped when splitting training from validation.
Preprocessing is fitted on the training portion only. The fitted tree is not retrained after threshold selection.
Sex and race are retained for auditing and excluded from predictors. The survey weight (fnlwgt) and redundant education text are also excluded.
All metrics are unweighted, record-level estimates; they are not population estimates.

## Held-out results

| Metric | Default threshold 0.50 | Validation-selected threshold |
| --- | ---: | ---: |
| threshold | 0.5000 | 0.3000 |
| accuracy | 0.8448 | 0.7640 |
| precision | 0.7553 | 0.5003 |
| recall | 0.5073 | 0.8690 |
| f1 | 0.6069 | 0.6350 |
| roc_auc | 0.8781 | 0.8781 |
| pr_auc | 0.6703 | 0.6703 |

The selected global threshold is 0.30, chosen by validation F1 over the fixed grid 0.10 to 0.90 in steps of 0.05. Ties favor the threshold closest to 0.50.
ROC-AUC and average precision use scores and therefore do not change when only the decision threshold changes. PR-AUC here means average precision.

## Explanations

The largest validation ROC-AUC drop after permutation was for **marital_status** (0.1952).
Permutation importance describes reliance by this fitted model. Correlated features can share importance; it is not a causal estimate.
Selected test examples are inspected only after evaluation and do not affect training or selection.

### TP example: adult.test row 3

Actual: 1; prediction: 1; leaf positive fraction: 0.338.

- marital_status_Married-civ-spouse = 1; follow marital_status_Married-civ-spouse > 0.5
- education_num = 12; follow education_num <= 12.5
- capital_gain = 0; follow capital_gain <= 5.1e+03
- education_num = 12; follow education_num > 8.5

### FP example: adult.test row 2

Actual: 0; prediction: 1; leaf positive fraction: 0.338.

- marital_status_Married-civ-spouse = 1; follow marital_status_Married-civ-spouse > 0.5
- education_num = 9; follow education_num <= 12.5
- capital_gain = 0; follow capital_gain <= 5.1e+03
- education_num = 9; follow education_num > 8.5

### FN example: adult.test row 120

Actual: 1; prediction: 0; leaf positive fraction: 0.227.

- marital_status_Married-civ-spouse = 0; follow marital_status_Married-civ-spouse <= 0.5
- capital_gain = 0; follow capital_gain <= 7.07e+03
- education_num = 13; follow education_num > 12.5
- age = 43; follow age > 32.5

### TN example: adult.test row 1

Actual: 0; prediction: 0; leaf positive fraction: 0.016.

- marital_status_Married-civ-spouse = 0; follow marital_status_Married-civ-spouse <= 0.5
- capital_gain = 0; follow capital_gain <= 7.07e+03
- education_num = 7; follow education_num <= 12.5
- hours_per_week = 40; follow hours_per_week <= 45.5

## Group audit

Rows marked small_denominator have fewer than 30 actual positives or negatives; their rates are especially unstable.

- sex / Female (n=5421): FPR 0.015 → 0.084; FNR 0.549 → 0.305; recall 0.451 → 0.695.
- sex / Male (n=10860): FPR 0.074 → 0.386; FNR 0.482 → 0.100; recall 0.518 → 0.900.
- race / Amer-Indian-Eskimo (n=159): FPR 0.014 → 0.200; FNR 0.737 → 0.000; recall 0.263 → 1.000.
- race / Asian-Pac-Islander (n=480): FPR 0.121 → 0.308; FNR 0.391 → 0.150; recall 0.609 → 0.850.
- race / Black (n=1561): FPR 0.022 → 0.150; FNR 0.559 → 0.134; recall 0.441 → 0.866.
- race / Other (n=135): FPR 0.018 → 0.127; FNR 0.520 → 0.200; recall 0.480 → 0.800.
- race / White (n=13946): FPR 0.053 → 0.285; FNR 0.492 → 0.130; recall 0.508 → 0.870.

These are descriptive comparisons, not proof of fairness or unfairness. Removing sex and race alone does not remove proxies such as relationship, occupation, and marital status. Small groups and different outcome prevalence affect interpretation; confidence intervals and intersectional audits are outside this small exercise.

## Data limits

Exact full-record duplicates within the supplied training file: 24; within the supplied test file: 5.
Test records identical to a complete record in the supplied training file: 23. The official split is retained, so this benchmark is not a guarantee of unique-person separation.
The data is historical and not representative of current incomes. No person identifier is available. A positive label means reported income above $50K, not merit, eligibility, or ability.
This educational analysis does not justify real employment, lending, or eligibility decisions.

## Source

Becker, B. & Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20. CC BY 4.0.
