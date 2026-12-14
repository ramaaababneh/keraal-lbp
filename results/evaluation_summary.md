# Correct or incorrect: model comparison on unseen patients

Main label rule: consensus (both physicians agree). Leave-one-patient-out, 6 patients. Balanced accuracy: 0.50 is guessing, 1.00 is perfect. Brackets: 95% interval from drawing patients with replacement; with 6 patients it is rough.

**Final model: `clinical_logreg`.** It was fixed after looking at results, so its row is somewhat optimistic. `selected` is the cautious estimate: there the model type is chosen automatically inside the training patients, which is unstable with only five of them. Expect the truth in between.

## Balanced accuracy per exercise

| model | CTK (39 correct, 32 incorrect) | ELK (12 correct, 40 incorrect) | RTK (38 correct, 7 incorrect) | macro average |
|---|---|---|---|---|
| majority | 0.37 [0.20-0.50] | 0.50 [0.50-0.50] | 0.50 [0.50-0.50] | 0.46 [0.40-0.50] |
| clinical_rule | 0.87 [0.72-0.95] | 0.88 [0.45-1.00] | 0.75 [0.62-0.92] | 0.83 [0.65-0.93] |
| clinical_logreg | 0.78 [0.64-0.94] | 0.88 [0.50-1.00] | 0.92 [0.83-1.00] | 0.86 [0.68-0.96] |
| logreg | 0.73 [0.55-0.91] | 0.80 [0.42-0.92] | 0.89 [0.76-0.99] | 0.80 [0.62-0.92] |
| svm | 0.74 [0.54-0.95] | 0.71 [0.17-0.97] | 0.33 [0.16-0.49] | 0.59 [0.38-0.71] |
| random_forest | 0.76 [0.63-0.90] | 0.83 [0.53-0.97] | 0.86 [0.75-1.00] | 0.82 [0.65-0.92] |
| boosting | 0.74 [0.62-0.85] | 0.81 [0.47-0.98] | 0.76 [0.68-0.82] | 0.77 [0.67-0.84] |
| dtw_1nn | 0.64 [0.50-0.76] | 0.75 [0.26-1.00] | 0.08 [0.00-0.30] | 0.49 [0.36-0.55] |
| selected | 0.71 [0.53-0.91] | 0.75 [0.42-0.87] | 0.80 [0.69-0.97] | 0.76 [0.59-0.89] |

## AUC and macro-F1

| model | CTK AUC | CTK F1 | ELK AUC | ELK F1 | RTK AUC | RTK F1 | macro AUC | macro F1 |
|---|---|---|---|---|---|---|---|---|
| majority | 0.37 | 0.31 | 0.50 | 0.43 | 0.50 | 0.46 | 0.46 | 0.40 |
| clinical_rule | 0.93 | 0.87 | 0.93 | 0.87 | 0.86 | 0.68 | 0.91 | 0.81 |
| clinical_logreg | 0.88 | 0.78 | 0.82 | 0.91 | 1.00 | 0.92 | 0.90 | 0.87 |
| logreg | 0.77 | 0.73 | 0.63 | 0.80 | 0.95 | 0.85 | 0.78 | 0.79 |
| svm | 0.78 | 0.74 | 0.33 | 0.65 | 0.81 | 0.36 | 0.64 | 0.58 |
| random_forest | 0.89 | 0.76 | 0.80 | 0.76 | 1.00 | 0.90 | 0.89 | 0.81 |
| boosting | 0.81 | 0.74 | 0.82 | 0.83 | 0.95 | 0.78 | 0.86 | 0.78 |
| dtw_1nn | 0.74 | 0.63 | 0.47 | 0.68 | 0.20 | 0.12 | 0.47 | 0.48 |
| selected | 0.73 | 0.71 | 0.16 | 0.77 | 0.90 | 0.77 | 0.60 | 0.75 |

## Accuracy per test patient (clinical_logreg)

Correct / incorrect recordings in brackets. Most patients have only one kind per exercise, so a model can score well or badly on a whole patient at once.

| patient | CTK | ELK | RTK |
|---|---|---|---|
| G1A-R1 | 1.00 (7/7) | 1.00 (0/13) | 1.00 (6/3) |
| G1A-R2 | 0.42 (1/11) | 0.00 (1/0) | 1.00 (3/0) |
| G1A-R3 | 0.78 (2/7) | 0.33 (2/1) | 0.75 (0/4) |
| G1A-R4 | 0.71 (10/4) | 1.00 (0/13) | 1.00 (13/0) |
| G1A-R5 | 1.00 (11/1) | 1.00 (0/13) | 0.80 (5/0) |
| G1A-R6 | 0.80 (8/2) | 1.00 (9/0) | 1.00 (11/0) |
| mean ± SD over patients | 0.78 ± 0.22 | 0.72 ± 0.44 | 0.92 ± 0.12 |

## Which model and measurement were chosen per fold

| exercise |  | folds |
|---|---|---|
| CTK | selected model | clinical_rule x3, clinical_logreg x2, svm x1 |
| CTK | clinical rule uses | open_wrist_height__mean x6 |
| ELK | selected model | clinical_rule x3, clinical_logreg x2, boosting x1 |
| ELK | clinical rule uses | lean_max__mean x4, lean_max__worse x2 |
| RTK | selected model | clinical_rule x2, random_forest x2, clinical_logreg x2 |
| RTK | clinical rule uses | shoulder_width_min__mean x4, arm_length_min__mean x1, shoulder_width_min__worse x1 |

Folds where the inner loop could not be scored (default settings used): RTK G1A-R1, RTK G1A-R3.

## Other label rules (balanced accuracy)

| label rule | recordings | model | CTK | ELK | RTK | macro average |
|---|---|---|---|---|---|---|
| consensus (both physicians agree) | 168 | clinical_logreg | 0.78 [0.64-0.94] | 0.88 [0.50-1.00] | 0.92 [0.83-1.00] | 0.86 [0.68-0.96] |
| consensus (both physicians agree) | 168 | selected | 0.71 [0.53-0.91] | 0.75 [0.42-0.87] | 0.80 [0.69-0.97] | 0.76 [0.59-0.89] |
| strict (incorrect if either says so) | 220 | clinical_logreg | 0.81 [0.68-0.90] | 0.87 [0.45-0.98] | 0.75 [0.55-0.91] | 0.81 [0.69-0.86] |
| strict (incorrect if either says so) | 220 | selected | 0.90 [0.81-0.96] | 0.87 [0.45-0.98] | 0.71 [0.49-0.85] | 0.83 [0.70-0.88] |
| A (physician A alone) | 220 | clinical_logreg | 0.74 [0.62-0.88] | 0.76 [0.50-0.96] | 0.85 [0.72-0.98] | 0.79 [0.64-0.89] |
| A (physician A alone) | 220 | selected | 0.78 [0.66-0.93] | 0.92 [0.78-0.97] | 0.73 [0.53-0.98] | 0.81 [0.71-0.90] |

## Recordings the physicians disagree on

Not used for training. Share the model calls incorrect, next to the recordings both physicians agree on.

| exercise | both say correct | disputed | both say incorrect |
|---|---|---|---|
| CTK | 15% of 39 | 58% of 12 | 72% of 32 |
| ELK | 25% of 12 | 90% of 20 | 100% of 40 |
| RTK | 3% of 38 | 45% of 20 | 86% of 7 |

On the 52 disputed recordings the model sides with physician A in 37% and with physician B in 63%.
