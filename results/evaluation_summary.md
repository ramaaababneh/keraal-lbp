# Correct or incorrect: model comparison on unseen patients

Main label rule: consensus (both physicians agree). Leave-one-patient-out, 6 patients. Balanced accuracy: 0.50 is guessing, 1.00 is perfect. Brackets: 95% interval from drawing patients with replacement; with 6 patients it is rough.

**Final model: `selected`.** With `selected`, the model type is chosen automatically inside the training patients, per exercise, and the saved model is made the same way. Quote this row. Single models can score higher, but choosing one for that reason would be choosing on the test patients.

## Balanced accuracy per exercise

| model | CTK (39 correct, 32 incorrect) | ELK (12 correct, 40 incorrect) | RTK (38 correct, 7 incorrect) | macro average |
|---|---|---|---|---|
| majority | 0.37 [0.20-0.50] | 0.50 [0.50-0.50] | 0.50 [0.50-0.50] | 0.46 [0.40-0.50] |
| clinical_rule | 0.79 [0.64-0.95] | 0.89 [0.47-1.00] | 0.83 [0.72-0.98] | 0.84 [0.68-0.95] |
| clinical_logreg | 0.66 [0.51-0.92] | 0.88 [0.50-1.00] | 0.99 [0.95-1.00] | 0.84 [0.68-0.96] |
| logreg | 0.71 [0.55-0.92] | 0.81 [0.44-0.93] | 0.90 [0.81-0.99] | 0.81 [0.64-0.94] |
| svm | 0.76 [0.55-0.96] | 0.54 [0.50-1.00] | 0.29 [0.14-0.44] | 0.53 [0.47-0.67] |
| random_forest | 0.82 [0.68-0.94] | 0.85 [0.51-1.00] | 0.93 [0.88-1.00] | 0.86 [0.70-0.97] |
| boosting | 0.87 [0.73-0.93] | 0.85 [0.41-1.00] | 0.75 [0.43-0.99] | 0.82 [0.68-0.89] |
| dtw_1nn | 0.81 [0.64-0.92] | 0.65 [0.19-0.95] | 0.18 [0.08-0.35] | 0.55 [0.41-0.61] |
| selected | 0.69 [0.47-0.94] | 0.85 [0.44-0.98] | 0.83 [0.71-0.99] | 0.79 [0.59-0.94] |

## AUC and macro-F1

| model | CTK AUC | CTK F1 | ELK AUC | ELK F1 | RTK AUC | RTK F1 | macro AUC | macro F1 |
|---|---|---|---|---|---|---|---|---|
| majority | 0.37 | 0.31 | 0.50 | 0.43 | 0.50 | 0.46 | 0.46 | 0.40 |
| clinical_rule | 0.85 | 0.79 | 0.93 | 0.89 | 0.94 | 0.83 | 0.91 | 0.84 |
| clinical_logreg | 0.74 | 0.65 | 0.81 | 0.91 | 1.00 | 0.96 | 0.85 | 0.84 |
| logreg | 0.71 | 0.70 | 0.32 | 0.83 | 0.94 | 0.88 | 0.66 | 0.80 |
| svm | 0.73 | 0.76 | 0.18 | 0.52 | 0.80 | 0.33 | 0.57 | 0.54 |
| random_forest | 0.90 | 0.82 | 0.72 | 0.77 | 0.99 | 0.96 | 0.87 | 0.85 |
| boosting | 0.88 | 0.87 | 0.80 | 0.82 | 0.96 | 0.75 | 0.88 | 0.81 |
| dtw_1nn | 0.78 | 0.80 | 0.47 | 0.54 | 0.47 | 0.18 | 0.58 | 0.51 |
| selected | 0.80 | 0.70 | 0.56 | 0.86 | 0.97 | 0.83 | 0.77 | 0.80 |

## Accuracy per test patient (selected)

Correct / incorrect recordings in brackets. Most patients have only one kind per exercise, so a model can score well or badly on a whole patient at once.

| patient | CTK | ELK | RTK |
|---|---|---|---|
| G1A-R1 | 1.00 (7/7) | 1.00 (0/13) | 0.89 (6/3) |
| G1A-R2 | 0.08 (1/11) | 0.00 (1/0) | 1.00 (3/0) |
| G1A-R3 | 0.78 (2/7) | 0.33 (2/1) | 0.50 (0/4) |
| G1A-R4 | 0.57 (10/4) | 0.85 (0/13) | 1.00 (13/0) |
| G1A-R5 | 1.00 (11/1) | 1.00 (0/13) | 0.80 (5/0) |
| G1A-R6 | 0.80 (8/2) | 1.00 (9/0) | 1.00 (11/0) |
| mean ± SD over patients | 0.71 ± 0.34 | 0.70 ± 0.43 | 0.86 ± 0.20 |

## Good against bad from the same patient (selected)

The scores above can be high just because patients differ. Here only pairs of one correct and one incorrect recording of the same patient count: how often does the correct one score higher? 0.50 is guessing; p is the chance of doing as well with shuffled labels.

| exercise | pairs | patients | correct one scores higher | p |
|---|---|---|---|---|
| CTK | 141 | 6 | 0.89 | below 0.001 |
| ELK | 2 | 1 | 0.50 | too few pairs |
| RTK | 18 | 1 | 1.00 | 0.009 |

## Which model and measurement were chosen per fold

| exercise |  | folds |
|---|---|---|
| CTK | selected model | random_forest x4, svm x1, clinical_rule x1 |
| CTK | clinical rule uses | open_wrist_height__mean x5, open_arm_angle__mean x1 |
| ELK | selected model | clinical_rule x4, clinical_logreg x1, random_forest x1 |
| ELK | clinical rule uses | lean_max__mean x4, lean_max__worse x2 |
| RTK | selected model | clinical_logreg x3, clinical_rule x2, random_forest x1 |
| RTK | clinical rule uses | arm_length_min__mean x4, shoulder_width_min__mean x1, arm_length_min__worse x1 |

Folds where the inner loop could not be scored (default settings used): RTK G1A-R1, RTK G1A-R3.

## Other label rules (balanced accuracy)

| label rule | recordings | model | CTK | ELK | RTK | macro average |
|---|---|---|---|---|---|---|
| consensus (both physicians agree) | 168 | selected | 0.69 [0.47-0.94] | 0.85 [0.44-0.98] | 0.83 [0.71-0.99] | 0.79 [0.59-0.94] |
| strict (incorrect if either says so) | 220 | selected | 0.70 [0.53-0.89] | 0.82 [0.50-0.93] | 0.74 [0.59-0.86] | 0.75 [0.60-0.84] |
| A (physician A alone) | 220 | selected | 0.77 [0.66-0.90] | 0.92 [0.78-0.97] | 0.74 [0.58-0.97] | 0.81 [0.70-0.90] |

## Recordings the physicians disagree on

Not used for training. Share the model calls incorrect, next to the recordings both physicians agree on.

| exercise | both say correct | disputed | both say incorrect |
|---|---|---|---|
| CTK | 21% of 39 | 50% of 12 | 59% of 32 |
| ELK | 25% of 12 | 50% of 20 | 95% of 40 |
| RTK | 5% of 38 | 35% of 20 | 71% of 7 |

On the 52 disputed recordings the model sides with physician A in 54% and with physician B in 46%.


## Precision, recall and F1

Positive = incorrect. Recall = share of the incorrect recordings caught; precision = share of the recordings called incorrect that really are; F1 combines the two. Balanced accuracy = mean of the share of incorrect caught and the share of correct passed (0.50 = guessing). Average = mean of the three exercises.

| model | exercise | balanced accuracy | precision | recall | F1 | F1 macro | incorrect caught | correct called incorrect |
|---|---|---|---|---|---|---|---|---|
| majority | CTK | 0.37 | 0.08 | 0.03 | 0.05 | 0.31 | 1 of 32 | 11 |
| majority | ELK | 0.50 | 0.77 | 1.00 | 0.87 | 0.43 | 40 of 40 | 12 |
| majority | RTK | 0.50 | 0.00 | 0.00 | 0.00 | 0.46 | 0 of 7 | 0 |
| majority | average | 0.46 | 0.28 | 0.34 | 0.31 | 0.40 |  |  |
| clinical_rule | CTK | 0.79 | 0.88 | 0.66 | 0.75 | 0.79 | 21 of 32 | 3 |
| clinical_rule | ELK | 0.89 | 0.95 | 0.95 | 0.95 | 0.89 | 38 of 40 | 2 |
| clinical_rule | RTK | 0.83 | 0.71 | 0.71 | 0.71 | 0.83 | 5 of 7 | 2 |
| clinical_rule | average | 0.84 | 0.85 | 0.77 | 0.80 | 0.84 |  |  |
| clinical_logreg | CTK | 0.66 | 0.81 | 0.41 | 0.54 | 0.65 | 13 of 32 | 3 |
| clinical_logreg | ELK | 0.88 | 0.93 | 1.00 | 0.96 | 0.91 | 40 of 40 | 3 |
| clinical_logreg | RTK | 0.99 | 0.88 | 1.00 | 0.93 | 0.96 | 7 of 7 | 1 |
| clinical_logreg | average | 0.84 | 0.87 | 0.80 | 0.81 | 0.84 |  |  |
| logreg | CTK | 0.71 | 0.88 | 0.47 | 0.61 | 0.70 | 15 of 32 | 2 |
| logreg | ELK | 0.81 | 0.90 | 0.95 | 0.93 | 0.83 | 38 of 40 | 4 |
| logreg | RTK | 0.90 | 0.75 | 0.86 | 0.80 | 0.88 | 6 of 7 | 2 |
| logreg | average | 0.81 | 0.85 | 0.76 | 0.78 | 0.80 |  |  |
| svm | CTK | 0.76 | 0.86 | 0.59 | 0.70 | 0.76 | 19 of 32 | 3 |
| svm | ELK | 0.54 | 0.78 | 1.00 | 0.88 | 0.52 | 40 of 40 | 11 |
| svm | RTK | 0.29 | 0.00 | 0.00 | 0.00 | 0.33 | 0 of 7 | 16 |
| svm | average | 0.53 | 0.55 | 0.53 | 0.53 | 0.54 |  |  |
| random_forest | CTK | 0.82 | 0.77 | 0.84 | 0.81 | 0.82 | 27 of 32 | 8 |
| random_forest | ELK | 0.85 | 0.97 | 0.78 | 0.86 | 0.77 | 31 of 40 | 1 |
| random_forest | RTK | 0.93 | 1.00 | 0.86 | 0.92 | 0.96 | 6 of 7 | 0 |
| random_forest | average | 0.86 | 0.91 | 0.83 | 0.86 | 0.85 |  |  |
| boosting | CTK | 0.87 | 0.90 | 0.81 | 0.85 | 0.87 | 26 of 32 | 3 |
| boosting | ELK | 0.85 | 0.95 | 0.88 | 0.91 | 0.82 | 35 of 40 | 2 |
| boosting | RTK | 0.75 | 0.57 | 0.57 | 0.57 | 0.75 | 4 of 7 | 3 |
| boosting | average | 0.82 | 0.80 | 0.75 | 0.78 | 0.81 |  |  |
| dtw_1nn | CTK | 0.81 | 0.72 | 0.91 | 0.81 | 0.80 | 29 of 32 | 11 |
| dtw_1nn | ELK | 0.65 | 0.90 | 0.47 | 0.62 | 0.54 | 19 of 40 | 2 |
| dtw_1nn | RTK | 0.18 | 0.03 | 0.14 | 0.05 | 0.18 | 1 of 7 | 30 |
| dtw_1nn | average | 0.55 | 0.55 | 0.51 | 0.49 | 0.51 |  |  |
| selected | CTK | 0.69 | 0.70 | 0.59 | 0.64 | 0.70 | 19 of 32 | 8 |
| selected | ELK | 0.85 | 0.93 | 0.95 | 0.94 | 0.86 | 38 of 40 | 3 |
| selected | RTK | 0.83 | 0.71 | 0.71 | 0.71 | 0.83 | 5 of 7 | 2 |
| selected | average | 0.79 | 0.78 | 0.75 | 0.77 | 0.80 |  |  |
