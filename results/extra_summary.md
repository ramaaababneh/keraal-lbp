# Do group3 and group2A help the present models?

Balanced accuracy on unseen group1A patients (0.50 = guessing), 95% interval from drawing patients. `selected` must repeat evaluate.py (0.79). **Quote `selected+extra`**: the training patients chose between patients only and patients plus the extra people. The other rows only explain it.

| model | CTK | ELK | RTK | average |
|---|---|---|---|---|
| selected | 0.69 [0.47-0.94] | 0.85 [0.44-0.98] | 0.83 [0.71-0.99] | 0.79 [0.59-0.94] |
| selected+extra | 0.75 [0.54-0.96] | 0.89 [0.47-1.00] | 0.95 [0.83-1.00] | 0.86 [0.74-0.94] |
| boosting extra | 0.83 [0.71-0.89] | 0.96 [0.87-1.00] | 0.86 [0.76-0.98] | 0.89 [0.79-0.95] |
| boosting patients | 0.87 [0.73-0.93] | 0.85 [0.41-1.00] | 0.75 [0.43-0.99] | 0.82 [0.68-0.89] |
| clinical_logreg extra | 0.75 [0.55-0.95] | 0.81 [0.36-0.97] | 0.73 [0.57-0.97] | 0.76 [0.55-0.93] |
| clinical_logreg patients | 0.66 [0.51-0.92] | 0.88 [0.50-1.00] | 0.99 [0.95-1.00] | 0.84 [0.68-0.96] |
| clinical_rule extra | 0.90 [0.77-0.96] | 0.89 [0.47-1.00] | 0.93 [0.82-0.99] | 0.91 [0.75-0.95] |
| clinical_rule patients | 0.79 [0.64-0.95] | 0.89 [0.47-1.00] | 0.83 [0.72-0.98] | 0.84 [0.68-0.95] |
| logreg extra | 0.83 [0.73-0.92] | 0.80 [0.36-0.95] | 0.81 [0.74-0.90] | 0.81 [0.64-0.90] |
| logreg patients | 0.71 [0.55-0.92] | 0.81 [0.44-0.93] | 0.90 [0.81-0.99] | 0.81 [0.64-0.94] |
| random_forest extra | 0.89 [0.79-0.96] | 0.85 [0.41-1.00] | 0.86 [0.73-1.00] | 0.87 [0.69-0.97] |
| random_forest patients | 0.82 [0.68-0.94] | 0.85 [0.51-1.00] | 0.93 [0.88-1.00] | 0.86 [0.70-0.97] |
| svm extra | 0.72 [0.52-0.92] | 0.66 [0.18-0.91] | 0.96 [0.91-1.00] | 0.78 [0.61-0.89] |
| svm patients | 0.76 [0.55-0.96] | 0.54 [0.50-1.00] | 0.29 [0.14-0.44] | 0.53 [0.47-0.67] |

selected+extra minus selected: +0.07 [-0.01 to +0.19] (same patients drawn for both)

## What the training patients chose

| exercise | folds |
|---|---|
| CTK | random_forest extra x4, svm patients x1, clinical_rule patients x1 |
| ELK | clinical_rule extra x5, boosting extra x1 |
| RTK | clinical_logreg patients x3, clinical_rule extra x2, random_forest patients x1 |

## Accuracy per test patient (selected+extra / selected)

| patient | CTK | ELK | RTK |
|---|---|---|---|
| G1A-R1 | 1.00 / 1.00 | 1.00 / 1.00 | 0.67 / 0.89 |
| G1A-R2 | 0.08 / 0.08 | 1.00 / 0.00 | 1.00 / 1.00 |
| G1A-R3 | 0.78 / 0.78 | 0.33 / 0.33 | 1.00 / 0.50 |
| G1A-R4 | 0.86 / 0.57 | 0.85 / 0.85 | 1.00 / 1.00 |
| G1A-R5 | 1.00 / 1.00 | 1.00 / 1.00 | 0.80 / 0.80 |
| G1A-R6 | 0.80 / 0.80 | 1.00 / 1.00 | 1.00 / 1.00 |

## Precision, recall and F1

Positive = incorrect. Recall = share of the incorrect recordings caught; precision = share of the recordings called incorrect that really are; F1 combines the two. Balanced accuracy = mean of the share of incorrect caught and the share of correct passed (0.50 = guessing). Average = mean of the three exercises.

| model | exercise | balanced accuracy | precision | recall | F1 | F1 macro | incorrect caught | correct called incorrect |
|---|---|---|---|---|---|---|---|---|
| selected | CTK | 0.69 | 0.70 | 0.59 | 0.64 | 0.70 | 19 of 32 | 8 |
| selected | ELK | 0.85 | 0.93 | 0.95 | 0.94 | 0.86 | 38 of 40 | 3 |
| selected | RTK | 0.83 | 0.71 | 0.71 | 0.71 | 0.83 | 5 of 7 | 2 |
| selected | average | 0.79 | 0.78 | 0.75 | 0.77 | 0.80 |  |  |
| selected+extra | CTK | 0.75 | 0.83 | 0.59 | 0.69 | 0.75 | 19 of 32 | 4 |
| selected+extra | ELK | 0.89 | 0.95 | 0.95 | 0.95 | 0.89 | 38 of 40 | 2 |
| selected+extra | RTK | 0.95 | 0.64 | 1.00 | 0.78 | 0.86 | 7 of 7 | 4 |
| selected+extra | average | 0.86 | 0.80 | 0.85 | 0.81 | 0.83 |  |  |
| boosting extra | CTK | 0.83 | 0.79 | 0.84 | 0.82 | 0.83 | 27 of 32 | 7 |
| boosting extra | ELK | 0.96 | 1.00 | 0.93 | 0.96 | 0.92 | 37 of 40 | 0 |
| boosting extra | RTK | 0.86 | 0.55 | 0.86 | 0.67 | 0.79 | 6 of 7 | 5 |
| boosting extra | average | 0.89 | 0.78 | 0.88 | 0.82 | 0.85 |  |  |
| boosting patients | CTK | 0.87 | 0.90 | 0.81 | 0.85 | 0.87 | 26 of 32 | 3 |
| boosting patients | ELK | 0.85 | 0.95 | 0.88 | 0.91 | 0.82 | 35 of 40 | 2 |
| boosting patients | RTK | 0.75 | 0.57 | 0.57 | 0.57 | 0.75 | 4 of 7 | 3 |
| boosting patients | average | 0.82 | 0.80 | 0.75 | 0.78 | 0.81 |  |  |
| clinical_logreg extra | CTK | 0.75 | 0.80 | 0.62 | 0.70 | 0.75 | 20 of 32 | 5 |
| clinical_logreg extra | ELK | 0.81 | 0.92 | 0.88 | 0.90 | 0.79 | 35 of 40 | 3 |
| clinical_logreg extra | RTK | 0.73 | 0.50 | 0.57 | 0.53 | 0.72 | 4 of 7 | 4 |
| clinical_logreg extra | average | 0.76 | 0.74 | 0.69 | 0.71 | 0.76 |  |  |
| clinical_logreg patients | CTK | 0.66 | 0.81 | 0.41 | 0.54 | 0.65 | 13 of 32 | 3 |
| clinical_logreg patients | ELK | 0.88 | 0.93 | 1.00 | 0.96 | 0.91 | 40 of 40 | 3 |
| clinical_logreg patients | RTK | 0.99 | 0.88 | 1.00 | 0.93 | 0.96 | 7 of 7 | 1 |
| clinical_logreg patients | average | 0.84 | 0.87 | 0.80 | 0.81 | 0.84 |  |  |
| clinical_rule extra | CTK | 0.90 | 0.88 | 0.91 | 0.89 | 0.90 | 29 of 32 | 4 |
| clinical_rule extra | ELK | 0.89 | 0.95 | 0.95 | 0.95 | 0.89 | 38 of 40 | 2 |
| clinical_rule extra | RTK | 0.93 | 0.58 | 1.00 | 0.74 | 0.83 | 7 of 7 | 5 |
| clinical_rule extra | average | 0.91 | 0.80 | 0.95 | 0.86 | 0.88 |  |  |
| clinical_rule patients | CTK | 0.79 | 0.88 | 0.66 | 0.75 | 0.79 | 21 of 32 | 3 |
| clinical_rule patients | ELK | 0.89 | 0.95 | 0.95 | 0.95 | 0.89 | 38 of 40 | 2 |
| clinical_rule patients | RTK | 0.83 | 0.71 | 0.71 | 0.71 | 0.83 | 5 of 7 | 2 |
| clinical_rule patients | average | 0.84 | 0.85 | 0.77 | 0.80 | 0.84 |  |  |
| logreg extra | CTK | 0.83 | 0.79 | 0.84 | 0.82 | 0.83 | 27 of 32 | 7 |
| logreg extra | ELK | 0.80 | 0.92 | 0.85 | 0.88 | 0.77 | 34 of 40 | 3 |
| logreg extra | RTK | 0.81 | 0.40 | 0.86 | 0.55 | 0.70 | 6 of 7 | 9 |
| logreg extra | average | 0.81 | 0.70 | 0.85 | 0.75 | 0.77 |  |  |
| logreg patients | CTK | 0.71 | 0.88 | 0.47 | 0.61 | 0.70 | 15 of 32 | 2 |
| logreg patients | ELK | 0.81 | 0.90 | 0.95 | 0.93 | 0.83 | 38 of 40 | 4 |
| logreg patients | RTK | 0.90 | 0.75 | 0.86 | 0.80 | 0.88 | 6 of 7 | 2 |
| logreg patients | average | 0.81 | 0.85 | 0.76 | 0.78 | 0.80 |  |  |
| random_forest extra | CTK | 0.89 | 0.88 | 0.88 | 0.88 | 0.89 | 28 of 32 | 4 |
| random_forest extra | ELK | 0.85 | 0.95 | 0.88 | 0.91 | 0.82 | 35 of 40 | 2 |
| random_forest extra | RTK | 0.86 | 0.55 | 0.86 | 0.67 | 0.79 | 6 of 7 | 5 |
| random_forest extra | average | 0.87 | 0.79 | 0.87 | 0.82 | 0.83 |  |  |
| random_forest patients | CTK | 0.82 | 0.77 | 0.84 | 0.81 | 0.82 | 27 of 32 | 8 |
| random_forest patients | ELK | 0.85 | 0.97 | 0.78 | 0.86 | 0.77 | 31 of 40 | 1 |
| random_forest patients | RTK | 0.93 | 1.00 | 0.86 | 0.92 | 0.96 | 6 of 7 | 0 |
| random_forest patients | average | 0.86 | 0.91 | 0.83 | 0.86 | 0.85 |  |  |
| svm extra | CTK | 0.72 | 0.74 | 0.62 | 0.68 | 0.72 | 20 of 32 | 7 |
| svm extra | ELK | 0.66 | 0.88 | 0.57 | 0.70 | 0.59 | 23 of 40 | 3 |
| svm extra | RTK | 0.96 | 0.70 | 1.00 | 0.82 | 0.89 | 7 of 7 | 3 |
| svm extra | average | 0.78 | 0.78 | 0.73 | 0.73 | 0.73 |  |  |
| svm patients | CTK | 0.76 | 0.86 | 0.59 | 0.70 | 0.76 | 19 of 32 | 3 |
| svm patients | ELK | 0.54 | 0.78 | 1.00 | 0.88 | 0.52 | 40 of 40 | 11 |
| svm patients | RTK | 0.29 | 0.00 | 0.00 | 0.00 | 0.33 | 0 of 7 | 16 |
| svm patients | average | 0.53 | 0.55 | 0.53 | 0.53 | 0.54 |  |  |
