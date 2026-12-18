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
