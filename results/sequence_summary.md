# Neural network compared with the feature models

1D-CNN on 11 signals per frame, 1693 weights, mean of 5 networks. Balanced accuracy on unseen patients, 95% interval from drawing patients.

| model | CTK | ELK | RTK | macro average | macro AUC |
|---|---|---|---|---|---|
| majority | 0.37 [0.20-0.50] | 0.50 [0.50-0.50] | 0.50 [0.50-0.50] | 0.46 [0.40-0.50] | 0.46 |
| clinical_rule | 0.79 [0.64-0.95] | 0.89 [0.47-1.00] | 0.83 [0.72-0.98] | 0.84 [0.68-0.95] | 0.91 |
| clinical_logreg | 0.66 [0.51-0.92] | 0.88 [0.50-1.00] | 0.99 [0.95-1.00] | 0.84 [0.68-0.96] | 0.85 |
| logreg | 0.71 [0.55-0.92] | 0.81 [0.44-0.93] | 0.90 [0.81-0.99] | 0.81 [0.64-0.94] | 0.66 |
| svm | 0.76 [0.55-0.96] | 0.54 [0.50-1.00] | 0.29 [0.14-0.44] | 0.53 [0.47-0.67] | 0.57 |
| random_forest | 0.82 [0.68-0.94] | 0.85 [0.51-1.00] | 0.93 [0.88-1.00] | 0.86 [0.70-0.97] | 0.87 |
| boosting | 0.87 [0.73-0.93] | 0.85 [0.41-1.00] | 0.75 [0.43-0.99] | 0.82 [0.68-0.89] | 0.88 |
| dtw_1nn | 0.81 [0.64-0.92] | 0.65 [0.19-0.95] | 0.18 [0.08-0.35] | 0.55 [0.41-0.61] | 0.58 |
| selected | 0.69 [0.47-0.94] | 0.85 [0.44-0.98] | 0.83 [0.71-0.99] | 0.79 [0.59-0.94] | 0.77 |
| cnn | 0.43 [0.31-0.58] | 0.64 [0.27-0.83] | 0.73 [0.56-0.88] | 0.60 [0.49-0.66] | 0.69 |

## Precision, recall and F1

Positive = incorrect. Recall = share of the incorrect recordings caught; precision = share of the recordings called incorrect that really are; F1 combines the two. Balanced accuracy = mean of the share of incorrect caught and the share of correct passed (0.50 = guessing). Average = mean of the three exercises.

| model | exercise | balanced accuracy | precision | recall | F1 | F1 macro | incorrect caught | correct called incorrect |
|---|---|---|---|---|---|---|---|---|
| majority | CTK | 0.37 | 0.08 | 0.03 | 0.05 | 0.31 | 1 of 32 | 11 |
| majority | ELK | 0.50 | 0.77 | 1.00 | 0.87 | 0.43 | 40 of 40 | 12 |
| majority | RTK | 0.50 | 0.00 | 0.00 | 0.00 | 0.46 | 0 of 7 | 0 |
| majority | average | 0.46 | 0.28 | 0.34 | 0.30 | 0.40 |  |  |
| selected | CTK | 0.69 | 0.70 | 0.59 | 0.64 | 0.70 | 19 of 32 | 8 |
| selected | ELK | 0.85 | 0.93 | 0.95 | 0.94 | 0.86 | 38 of 40 | 3 |
| selected | RTK | 0.83 | 0.71 | 0.71 | 0.71 | 0.83 | 5 of 7 | 2 |
| selected | average | 0.79 | 0.78 | 0.75 | 0.77 | 0.80 |  |  |
| cnn | CTK | 0.43 | 0.35 | 0.25 | 0.29 | 0.42 | 8 of 32 | 15 |
| cnn | ELK | 0.64 | 0.85 | 0.70 | 0.77 | 0.61 | 28 of 40 | 5 |
| cnn | RTK | 0.73 | 0.50 | 0.57 | 0.53 | 0.72 | 4 of 7 | 4 |
| cnn | average | 0.60 | 0.57 | 0.51 | 0.53 | 0.58 |  |  |
