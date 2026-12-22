# Precision, recall and F1 of every model

Unseen group1A patients (leave-one-patient-out), label rule `consensus`. Computed by `src/model_metrics.py` from the saved test predictions; nothing is trained again.

- **Positive = incorrect**: the system's job is to catch incorrect exercises.
- **Recall** = of the incorrect recordings, the share caught. **Precision** = of the recordings called incorrect, the share that really are. **F1** combines the two.
- **Balanced accuracy** = mean of the share of incorrect caught and the share of correct passed (0.50 = guessing). It is the headline figure because the exercises are unbalanced (RTK: 7 incorrect of 45).
- **Average** = mean of the three exercises (each exercise counts the same).
- The system in use is the first row. Some single models score higher on these patients; they are not chosen for that reason, because that would be choosing on the test patients. The model and its settings were chosen in every fold by the five training patients only.

## Average of the three exercises

| model | trained on | balanced accuracy | precision | recall | F1 | F1 macro |
|---|---|---|---|---|---|---|
| THE SYSTEM IN USE (chosen per exercise by the training patients) | patients or patients + healthy | 0.86 | 0.80 | 0.85 | 0.81 | 0.83 |
| clinical rule: one measurement and one limit | patients + healthy | 0.91 | 0.80 | 0.95 | 0.86 | 0.88 |
| gradient boosting | patients + healthy | 0.89 | 0.78 | 0.88 | 0.82 | 0.85 |
| random forest, 300 trees | patients + healthy | 0.87 | 0.79 | 0.87 | 0.82 | 0.83 |
| random forest, 300 trees | patients | 0.86 | 0.91 | 0.83 | 0.86 | 0.85 |
| logistic regression on the clinical measurements | patients | 0.84 | 0.87 | 0.80 | 0.81 | 0.84 |
| clinical rule: one measurement and one limit | patients | 0.84 | 0.85 | 0.77 | 0.80 | 0.84 |
| gradient boosting | patients | 0.82 | 0.80 | 0.75 | 0.78 | 0.81 |
| logistic regression on all measurements | patients + healthy | 0.81 | 0.70 | 0.85 | 0.75 | 0.77 |
| logistic regression on all measurements | patients | 0.81 | 0.85 | 0.76 | 0.78 | 0.80 |
| the system before 2026-12-18 (chosen by the training patients) | patients | 0.79 | 0.78 | 0.75 | 0.77 | 0.80 |
| SVM on all measurements | patients + healthy | 0.78 | 0.78 | 0.73 | 0.73 | 0.73 |
| CNN, Phase 12 (deep learning) | chosen by the training patients | 0.77 | 0.70 | 0.78 | 0.73 | 0.75 |
| logistic regression on the clinical measurements | patients + healthy | 0.76 | 0.74 | 0.69 | 0.71 | 0.76 |
| small CNN, Phase 6 (deep learning) | patients | 0.60 | 0.57 | 0.51 | 0.53 | 0.58 |
| DTW: nearest whole movement (comparison only) | patients | 0.55 | 0.55 | 0.51 | 0.49 | 0.51 |
| SVM on all measurements | patients | 0.53 | 0.55 | 0.53 | 0.53 | 0.54 |
| always the more common answer (baseline) | patients | 0.46 | 0.28 | 0.34 | 0.31 | 0.40 |

## CTK: 32 incorrect, 39 correct

| model | trained on | balanced accuracy | precision | recall | F1 | incorrect caught | incorrect missed | correct called incorrect |
|---|---|---|---|---|---|---|---|---|
| THE SYSTEM IN USE (chosen per exercise by the training patients) | patients or patients + healthy | 0.75 | 0.83 | 0.59 | 0.69 | 19 of 32 | 13 | 4 |
| clinical rule: one measurement and one limit | patients + healthy | 0.90 | 0.88 | 0.91 | 0.89 | 29 of 32 | 3 | 4 |
| gradient boosting | patients + healthy | 0.83 | 0.79 | 0.84 | 0.82 | 27 of 32 | 5 | 7 |
| random forest, 300 trees | patients + healthy | 0.89 | 0.88 | 0.88 | 0.88 | 28 of 32 | 4 | 4 |
| random forest, 300 trees | patients | 0.82 | 0.77 | 0.84 | 0.81 | 27 of 32 | 5 | 8 |
| logistic regression on the clinical measurements | patients | 0.66 | 0.81 | 0.41 | 0.54 | 13 of 32 | 19 | 3 |
| clinical rule: one measurement and one limit | patients | 0.79 | 0.88 | 0.66 | 0.75 | 21 of 32 | 11 | 3 |
| gradient boosting | patients | 0.87 | 0.90 | 0.81 | 0.85 | 26 of 32 | 6 | 3 |
| logistic regression on all measurements | patients + healthy | 0.83 | 0.79 | 0.84 | 0.82 | 27 of 32 | 5 | 7 |
| logistic regression on all measurements | patients | 0.71 | 0.88 | 0.47 | 0.61 | 15 of 32 | 17 | 2 |
| the system before 2026-12-18 (chosen by the training patients) | patients | 0.69 | 0.70 | 0.59 | 0.64 | 19 of 32 | 13 | 8 |
| SVM on all measurements | patients + healthy | 0.72 | 0.74 | 0.62 | 0.68 | 20 of 32 | 12 | 7 |
| CNN, Phase 12 (deep learning) | chosen by the training patients | 0.76 | 0.74 | 0.72 | 0.73 | 23 of 32 | 9 | 8 |
| logistic regression on the clinical measurements | patients + healthy | 0.75 | 0.80 | 0.62 | 0.70 | 20 of 32 | 12 | 5 |
| small CNN, Phase 6 (deep learning) | patients | 0.43 | 0.35 | 0.25 | 0.29 | 8 of 32 | 24 | 15 |
| DTW: nearest whole movement (comparison only) | patients | 0.81 | 0.72 | 0.91 | 0.81 | 29 of 32 | 3 | 11 |
| SVM on all measurements | patients | 0.76 | 0.86 | 0.59 | 0.70 | 19 of 32 | 13 | 3 |
| always the more common answer (baseline) | patients | 0.37 | 0.08 | 0.03 | 0.05 | 1 of 32 | 31 | 11 |

## ELK: 40 incorrect, 12 correct

| model | trained on | balanced accuracy | precision | recall | F1 | incorrect caught | incorrect missed | correct called incorrect |
|---|---|---|---|---|---|---|---|---|
| THE SYSTEM IN USE (chosen per exercise by the training patients) | patients or patients + healthy | 0.89 | 0.95 | 0.95 | 0.95 | 38 of 40 | 2 | 2 |
| clinical rule: one measurement and one limit | patients + healthy | 0.89 | 0.95 | 0.95 | 0.95 | 38 of 40 | 2 | 2 |
| gradient boosting | patients + healthy | 0.96 | 1.00 | 0.93 | 0.96 | 37 of 40 | 3 | 0 |
| random forest, 300 trees | patients + healthy | 0.85 | 0.95 | 0.88 | 0.91 | 35 of 40 | 5 | 2 |
| random forest, 300 trees | patients | 0.85 | 0.97 | 0.78 | 0.86 | 31 of 40 | 9 | 1 |
| logistic regression on the clinical measurements | patients | 0.88 | 0.93 | 1.00 | 0.96 | 40 of 40 | 0 | 3 |
| clinical rule: one measurement and one limit | patients | 0.89 | 0.95 | 0.95 | 0.95 | 38 of 40 | 2 | 2 |
| gradient boosting | patients | 0.85 | 0.95 | 0.88 | 0.91 | 35 of 40 | 5 | 2 |
| logistic regression on all measurements | patients + healthy | 0.80 | 0.92 | 0.85 | 0.88 | 34 of 40 | 6 | 3 |
| logistic regression on all measurements | patients | 0.81 | 0.90 | 0.95 | 0.93 | 38 of 40 | 2 | 4 |
| the system before 2026-12-18 (chosen by the training patients) | patients | 0.85 | 0.93 | 0.95 | 0.94 | 38 of 40 | 2 | 3 |
| SVM on all measurements | patients + healthy | 0.66 | 0.88 | 0.57 | 0.70 | 23 of 40 | 17 | 3 |
| CNN, Phase 12 (deep learning) | chosen by the training patients | 0.78 | 0.90 | 0.90 | 0.90 | 36 of 40 | 4 | 4 |
| logistic regression on the clinical measurements | patients + healthy | 0.81 | 0.92 | 0.88 | 0.90 | 35 of 40 | 5 | 3 |
| small CNN, Phase 6 (deep learning) | patients | 0.64 | 0.85 | 0.70 | 0.77 | 28 of 40 | 12 | 5 |
| DTW: nearest whole movement (comparison only) | patients | 0.65 | 0.90 | 0.47 | 0.62 | 19 of 40 | 21 | 2 |
| SVM on all measurements | patients | 0.54 | 0.78 | 1.00 | 0.88 | 40 of 40 | 0 | 11 |
| always the more common answer (baseline) | patients | 0.50 | 0.77 | 1.00 | 0.87 | 40 of 40 | 0 | 12 |

## RTK: 7 incorrect, 38 correct

| model | trained on | balanced accuracy | precision | recall | F1 | incorrect caught | incorrect missed | correct called incorrect |
|---|---|---|---|---|---|---|---|---|
| THE SYSTEM IN USE (chosen per exercise by the training patients) | patients or patients + healthy | 0.95 | 0.64 | 1.00 | 0.78 | 7 of 7 | 0 | 4 |
| clinical rule: one measurement and one limit | patients + healthy | 0.93 | 0.58 | 1.00 | 0.74 | 7 of 7 | 0 | 5 |
| gradient boosting | patients + healthy | 0.86 | 0.55 | 0.86 | 0.67 | 6 of 7 | 1 | 5 |
| random forest, 300 trees | patients + healthy | 0.86 | 0.55 | 0.86 | 0.67 | 6 of 7 | 1 | 5 |
| random forest, 300 trees | patients | 0.93 | 1.00 | 0.86 | 0.92 | 6 of 7 | 1 | 0 |
| logistic regression on the clinical measurements | patients | 0.99 | 0.88 | 1.00 | 0.93 | 7 of 7 | 0 | 1 |
| clinical rule: one measurement and one limit | patients | 0.83 | 0.71 | 0.71 | 0.71 | 5 of 7 | 2 | 2 |
| gradient boosting | patients | 0.75 | 0.57 | 0.57 | 0.57 | 4 of 7 | 3 | 3 |
| logistic regression on all measurements | patients + healthy | 0.81 | 0.40 | 0.86 | 0.55 | 6 of 7 | 1 | 9 |
| logistic regression on all measurements | patients | 0.90 | 0.75 | 0.86 | 0.80 | 6 of 7 | 1 | 2 |
| the system before 2026-12-18 (chosen by the training patients) | patients | 0.83 | 0.71 | 0.71 | 0.71 | 5 of 7 | 2 | 2 |
| SVM on all measurements | patients + healthy | 0.96 | 0.70 | 1.00 | 0.82 | 7 of 7 | 0 | 3 |
| CNN, Phase 12 (deep learning) | chosen by the training patients | 0.78 | 0.45 | 0.71 | 0.56 | 5 of 7 | 2 | 6 |
| logistic regression on the clinical measurements | patients + healthy | 0.73 | 0.50 | 0.57 | 0.53 | 4 of 7 | 3 | 4 |
| small CNN, Phase 6 (deep learning) | patients | 0.73 | 0.50 | 0.57 | 0.53 | 4 of 7 | 3 | 4 |
| DTW: nearest whole movement (comparison only) | patients | 0.18 | 0.03 | 0.14 | 0.05 | 1 of 7 | 6 | 30 |
| SVM on all measurements | patients | 0.29 | 0.00 | 0.00 | 0.00 | 0 of 7 | 7 | 16 |
| always the more common answer (baseline) | patients | 0.50 | 0.00 | 0.00 | 0.00 | 0 of 7 | 7 | 0 |
