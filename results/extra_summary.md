# Results of every model on unseen patients

## How to read this

- **Test:** each of the 6 patients of group1A is left out in turn. The models learn from the other 5 patients (and, where it says *patients + healthy*, also from group3 and group2A) and are then tested on the patient left out. Nothing from the test patient is used for learning or for any choice.
- **Test recordings:** CTK 71 (32 incorrect), ELK 52 (40 incorrect), RTK 45 (7 incorrect); 168 in all. Labels: both physicians agree.
- **What the system has to find: the incorrect recordings** (positive class = incorrect).
- **Balanced accuracy** (main score): the mean of *share of incorrect recordings found* and *share of correct recordings passed*. 0.50 = guessing, 1.00 = perfect. Used because the classes are unbalanced (e.g. RTK has 7 incorrect out of 45).
- **Precision:** of the recordings the model called incorrect, the share that really are incorrect.
- **Recall:** of the incorrect recordings, the share the model found.
- **F1:** precision and recall combined into one number (for the incorrect class). **F1 macro:** the mean of the F1 for incorrect and the F1 for correct.
- **[95% range]:** how far the score could move with other patients (drawing patients again). With 6 patients it is wide.
- **Average:** the mean of the three exercises, so that no exercise counts more than another.
- *patients only* = trained on the 5 training patients; *patients + healthy* = also on group3 (3 healthy people acting out the errors) and group2A (6 healthy adults rated by the physicians).
- All numbers come from one function, `scores()` in `src/evaluate.py`, for every model.

## 1. The system in use

In every fold and for every exercise, the 5 training patients choose the model type, its settings, the decision threshold and whether the healthy people are added (inner cross-validation). The test patient plays no part in these choices. **This is the result to quote.**

| exercise | balanced accuracy [95% range] | precision | recall | F1 | F1 macro | incorrect found | correct called incorrect |
|---|---|---|---|---|---|---|---|
| CTK | 0.75 [0.54-0.96] | 0.83 | 0.59 | 0.69 | 0.75 | 19 of 32 | 4 of 39 |
| ELK | 0.89 [0.47-1.00] | 0.95 | 0.95 | 0.95 | 0.89 | 38 of 40 | 2 of 12 |
| RTK | 0.95 [0.83-1.00] | 0.64 | 1.00 | 0.78 | 0.86 | 7 of 7 | 4 of 38 |
| **Average** | 0.86 [0.74-0.94] | 0.80 | 0.85 | 0.81 | 0.83 |  |  |

### Compared with the patients-only version

The same procedure without the healthy people gave 0.79. Average of the three exercises:

|  | patients-only version | system in use |
|---|---|---|
| balanced accuracy | 0.79 [0.59-0.94] | 0.86 [0.74-0.94] |
| precision | 0.78 | 0.80 |
| recall | 0.75 | 0.85 |
| F1 | 0.77 | 0.81 |
| F1 macro | 0.80 | 0.83 |

Difference in balanced accuracy: +0.07, 95% range -0.01 to +0.19 (the same patients drawn for both). Probably a real gain, but with 6 patients it is not proven.

### What the training patients chose (6 folds per exercise)

| exercise | chosen model (number of folds) |
|---|---|
| CTK | Random forest, patients + healthy (4); SVM (support vector machine), patients only (1); Clinical rule, patients only (1) |
| ELK | Clinical rule, patients + healthy (5); Gradient boosting, patients + healthy (1) |
| RTK | Clinical logistic regression, patients only (3); Clinical rule, patients + healthy (2); Random forest, patients only (1) |

## 2. All models side by side (average of the three exercises)

Each single model was also tested on its own, with its settings and threshold chosen by the training patients. Some single models score higher than the system in use, but **choosing a model because of these test scores would make the result look better than it is**, so they are shown for comparison only. The majority baseline always gives the answer most common in the training data.

| model | training data | balanced accuracy [95% range] | precision | recall | F1 | F1 macro |
|---|---|---|---|---|---|---|
| **System in use** (`selected+extra`) | chosen in each fold | 0.86 [0.74-0.94] | 0.80 | 0.85 | 0.81 | 0.83 |
| Patients-only version (`selected`) | patients only | 0.79 [0.59-0.94] | 0.78 | 0.75 | 0.77 | 0.80 |
| Majority baseline | patients only | 0.46 [0.40-0.50] | 0.28 | 0.34 | 0.30 | 0.40 |
| Clinical rule | patients only | 0.84 [0.68-0.95] | 0.85 | 0.77 | 0.80 | 0.84 |
| Clinical rule | patients + healthy | 0.91 [0.75-0.95] | 0.80 | 0.95 | 0.86 | 0.88 |
| Clinical logistic regression | patients only | 0.84 [0.68-0.96] | 0.87 | 0.80 | 0.81 | 0.84 |
| Clinical logistic regression | patients + healthy | 0.76 [0.55-0.93] | 0.74 | 0.69 | 0.71 | 0.76 |
| Logistic regression | patients only | 0.81 [0.64-0.94] | 0.85 | 0.76 | 0.78 | 0.80 |
| Logistic regression | patients + healthy | 0.81 [0.64-0.90] | 0.70 | 0.85 | 0.75 | 0.77 |
| SVM (support vector machine) | patients only | 0.53 [0.47-0.67] | 0.55 | 0.53 | 0.53 | 0.54 |
| SVM (support vector machine) | patients + healthy | 0.78 [0.61-0.89] | 0.78 | 0.73 | 0.73 | 0.73 |
| Random forest | patients only | 0.86 [0.70-0.97] | 0.91 | 0.83 | 0.86 | 0.85 |
| Random forest | patients + healthy | 0.87 [0.69-0.97] | 0.79 | 0.87 | 0.82 | 0.83 |
| Gradient boosting | patients only | 0.82 [0.68-0.89] | 0.80 | 0.75 | 0.78 | 0.81 |
| Gradient boosting | patients + healthy | 0.89 [0.79-0.95] | 0.78 | 0.88 | 0.82 | 0.85 |

## 3. Each model in detail

Per exercise and for both kinds of training data. *Incorrect found* = recall as counts; *false alarms* = correct recordings called incorrect.

### Clinical rule

One clinical measurement and one cut-off: on the wrong side of the cut-off the recording is called incorrect. The training patients choose the measurement and the cut-off.

| exercise | training data | balanced accuracy [95% range] | precision | recall | F1 | F1 macro | incorrect found | false alarms |
|---|---|---|---|---|---|---|---|---|
| CTK | patients only | 0.79 [0.64-0.95] | 0.88 | 0.66 | 0.75 | 0.79 | 21 of 32 | 3 of 39 |
| CTK | patients + healthy | 0.90 [0.77-0.96] | 0.88 | 0.91 | 0.89 | 0.90 | 29 of 32 | 4 of 39 |
| ELK | patients only | 0.89 [0.47-1.00] | 0.95 | 0.95 | 0.95 | 0.89 | 38 of 40 | 2 of 12 |
| ELK | patients + healthy | 0.89 [0.47-1.00] | 0.95 | 0.95 | 0.95 | 0.89 | 38 of 40 | 2 of 12 |
| RTK | patients only | 0.83 [0.72-0.98] | 0.71 | 0.71 | 0.71 | 0.83 | 5 of 7 | 2 of 38 |
| RTK | patients + healthy | 0.93 [0.82-0.99] | 0.58 | 1.00 | 0.74 | 0.83 | 7 of 7 | 5 of 38 |
| **Average** | patients only | 0.84 [0.68-0.95] | 0.85 | 0.77 | 0.80 | 0.84 |  |  |
| **Average** | patients + healthy | 0.91 [0.75-0.95] | 0.80 | 0.95 | 0.86 | 0.88 |  |  |

### Clinical logistic regression

Logistic regression on the clinical measurements only (CTK 12, ELK 8, RTK 8): each measurement gets a weight, and the weighted sum gives the chance that the recording is correct.

| exercise | training data | balanced accuracy [95% range] | precision | recall | F1 | F1 macro | incorrect found | false alarms |
|---|---|---|---|---|---|---|---|---|
| CTK | patients only | 0.66 [0.51-0.92] | 0.81 | 0.41 | 0.54 | 0.65 | 13 of 32 | 3 of 39 |
| CTK | patients + healthy | 0.75 [0.55-0.95] | 0.80 | 0.62 | 0.70 | 0.75 | 20 of 32 | 5 of 39 |
| ELK | patients only | 0.88 [0.50-1.00] | 0.93 | 1.00 | 0.96 | 0.91 | 40 of 40 | 3 of 12 |
| ELK | patients + healthy | 0.81 [0.36-0.97] | 0.92 | 0.88 | 0.90 | 0.79 | 35 of 40 | 3 of 12 |
| RTK | patients only | 0.99 [0.95-1.00] | 0.88 | 1.00 | 0.93 | 0.96 | 7 of 7 | 1 of 38 |
| RTK | patients + healthy | 0.73 [0.57-0.97] | 0.50 | 0.57 | 0.53 | 0.72 | 4 of 7 | 4 of 38 |
| **Average** | patients only | 0.84 [0.68-0.96] | 0.87 | 0.80 | 0.81 | 0.84 |  |  |
| **Average** | patients + healthy | 0.76 [0.55-0.93] | 0.74 | 0.69 | 0.71 | 0.76 |  |  |

### Logistic regression

The same method on all measurements (CTK 44, ELK 47, RTK 50).

| exercise | training data | balanced accuracy [95% range] | precision | recall | F1 | F1 macro | incorrect found | false alarms |
|---|---|---|---|---|---|---|---|---|
| CTK | patients only | 0.71 [0.55-0.92] | 0.88 | 0.47 | 0.61 | 0.70 | 15 of 32 | 2 of 39 |
| CTK | patients + healthy | 0.83 [0.73-0.92] | 0.79 | 0.84 | 0.82 | 0.83 | 27 of 32 | 7 of 39 |
| ELK | patients only | 0.81 [0.44-0.93] | 0.90 | 0.95 | 0.93 | 0.83 | 38 of 40 | 4 of 12 |
| ELK | patients + healthy | 0.80 [0.36-0.95] | 0.92 | 0.85 | 0.88 | 0.77 | 34 of 40 | 3 of 12 |
| RTK | patients only | 0.90 [0.81-0.99] | 0.75 | 0.86 | 0.80 | 0.88 | 6 of 7 | 2 of 38 |
| RTK | patients + healthy | 0.81 [0.74-0.90] | 0.40 | 0.86 | 0.55 | 0.70 | 6 of 7 | 9 of 38 |
| **Average** | patients only | 0.81 [0.64-0.94] | 0.85 | 0.76 | 0.78 | 0.80 |  |  |
| **Average** | patients + healthy | 0.81 [0.64-0.90] | 0.70 | 0.85 | 0.75 | 0.77 |  |  |

### SVM (support vector machine)

All measurements; looks for the boundary that separates correct from incorrect recordings with the widest margin.

| exercise | training data | balanced accuracy [95% range] | precision | recall | F1 | F1 macro | incorrect found | false alarms |
|---|---|---|---|---|---|---|---|---|
| CTK | patients only | 0.76 [0.55-0.96] | 0.86 | 0.59 | 0.70 | 0.76 | 19 of 32 | 3 of 39 |
| CTK | patients + healthy | 0.72 [0.52-0.92] | 0.74 | 0.62 | 0.68 | 0.72 | 20 of 32 | 7 of 39 |
| ELK | patients only | 0.54 [0.50-1.00] | 0.78 | 1.00 | 0.88 | 0.52 | 40 of 40 | 11 of 12 |
| ELK | patients + healthy | 0.66 [0.18-0.91] | 0.88 | 0.57 | 0.70 | 0.59 | 23 of 40 | 3 of 12 |
| RTK | patients only | 0.29 [0.14-0.44] | 0.00 | 0.00 | 0.00 | 0.33 | 0 of 7 | 16 of 38 |
| RTK | patients + healthy | 0.96 [0.91-1.00] | 0.70 | 1.00 | 0.82 | 0.89 | 7 of 7 | 3 of 38 |
| **Average** | patients only | 0.53 [0.47-0.67] | 0.55 | 0.53 | 0.53 | 0.54 |  |  |
| **Average** | patients + healthy | 0.78 [0.61-0.89] | 0.78 | 0.73 | 0.73 | 0.73 |  |  |

### Random forest

300 decision trees on all measurements, each grown on a random part of the training data; the trees vote.

| exercise | training data | balanced accuracy [95% range] | precision | recall | F1 | F1 macro | incorrect found | false alarms |
|---|---|---|---|---|---|---|---|---|
| CTK | patients only | 0.82 [0.68-0.94] | 0.77 | 0.84 | 0.81 | 0.82 | 27 of 32 | 8 of 39 |
| CTK | patients + healthy | 0.89 [0.79-0.96] | 0.88 | 0.88 | 0.88 | 0.89 | 28 of 32 | 4 of 39 |
| ELK | patients only | 0.85 [0.51-1.00] | 0.97 | 0.78 | 0.86 | 0.77 | 31 of 40 | 1 of 12 |
| ELK | patients + healthy | 0.85 [0.41-1.00] | 0.95 | 0.88 | 0.91 | 0.82 | 35 of 40 | 2 of 12 |
| RTK | patients only | 0.93 [0.88-1.00] | 1.00 | 0.86 | 0.92 | 0.96 | 6 of 7 | 0 of 38 |
| RTK | patients + healthy | 0.86 [0.73-1.00] | 0.55 | 0.86 | 0.67 | 0.79 | 6 of 7 | 5 of 38 |
| **Average** | patients only | 0.86 [0.70-0.97] | 0.91 | 0.83 | 0.86 | 0.85 |  |  |
| **Average** | patients + healthy | 0.87 [0.69-0.97] | 0.79 | 0.87 | 0.82 | 0.83 |  |  |

### Gradient boosting

Small decision trees (depth 3) on all measurements, added one after another, each one correcting the mistakes of the ones before.

| exercise | training data | balanced accuracy [95% range] | precision | recall | F1 | F1 macro | incorrect found | false alarms |
|---|---|---|---|---|---|---|---|---|
| CTK | patients only | 0.87 [0.73-0.93] | 0.90 | 0.81 | 0.85 | 0.87 | 26 of 32 | 3 of 39 |
| CTK | patients + healthy | 0.83 [0.71-0.89] | 0.79 | 0.84 | 0.82 | 0.83 | 27 of 32 | 7 of 39 |
| ELK | patients only | 0.85 [0.41-1.00] | 0.95 | 0.88 | 0.91 | 0.82 | 35 of 40 | 2 of 12 |
| ELK | patients + healthy | 0.96 [0.87-1.00] | 1.00 | 0.93 | 0.96 | 0.92 | 37 of 40 | 0 of 12 |
| RTK | patients only | 0.75 [0.43-0.99] | 0.57 | 0.57 | 0.57 | 0.75 | 4 of 7 | 3 of 38 |
| RTK | patients + healthy | 0.86 [0.76-0.98] | 0.55 | 0.86 | 0.67 | 0.79 | 6 of 7 | 5 of 38 |
| **Average** | patients only | 0.82 [0.68-0.89] | 0.80 | 0.75 | 0.78 | 0.81 |  |  |
| **Average** | patients + healthy | 0.89 [0.79-0.95] | 0.78 | 0.88 | 0.82 | 0.85 |  |  |

## 4. Each test patient

Share of the patient's recordings judged right, system in use / patients-only version.

| patient | CTK | ELK | RTK |
|---|---|---|---|
| G1A-R1 | 1.00 / 1.00 | 1.00 / 1.00 | 0.67 / 0.89 |
| G1A-R2 | 0.08 / 0.08 | 1.00 / 0.00 | 1.00 / 1.00 |
| G1A-R3 | 0.78 / 0.78 | 0.33 / 0.33 | 1.00 / 0.50 |
| G1A-R4 | 0.86 / 0.57 | 0.85 / 0.85 | 1.00 / 1.00 |
| G1A-R5 | 1.00 / 1.00 | 1.00 / 1.00 | 0.80 / 0.80 |
| G1A-R6 | 0.80 / 0.80 | 1.00 / 1.00 | 1.00 / 1.00 |

Other models: DTW and the patients-only results in `results/evaluation_summary.md`, the CNN in `results/cnn_summary.md` and `results/sequence_summary.md`, the error messages in `results/feedback_summary.md`, the three label rules in `results/extra_rules.md`.
