# Results

## In short

The system watches a patient doing a low back pain exercise and says **correct** or **incorrect**. It was tested on 6 real patients; each patient was judged by a model that had never seen that patient.

- It finds **85%** of the incorrect exercises (recall 0.85).
- When it says "incorrect", it is right **80%** of the time (precision 0.80).
- Balanced accuracy **0.86** (0.50 = guessing, 1.00 = perfect). With only 6 patients the true value could be anywhere from 0.74 to 0.94.

All numbers are averages of the three exercises (CTK, ELK, RTK).

## The four scores

| score | question it answers |
|---|---|
| recall | Of all incorrect exercises, how many did the system find? |
| precision | When the system said "incorrect", how often was that true? |
| F1 | Recall and precision together in one number. |
| balanced accuracy | Average of "incorrect ones found" and "correct ones passed". The main score, because there are far more of one kind in some exercises. |

## Table 1: the system in use, exercise by exercise

For each exercise the system picks one of the models in Tables 2 and 3, using the training patients only.

| exercise | recordings | incorrect found | correct wrongly called incorrect | balanced accuracy | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| CTK | 71 | 19 of 32 | 4 of 39 | 0.75 | 0.83 | 0.59 | 0.69 |
| ELK | 52 | 38 of 40 | 2 of 12 | 0.89 | 0.95 | 0.95 | 0.95 |
| RTK | 45 | 7 of 7 | 4 of 38 | 0.95 | 0.64 | 1.00 | 0.78 |
| **Average** | 168 |  |  | 0.86 | 0.80 | 0.85 | 0.81 |

## Table 2: every model, trained on patients and healthy people

Training data: the 5 other patients plus healthy people (group3, group2A).

| model | balanced accuracy | precision | recall | F1 |
|---|---|---|---|---|
| Clinical rule | 0.91 | 0.80 | 0.95 | 0.86 |
| Clinical logistic regression | 0.76 | 0.74 | 0.69 | 0.71 |
| Logistic regression | 0.81 | 0.70 | 0.85 | 0.75 |
| SVM | 0.78 | 0.78 | 0.73 | 0.73 |
| Random forest | 0.87 | 0.79 | 0.87 | 0.82 |
| Gradient boosting | 0.89 | 0.78 | 0.88 | 0.82 |

## Table 3: every model, trained on patients only

Training data: the 5 other patients only.

| model | balanced accuracy | precision | recall | F1 |
|---|---|---|---|---|
| Earlier version of the system (picks among these) | 0.79 | 0.78 | 0.75 | 0.77 |
| Clinical rule | 0.84 | 0.85 | 0.77 | 0.80 |
| Clinical logistic regression | 0.84 | 0.87 | 0.80 | 0.81 |
| Logistic regression | 0.81 | 0.85 | 0.76 | 0.78 |
| SVM | 0.53 | 0.55 | 0.53 | 0.53 |
| Random forest | 0.86 | 0.91 | 0.83 | 0.86 |
| Gradient boosting | 0.82 | 0.80 | 0.75 | 0.78 |
| Majority (always gives the most common answer) | 0.46 | 0.28 | 0.34 | 0.30 |

## The models in one sentence

| model | what it does |
|---|---|
| **System in use** | For each exercise, picks the model below that works best on the training patients, and whether healthy people help. |
| Clinical rule | One measurement and one limit, e.g. "wrists lower than X = incorrect". |
| Clinical logistic regression | Weighs together the few measurements a physician would look at (8-12). |
| Logistic regression | Weighs together all measurements (44-50). |
| SVM | Draws the widest possible border between correct and incorrect, using all measurements. |
| Random forest | 300 decision trees that vote, using all measurements. |
| Gradient boosting | Many small decision trees, each one fixing the mistakes of the ones before. |

---

# Details (for questions)

## Why not take the model with the highest score?

Some single models score higher than the system in use (Table 2). But the test patients must not decide which model is used: that would make the result look better than it really is. The system chooses using the training patients only.

## Did the healthy people help?

Balanced accuracy 0.86 with them, 0.79 without: +0.07. The 95% range of the difference is -0.01 to +0.19, so it is probably a real gain, but with 6 patients not proven.

## Every model, exercise by exercise

*(+ healthy)* = trained on patients and healthy people; *(patients)* = patients only.

### CTK (71 recordings, 32 incorrect)

| model | balanced accuracy | precision | recall | F1 | incorrect found | false alarms |
|---|---|---|---|---|---|---|
| **System in use** | 0.75 | 0.83 | 0.59 | 0.69 | 19 of 32 | 4 of 39 |
| Earlier version of the system | 0.69 | 0.70 | 0.59 | 0.64 | 19 of 32 | 8 of 39 |
| Clinical rule (+ healthy) | 0.90 | 0.88 | 0.91 | 0.89 | 29 of 32 | 4 of 39 |
| Clinical rule (patients) | 0.79 | 0.88 | 0.66 | 0.75 | 21 of 32 | 3 of 39 |
| Clinical logistic regression (+ healthy) | 0.75 | 0.80 | 0.62 | 0.70 | 20 of 32 | 5 of 39 |
| Clinical logistic regression (patients) | 0.66 | 0.81 | 0.41 | 0.54 | 13 of 32 | 3 of 39 |
| Logistic regression (+ healthy) | 0.83 | 0.79 | 0.84 | 0.82 | 27 of 32 | 7 of 39 |
| Logistic regression (patients) | 0.71 | 0.88 | 0.47 | 0.61 | 15 of 32 | 2 of 39 |
| SVM (+ healthy) | 0.72 | 0.74 | 0.62 | 0.68 | 20 of 32 | 7 of 39 |
| SVM (patients) | 0.76 | 0.86 | 0.59 | 0.70 | 19 of 32 | 3 of 39 |
| Random forest (+ healthy) | 0.89 | 0.88 | 0.88 | 0.88 | 28 of 32 | 4 of 39 |
| Random forest (patients) | 0.82 | 0.77 | 0.84 | 0.81 | 27 of 32 | 8 of 39 |
| Gradient boosting (+ healthy) | 0.83 | 0.79 | 0.84 | 0.82 | 27 of 32 | 7 of 39 |
| Gradient boosting (patients) | 0.87 | 0.90 | 0.81 | 0.85 | 26 of 32 | 3 of 39 |
| Majority | 0.37 | 0.08 | 0.03 | 0.05 | 1 of 32 | 11 of 39 |

### ELK (52 recordings, 40 incorrect)

| model | balanced accuracy | precision | recall | F1 | incorrect found | false alarms |
|---|---|---|---|---|---|---|
| **System in use** | 0.89 | 0.95 | 0.95 | 0.95 | 38 of 40 | 2 of 12 |
| Earlier version of the system | 0.85 | 0.93 | 0.95 | 0.94 | 38 of 40 | 3 of 12 |
| Clinical rule (+ healthy) | 0.89 | 0.95 | 0.95 | 0.95 | 38 of 40 | 2 of 12 |
| Clinical rule (patients) | 0.89 | 0.95 | 0.95 | 0.95 | 38 of 40 | 2 of 12 |
| Clinical logistic regression (+ healthy) | 0.81 | 0.92 | 0.88 | 0.90 | 35 of 40 | 3 of 12 |
| Clinical logistic regression (patients) | 0.88 | 0.93 | 1.00 | 0.96 | 40 of 40 | 3 of 12 |
| Logistic regression (+ healthy) | 0.80 | 0.92 | 0.85 | 0.88 | 34 of 40 | 3 of 12 |
| Logistic regression (patients) | 0.81 | 0.90 | 0.95 | 0.93 | 38 of 40 | 4 of 12 |
| SVM (+ healthy) | 0.66 | 0.88 | 0.57 | 0.70 | 23 of 40 | 3 of 12 |
| SVM (patients) | 0.54 | 0.78 | 1.00 | 0.88 | 40 of 40 | 11 of 12 |
| Random forest (+ healthy) | 0.85 | 0.95 | 0.88 | 0.91 | 35 of 40 | 2 of 12 |
| Random forest (patients) | 0.85 | 0.97 | 0.78 | 0.86 | 31 of 40 | 1 of 12 |
| Gradient boosting (+ healthy) | 0.96 | 1.00 | 0.93 | 0.96 | 37 of 40 | 0 of 12 |
| Gradient boosting (patients) | 0.85 | 0.95 | 0.88 | 0.91 | 35 of 40 | 2 of 12 |
| Majority | 0.50 | 0.77 | 1.00 | 0.87 | 40 of 40 | 12 of 12 |

### RTK (45 recordings, 7 incorrect)

| model | balanced accuracy | precision | recall | F1 | incorrect found | false alarms |
|---|---|---|---|---|---|---|
| **System in use** | 0.95 | 0.64 | 1.00 | 0.78 | 7 of 7 | 4 of 38 |
| Earlier version of the system | 0.83 | 0.71 | 0.71 | 0.71 | 5 of 7 | 2 of 38 |
| Clinical rule (+ healthy) | 0.93 | 0.58 | 1.00 | 0.74 | 7 of 7 | 5 of 38 |
| Clinical rule (patients) | 0.83 | 0.71 | 0.71 | 0.71 | 5 of 7 | 2 of 38 |
| Clinical logistic regression (+ healthy) | 0.73 | 0.50 | 0.57 | 0.53 | 4 of 7 | 4 of 38 |
| Clinical logistic regression (patients) | 0.99 | 0.88 | 1.00 | 0.93 | 7 of 7 | 1 of 38 |
| Logistic regression (+ healthy) | 0.81 | 0.40 | 0.86 | 0.55 | 6 of 7 | 9 of 38 |
| Logistic regression (patients) | 0.90 | 0.75 | 0.86 | 0.80 | 6 of 7 | 2 of 38 |
| SVM (+ healthy) | 0.96 | 0.70 | 1.00 | 0.82 | 7 of 7 | 3 of 38 |
| SVM (patients) | 0.29 | 0.00 | 0.00 | 0.00 | 0 of 7 | 16 of 38 |
| Random forest (+ healthy) | 0.86 | 0.55 | 0.86 | 0.67 | 6 of 7 | 5 of 38 |
| Random forest (patients) | 0.93 | 1.00 | 0.86 | 0.92 | 6 of 7 | 0 of 38 |
| Gradient boosting (+ healthy) | 0.86 | 0.55 | 0.86 | 0.67 | 6 of 7 | 5 of 38 |
| Gradient boosting (patients) | 0.75 | 0.57 | 0.57 | 0.57 | 4 of 7 | 3 of 38 |
| Majority | 0.50 | 0.00 | 0.00 | 0.00 | 0 of 7 | 0 of 38 |

## Which model the system picked

Each exercise was tested 6 times (once per patient).

| exercise | picked (times) |
|---|---|
| CTK | Random forest (+ healthy) x4; SVM (patients) x1; Clinical rule (patients) x1 |
| ELK | Clinical rule (+ healthy) x5; Gradient boosting (+ healthy) x1 |
| RTK | Clinical logistic regression (patients) x3; Clinical rule (+ healthy) x2; Random forest (patients) x1 |

## Each patient

Share of the patient's recordings the system in use judged right.

| patient | CTK | ELK | RTK |
|---|---|---|---|
| G1A-R1 | 1.00 | 1.00 | 0.67 |
| G1A-R2 | 0.08 | 1.00 | 1.00 |
| G1A-R3 | 0.78 | 0.33 | 1.00 |
| G1A-R4 | 0.86 | 0.85 | 1.00 |
| G1A-R5 | 1.00 | 1.00 | 0.80 |
| G1A-R6 | 0.80 | 1.00 | 1.00 |

Code names: the system in use is `selected+extra`, the earlier version `selected`. Every score comes from `scores()` in `src/evaluate.py`. Other models (DTW, CNN) are in `results/evaluation_summary.md` and `results/cnn_summary.md`.
