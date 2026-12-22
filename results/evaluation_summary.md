# Results with patients only (earlier version of the system)

## In short

Here every model learns from the patients only: each of the 6 patients is tested in turn, by a model trained on the other 5. The **earlier version of the system** picks, for each exercise, the model that works best on the training patients.

- The earlier version finds **75%** of the incorrect exercises (recall 0.75).
- When it says "incorrect", it is right **78%** of the time (precision 0.78).
- Balanced accuracy **0.79** (0.50 = guessing, 1.00 = perfect). With only 6 patients the true value could be anywhere from 0.59 to 0.94.

All numbers are averages of the three exercises (CTK, ELK, RTK).

The **system now in use** also learns from healthy people and reaches a higher score: see `results/extra_summary.md`.

## The four scores

| score | question it answers |
|---|---|
| recall | Of all incorrect exercises, how many did the system find? |
| precision | When the system said "incorrect", how often was that true? |
| F1 | Recall and precision together in one number. |
| balanced accuracy | Average of "incorrect ones found" and "correct ones passed". The main score, because there are far more of one kind in some exercises. 0.50 = guessing. |

## Table 1: the earlier version, exercise by exercise

| exercise | recordings | incorrect found | correct wrongly called incorrect | balanced accuracy | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| CTK | 71 | 19 of 32 | 8 of 39 | 0.69 | 0.70 | 0.59 | 0.64 |
| ELK | 52 | 38 of 40 | 3 of 12 | 0.85 | 0.93 | 0.95 | 0.94 |
| RTK | 45 | 5 of 7 | 2 of 38 | 0.83 | 0.71 | 0.71 | 0.71 |
| **Average** | 168 |  |  | 0.79 | 0.78 | 0.75 | 0.77 |

## Table 2: every model (average of the three exercises)

| model | balanced accuracy | precision | recall | F1 |
|---|---|---|---|---|
| **Earlier version of the system** (picks among the models below) | 0.79 | 0.78 | 0.75 | 0.77 |
| Clinical rule | 0.84 | 0.85 | 0.77 | 0.80 |
| Clinical logistic regression | 0.84 | 0.87 | 0.80 | 0.81 |
| Logistic regression | 0.81 | 0.85 | 0.76 | 0.78 |
| SVM | 0.53 | 0.55 | 0.53 | 0.53 |
| Random forest | 0.86 | 0.91 | 0.83 | 0.86 |
| Gradient boosting | 0.82 | 0.80 | 0.75 | 0.78 |
| DTW nearest neighbour | 0.55 | 0.55 | 0.51 | 0.49 |
| Majority (always gives the most common answer) | 0.46 | 0.28 | 0.34 | 0.31 |

## The models in one sentence

| model | what it does |
|---|---|
| **Earlier version of the system** | For each exercise, picks the model below that works best on the training patients. |
| Clinical rule | One measurement and one limit, e.g. "wrists lower than X = incorrect". |
| Clinical logistic regression | Weighs together the few measurements a physician would look at (8-12). |
| Logistic regression | Weighs together all measurements (44-50). |
| SVM | Draws the widest possible border between correct and incorrect, using all measurements. |
| Random forest | 300 decision trees that vote, using all measurements. |
| Gradient boosting | Many small decision trees, each one fixing the mistakes of the ones before. |
| DTW nearest neighbour | Compares the movement curve with every training recording and copies the label of the most similar one. |
| Majority (always gives the most common answer) | A reference: no learning at all, so anything useful must beat it. |

---

# Details (for questions)

## Why not take the model with the highest score?

Some single models score higher than the earlier version (Table 2). But the test patients must not decide which model is used: that would make the result look better than it really is. The system chooses using the training patients only.

## Every model, exercise by exercise

### CTK (71 recordings, 32 incorrect)

| model | balanced accuracy | precision | recall | F1 | incorrect found | false alarms |
|---|---|---|---|---|---|---|
| **Earlier version of the system** | 0.69 | 0.70 | 0.59 | 0.64 | 19 of 32 | 8 of 39 |
| Clinical rule | 0.79 | 0.88 | 0.66 | 0.75 | 21 of 32 | 3 of 39 |
| Clinical logistic regression | 0.66 | 0.81 | 0.41 | 0.54 | 13 of 32 | 3 of 39 |
| Logistic regression | 0.71 | 0.88 | 0.47 | 0.61 | 15 of 32 | 2 of 39 |
| SVM | 0.76 | 0.86 | 0.59 | 0.70 | 19 of 32 | 3 of 39 |
| Random forest | 0.82 | 0.77 | 0.84 | 0.81 | 27 of 32 | 8 of 39 |
| Gradient boosting | 0.87 | 0.90 | 0.81 | 0.85 | 26 of 32 | 3 of 39 |
| DTW nearest neighbour | 0.81 | 0.72 | 0.91 | 0.81 | 29 of 32 | 11 of 39 |
| Majority (always gives the most common answer) | 0.37 | 0.08 | 0.03 | 0.05 | 1 of 32 | 11 of 39 |

### ELK (52 recordings, 40 incorrect)

| model | balanced accuracy | precision | recall | F1 | incorrect found | false alarms |
|---|---|---|---|---|---|---|
| **Earlier version of the system** | 0.85 | 0.93 | 0.95 | 0.94 | 38 of 40 | 3 of 12 |
| Clinical rule | 0.89 | 0.95 | 0.95 | 0.95 | 38 of 40 | 2 of 12 |
| Clinical logistic regression | 0.88 | 0.93 | 1.00 | 0.96 | 40 of 40 | 3 of 12 |
| Logistic regression | 0.81 | 0.90 | 0.95 | 0.93 | 38 of 40 | 4 of 12 |
| SVM | 0.54 | 0.78 | 1.00 | 0.88 | 40 of 40 | 11 of 12 |
| Random forest | 0.85 | 0.97 | 0.78 | 0.86 | 31 of 40 | 1 of 12 |
| Gradient boosting | 0.85 | 0.95 | 0.88 | 0.91 | 35 of 40 | 2 of 12 |
| DTW nearest neighbour | 0.65 | 0.90 | 0.47 | 0.62 | 19 of 40 | 2 of 12 |
| Majority (always gives the most common answer) | 0.50 | 0.77 | 1.00 | 0.87 | 40 of 40 | 12 of 12 |

### RTK (45 recordings, 7 incorrect)

| model | balanced accuracy | precision | recall | F1 | incorrect found | false alarms |
|---|---|---|---|---|---|---|
| **Earlier version of the system** | 0.83 | 0.71 | 0.71 | 0.71 | 5 of 7 | 2 of 38 |
| Clinical rule | 0.83 | 0.71 | 0.71 | 0.71 | 5 of 7 | 2 of 38 |
| Clinical logistic regression | 0.99 | 0.88 | 1.00 | 0.93 | 7 of 7 | 1 of 38 |
| Logistic regression | 0.90 | 0.75 | 0.86 | 0.80 | 6 of 7 | 2 of 38 |
| SVM | 0.29 | 0.00 | 0.00 | 0.00 | 0 of 7 | 16 of 38 |
| Random forest | 0.93 | 1.00 | 0.86 | 0.92 | 6 of 7 | 0 of 38 |
| Gradient boosting | 0.75 | 0.57 | 0.57 | 0.57 | 4 of 7 | 3 of 38 |
| DTW nearest neighbour | 0.18 | 0.03 | 0.14 | 0.05 | 1 of 7 | 30 of 38 |
| Majority (always gives the most common answer) | 0.50 | 0.00 | 0.00 | 0.00 | 0 of 7 | 0 of 38 |

## AUC and F1 macro (average of the three exercises)

AUC: how well the model's score ranks incorrect above correct, whatever the threshold (0.50 = guessing). F1 macro: the mean of the F1 for incorrect and the F1 for correct.

| model | AUC | F1 macro |
|---|---|---|
| Earlier version of the system | 0.77 | 0.80 |
| Clinical rule | 0.91 | 0.84 |
| Clinical logistic regression | 0.85 | 0.84 |
| Logistic regression | 0.66 | 0.80 |
| SVM | 0.57 | 0.54 |
| Random forest | 0.87 | 0.85 |
| Gradient boosting | 0.88 | 0.81 |
| DTW nearest neighbour | 0.58 | 0.51 |
| Majority (always gives the most common answer) | 0.46 | 0.40 |

## Each patient (earlier version)

Share of the patient's recordings judged right; in brackets how many were correct / incorrect. Most patients have only one kind per exercise, so a whole patient can go right or wrong at once.

| patient | CTK | ELK | RTK |
|---|---|---|---|
| G1A-R1 | 1.00 (7/7) | 1.00 (0/13) | 0.89 (6/3) |
| G1A-R2 | 0.08 (1/11) | 0.00 (1/0) | 1.00 (3/0) |
| G1A-R3 | 0.78 (2/7) | 0.33 (2/1) | 0.50 (0/4) |
| G1A-R4 | 0.57 (10/4) | 0.85 (0/13) | 1.00 (13/0) |
| G1A-R5 | 1.00 (11/1) | 1.00 (0/13) | 0.80 (5/0) |
| G1A-R6 | 0.80 (8/2) | 1.00 (9/0) | 1.00 (11/0) |
| mean ± SD over patients | 0.71 ± 0.34 | 0.70 ± 0.43 | 0.86 ± 0.20 |

## Does it see the movement, or only tell patients apart?

A score can be high just because patients differ. Here only pairs of one correct and one incorrect recording of the same patient count: how often does the correct one get the higher score? 0.50 = guessing; p = the chance of doing as well with shuffled labels.

| exercise | pairs | patients | correct one scores higher | p |
|---|---|---|---|---|
| CTK | 141 | 6 | 0.89 | below 0.001 |
| ELK | 2 | 1 | 0.50 | too few pairs |
| RTK | 18 | 1 | 1.00 | 0.009 |

## Which model and measurement were picked

Each exercise was tested 6 times (once per patient).

| exercise |  | times |
|---|---|---|
| CTK | model picked | Random forest x4; SVM x1; Clinical rule x1 |
| CTK | measurement of the clinical rule | open_wrist_height__mean x5; open_arm_angle__mean x1 |
| ELK | model picked | Clinical rule x4; Clinical logistic regression x1; Random forest x1 |
| ELK | measurement of the clinical rule | lean_max__mean x4; lean_max__worse x2 |
| RTK | model picked | Clinical logistic regression x3; Clinical rule x2; Random forest x1 |
| RTK | measurement of the clinical rule | arm_length_min__mean x4; shoulder_width_min__mean x1; arm_length_min__worse x1 |

Tests where the training patients could not compare the models (default settings used): RTK G1A-R1, RTK G1A-R3.

## Other label rules (balanced accuracy, earlier version)

The rule in use is: both physicians agree. The other two only show how much the result depends on it. Brackets: 95% range.

| label rule | recordings | CTK | ELK | RTK | average |
|---|---|---|---|---|---|
| consensus (both physicians agree) | 168 | 0.69 [0.47-0.94] | 0.85 [0.44-0.98] | 0.83 [0.71-0.99] | 0.79 [0.59-0.94] |
| strict (incorrect if either says so) | 220 | 0.70 [0.53-0.89] | 0.82 [0.50-0.93] | 0.74 [0.59-0.86] | 0.75 [0.60-0.84] |
| A (physician A alone) | 220 | 0.77 [0.66-0.90] | 0.92 [0.78-0.97] | 0.74 [0.58-0.97] | 0.81 [0.70-0.90] |

## Recordings the physicians disagree on

Not used for training. Share the earlier version calls incorrect, next to the recordings both physicians agree on.

| exercise | both say correct | disputed | both say incorrect |
|---|---|---|---|
| CTK | 21% of 39 | 50% of 12 | 59% of 32 |
| ELK | 25% of 12 | 50% of 20 | 95% of 40 |
| RTK | 5% of 38 | 35% of 20 | 71% of 7 |

On the 52 disputed recordings the earlier version sides with physician A in 54% and with physician B in 46%.

Code names: the earlier version is `selected`. Every score comes from `scores()` in `src/evaluate.py`.
