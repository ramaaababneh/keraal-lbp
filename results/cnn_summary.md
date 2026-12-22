# Results of the CNN (deep learning)

## In short

The CNN is a deep-learning network that reads the movement curves of the skeleton directly (19 curves, 9459 weights, the average of 5 networks), instead of measurements chosen by us. Each of the 6 patients was tested by networks that had never seen that patient.

- The CNN finds **78%** of the incorrect exercises (recall 0.78).
- When it says "incorrect", it is right **70%** of the time (precision 0.70).
- Balanced accuracy **0.77** (0.50 = guessing, 1.00 = perfect). With only 6 patients the true value could be anywhere from 0.60 to 0.89.

All numbers are averages of the three exercises (CTK, ELK, RTK).

**Not adopted:** the earlier version of the system reached 0.79 on the same test. The system now in use reaches 0.86 (`results/extra_summary.md`). With only 6 patients a deep network has too little to learn from.

## The four scores

| score | question it answers |
|---|---|
| recall | Of all incorrect exercises, how many did the system find? |
| precision | When the system said "incorrect", how often was that true? |
| F1 | Recall and precision together in one number. |
| balanced accuracy | Average of "incorrect ones found" and "correct ones passed". The main score, because there are far more of one kind in some exercises. 0.50 = guessing. |

## Table 1: the CNN, exercise by exercise

| exercise | recordings | incorrect found | correct wrongly called incorrect | balanced accuracy | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| CTK | 71 | 23 of 32 | 8 of 39 | 0.76 | 0.74 | 0.72 | 0.73 |
| ELK | 52 | 36 of 40 | 4 of 12 | 0.78 | 0.90 | 0.90 | 0.90 |
| RTK | 45 | 5 of 7 | 6 of 38 | 0.78 | 0.45 | 0.71 | 0.56 |
| **Average** | 168 |  |  | 0.77 | 0.70 | 0.78 | 0.73 |

## Table 2: every CNN version (average of the three exercises)

| model | balanced accuracy | precision | recall | F1 |
|---|---|---|---|---|
| **CNN** (version picked by the training patients) | 0.77 | 0.70 | 0.78 | 0.73 |
| CNN, patients only | 0.69 | 0.60 | 0.66 | 0.63 |
| CNN, patients + healthy | 0.85 | 0.76 | 0.85 | 0.79 |
| CNN, pre-trained + patients | 0.73 | 0.68 | 0.70 | 0.68 |
| CNN, pre-trained + patients + healthy | 0.79 | 0.71 | 0.78 | 0.73 |
| Old small CNN (first try) | 0.60 | 0.57 | 0.51 | 0.53 |

## Table 3: compared with the other systems

| model | balanced accuracy | precision | recall | F1 |
|---|---|---|---|---|
| **CNN** (version picked by the training patients) | 0.77 | 0.70 | 0.78 | 0.73 |
| Earlier version of the system (patients only) | 0.79 | 0.78 | 0.75 | 0.77 |
| Earlier version or CNN, whichever the training patients prefer | 0.74 | 0.70 | 0.71 | 0.70 |
| Majority (always gives the most common answer) | 0.46 | 0.28 | 0.34 | 0.31 |
| System in use (for comparison) | 0.86 | 0.80 | 0.85 | 0.81 |

## The CNN versions in one sentence

| version | what it means |
|---|---|
| patients only | learns from the 5 training patients only |
| patients + healthy | also from group3 and group2A (healthy people) |
| pre-trained | first learns what the movements look like from group2B (no labels), then from the labelled people |
| version picked | the training patients pick one of these four, and the training length, for each exercise |

---

# Details (for questions)

## Why not take the version with the highest score?

Some versions score higher than the picked one (Table 2). But the test patients must not decide which version is used: that would make the result look better than it really is.

## Differences in balanced accuracy

The same patients drawn for both; 95% range in brackets. A range that contains 0 means no proven difference.

|  | minus | difference |
|---|---|---|
| CNN (version picked by the training patients) | Earlier version of the system (patients only) | -0.02 [-0.08 to +0.05] |
| Earlier version or CNN, whichever the training patients prefer | Earlier version of the system (patients only) | -0.05 [-0.09 to -0.01] |
| CNN, patients + healthy | CNN, patients only | +0.16 [+0.05 to +0.26] |
| CNN, pre-trained + patients | CNN, patients only | +0.04 [-0.06 to +0.12] |

## What the training patients picked

Each exercise was tested 6 times (once per patient).

| exercise | CNN version (times) | training length in steps (times) | CNN preferred to the earlier version |
|---|---|---|---|
| CTK | pre+patients+extra x5; patients+extra x1 | 500 x4; 200 x2 | 2 of 6 patients |
| ELK | pre+patients+extra x5; patients x1 | 200 x4; 500 x2 | 1 of 6 patients |
| RTK | pre+patients+extra x4; patients+extra x1; pre+patients x1 | 200 x3; 500 x3 | 2 of 6 patients |

## Every model, exercise by exercise

### CTK (71 recordings, 32 incorrect)

| model | balanced accuracy | precision | recall | F1 | incorrect found | false alarms |
|---|---|---|---|---|---|---|
| **CNN** (version picked by the training patients) | 0.76 | 0.74 | 0.72 | 0.73 | 23 of 32 | 8 of 39 |
| Earlier version of the system (patients only) | 0.69 | 0.70 | 0.59 | 0.64 | 19 of 32 | 8 of 39 |
| CNN, patients only | 0.61 | 0.58 | 0.56 | 0.57 | 18 of 32 | 13 of 39 |
| CNN, patients + healthy | 0.83 | 0.83 | 0.78 | 0.81 | 25 of 32 | 5 of 39 |
| CNN, pre-trained + patients | 0.68 | 0.71 | 0.53 | 0.61 | 17 of 32 | 7 of 39 |
| CNN, pre-trained + patients + healthy | 0.76 | 0.74 | 0.72 | 0.73 | 23 of 32 | 8 of 39 |
| Old small CNN (first try) | 0.43 | 0.35 | 0.25 | 0.29 | 8 of 32 | 15 of 39 |
| Earlier version or CNN, whichever the training patients prefer | 0.62 | 0.62 | 0.47 | 0.54 | 15 of 32 | 9 of 39 |
| Majority (always gives the most common answer) | 0.37 | 0.08 | 0.03 | 0.05 | 1 of 32 | 11 of 39 |

### ELK (52 recordings, 40 incorrect)

| model | balanced accuracy | precision | recall | F1 | incorrect found | false alarms |
|---|---|---|---|---|---|---|
| **CNN** (version picked by the training patients) | 0.78 | 0.90 | 0.90 | 0.90 | 36 of 40 | 4 of 12 |
| Earlier version of the system (patients only) | 0.85 | 0.93 | 0.95 | 0.94 | 38 of 40 | 3 of 12 |
| CNN, patients only | 0.83 | 0.91 | 1.00 | 0.95 | 40 of 40 | 4 of 12 |
| CNN, patients + healthy | 0.88 | 0.95 | 0.93 | 0.94 | 37 of 40 | 2 of 12 |
| CNN, pre-trained + patients | 0.79 | 0.89 | 1.00 | 0.94 | 40 of 40 | 5 of 12 |
| CNN, pre-trained + patients + healthy | 0.82 | 0.92 | 0.90 | 0.91 | 36 of 40 | 3 of 12 |
| Old small CNN (first try) | 0.64 | 0.85 | 0.70 | 0.77 | 28 of 40 | 5 of 12 |
| Earlier version or CNN, whichever the training patients prefer | 0.81 | 0.90 | 0.95 | 0.93 | 38 of 40 | 4 of 12 |
| Majority (always gives the most common answer) | 0.50 | 0.77 | 1.00 | 0.87 | 40 of 40 | 12 of 12 |

### RTK (45 recordings, 7 incorrect)

| model | balanced accuracy | precision | recall | F1 | incorrect found | false alarms |
|---|---|---|---|---|---|---|
| **CNN** (version picked by the training patients) | 0.78 | 0.45 | 0.71 | 0.56 | 5 of 7 | 6 of 38 |
| Earlier version of the system (patients only) | 0.83 | 0.71 | 0.71 | 0.71 | 5 of 7 | 2 of 38 |
| CNN, patients only | 0.62 | 0.30 | 0.43 | 0.35 | 3 of 7 | 7 of 38 |
| CNN, patients + healthy | 0.85 | 0.50 | 0.86 | 0.63 | 6 of 7 | 6 of 38 |
| CNN, pre-trained + patients | 0.72 | 0.44 | 0.57 | 0.50 | 4 of 7 | 5 of 38 |
| CNN, pre-trained + patients + healthy | 0.78 | 0.45 | 0.71 | 0.56 | 5 of 7 | 6 of 38 |
| Old small CNN (first try) | 0.73 | 0.50 | 0.57 | 0.53 | 4 of 7 | 4 of 38 |
| Earlier version or CNN, whichever the training patients prefer | 0.80 | 0.56 | 0.71 | 0.62 | 5 of 7 | 4 of 38 |
| Majority (always gives the most common answer) | 0.50 | 0.00 | 0.00 | 0.00 | 0 of 7 | 0 of 38 |

## Each patient

Share of the patient's recordings judged right: CNN / earlier version.

| patient | CTK | ELK | RTK |
|---|---|---|---|
| G1A-R1 | 0.79 / 1.00 | 1.00 / 1.00 | 0.67 / 0.89 |
| G1A-R2 | 0.67 / 0.08 | 0.00 / 0.00 | 1.00 / 1.00 |
| G1A-R3 | 0.56 / 0.78 | 0.33 / 0.33 | 0.50 / 0.50 |
| G1A-R4 | 0.79 / 0.57 | 0.69 / 0.85 | 0.85 / 1.00 |
| G1A-R5 | 1.00 / 1.00 | 1.00 / 1.00 | 0.80 / 0.80 |
| G1A-R6 | 0.70 / 0.80 | 0.89 / 1.00 | 1.00 / 1.00 |

## Does it see the movement, or only tell patients apart?

Only pairs of one correct and one incorrect recording of the same patient: how often does the correct one get the higher score? 0.50 = guessing.

| model | exercise | pairs | correct one scores higher |
|---|---|---|---|
| CNN (version picked by the training patients) | CTK | 141 | 0.87 |
| CNN (version picked by the training patients) | ELK | 2 | 0.50 |
| CNN (version picked by the training patients) | RTK | 18 | 1.00 |
| Earlier version of the system (patients only) | CTK | 141 | 0.89 |
| Earlier version of the system (patients only) | ELK | 2 | 0.50 |
| Earlier version of the system (patients only) | RTK | 18 | 1.00 |

## AUC (average of the three exercises)

How well the score ranks incorrect above correct, whatever the threshold (0.50 = guessing).

| model | AUC | F1 macro |
|---|---|---|
| CNN (version picked by the training patients) | 0.87 | 0.75 |
| Earlier version of the system (patients only) | 0.77 | 0.80 |
| CNN, patients only | 0.82 | 0.70 |
| CNN, patients + healthy | 0.90 | 0.82 |
| CNN, pre-trained + patients | 0.84 | 0.74 |
| CNN, pre-trained + patients + healthy | 0.87 | 0.77 |
| Old small CNN (first try) | 0.69 | 0.58 |
| Earlier version or CNN, whichever the training patients prefer | 0.82 | 0.74 |
| Majority (always gives the most common answer) | 0.46 | 0.40 |

Code names: `cnn`, `selected` (earlier version), `selected+cnn`, `cnn <version>`. Every score comes from `scores()` in `src/evaluate.py`.
