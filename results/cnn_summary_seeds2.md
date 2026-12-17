# CNN trained on all Keraal groups, tested on unseen group1A patients

9459 weights, 19 signals, mean of 5 networks. Balanced accuracy (0.50 = guessing), 95% interval from drawing patients.

**Quote only `cnn`** (version chosen on the training patients) and `selected`, the current system. The other rows show what each part does; choosing one of them for its score would be choosing on the test patients.

| model | CTK | ELK | RTK | average | average AUC |
|---|---|---|---|---|---|
| majority | 0.37 [0.20-0.50] | 0.50 [0.50-0.50] | 0.50 [0.50-0.50] | 0.46 [0.40-0.50] | 0.46 |
| selected | 0.69 [0.47-0.94] | 0.85 [0.44-0.98] | 0.83 [0.71-0.99] | 0.79 [0.59-0.94] | 0.77 |
| cnn | 0.69 [0.60-0.81] | 0.80 [0.41-0.91] | 0.64 [0.38-0.94] | 0.71 [0.60-0.84] | 0.84 |
| selected+cnn | 0.64 [0.50-0.85] | 0.81 [0.44-0.93] | 0.77 [0.58-1.00] | 0.74 [0.56-0.91] | 0.79 |
| old small cnn | 0.43 [0.31-0.58] | 0.64 [0.27-0.83] | 0.73 [0.56-0.88] | 0.60 [0.49-0.66] | 0.69 |
| cnn patients | 0.58 [0.39-0.78] | 0.84 [0.44-0.97] | 0.64 [0.52-0.79] | 0.68 [0.51-0.82] | 0.84 |
| cnn patients+extra | 0.70 [0.60-0.79] | 0.85 [0.42-0.96] | 0.86 [0.72-0.98] | 0.80 [0.68-0.86] | 0.88 |
| cnn pre+patients | 0.68 [0.48-0.90] | 0.85 [0.47-0.98] | 0.55 [0.48-0.63] | 0.69 [0.59-0.79] | 0.84 |
| cnn pre+patients+extra | 0.74 [0.65-0.86] | 0.80 [0.42-0.92] | 0.64 [0.39-0.94] | 0.73 [0.59-0.86] | 0.85 |

Differences in the average (same patients drawn for both):

- cnn minus selected: -0.08 [-0.19 to +0.05]
- selected+cnn minus selected: -0.05 [-0.10 to +0.01]
- cnn patients+extra minus cnn patients: +0.12 [+0.03 to +0.22]
- cnn pre+patients minus cnn patients: +0.01 [-0.06 to +0.18]

## What the training patients chose

| exercise | version | steps | CNN preferred to the current system |
|---|---|---|---|
| CTK | patients+extra x3, pre+patients+extra x3 | 500 x4, 200 x2 | 3 of 6 patients |
| ELK | pre+patients+extra x3, patients+extra x3 | 200 x6 | 1 of 6 patients |
| RTK | patients+extra x3, pre+patients+extra x2, patients x1 | 500 x5, 200 x1 | 2 of 6 patients |

## Accuracy per test patient (cnn / selected)

| patient | CTK | ELK | RTK |
|---|---|---|---|
| G1A-R1 | 0.64 / 1.00 | 0.77 / 1.00 | 1.00 / 0.89 |
| G1A-R2 | 0.58 / 0.08 | 0.00 / 0.00 | 1.00 / 1.00 |
| G1A-R3 | 0.56 / 0.78 | 0.67 / 0.33 | 0.25 / 0.50 |
| G1A-R4 | 0.86 / 0.57 | 1.00 / 0.85 | 0.77 / 1.00 |
| G1A-R5 | 0.75 / 1.00 | 0.77 / 1.00 | 0.80 / 0.80 |
| G1A-R6 | 0.70 / 0.80 | 0.89 / 1.00 | 0.36 / 1.00 |

## Good against bad from the same patient

| model | exercise | pairs | correct one scores higher |
|---|---|---|---|
| cnn | CTK | 141 | 0.87 |
| cnn | ELK | 2 | 0.50 |
| cnn | RTK | 18 | 1.00 |
| selected | CTK | 141 | 0.89 |
| selected | ELK | 2 | 0.50 |
| selected | RTK | 18 | 1.00 |
