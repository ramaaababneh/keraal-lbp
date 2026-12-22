# CNN trained on all Keraal groups, tested on unseen group1A patients

9459 weights, 19 signals, mean of 5 networks. Balanced accuracy (0.50 = guessing), 95% interval from drawing patients.

**Quote only `cnn`** (version chosen on the training patients) and `selected`, the current system. The other rows show what each part does; choosing one of them for its score would be choosing on the test patients.

| model | CTK | ELK | RTK | average | average AUC |
|---|---|---|---|---|---|
| majority | 0.37 [0.20-0.50] | 0.50 [0.50-0.50] | 0.50 [0.50-0.50] | 0.46 [0.40-0.50] | 0.46 |
| selected | 0.69 [0.47-0.94] | 0.85 [0.44-0.98] | 0.83 [0.71-0.99] | 0.79 [0.59-0.94] | 0.77 |
| cnn | 0.76 [0.68-0.87] | 0.78 [0.39-0.92] | 0.78 [0.67-0.94] | 0.77 [0.60-0.89] | 0.87 |
| selected+cnn | 0.62 [0.45-0.84] | 0.81 [0.44-0.93] | 0.80 [0.69-0.97] | 0.74 [0.57-0.88] | 0.82 |
| old small cnn | 0.43 [0.31-0.58] | 0.64 [0.27-0.83] | 0.73 [0.56-0.88] | 0.60 [0.49-0.66] | 0.69 |
| cnn patients | 0.61 [0.42-0.82] | 0.83 [0.50-0.94] | 0.62 [0.52-0.71] | 0.69 [0.53-0.78] | 0.82 |
| cnn patients+extra | 0.83 [0.68-0.90] | 0.88 [0.45-0.98] | 0.85 [0.71-0.98] | 0.85 [0.75-0.92] | 0.90 |
| cnn pre+patients | 0.68 [0.49-0.89] | 0.79 [0.50-0.89] | 0.72 [0.65-0.80] | 0.73 [0.58-0.84] | 0.84 |
| cnn pre+patients+extra | 0.76 [0.68-0.87] | 0.82 [0.44-0.93] | 0.78 [0.67-0.94] | 0.79 [0.67-0.89] | 0.87 |

Differences in the average (same patients drawn for both):

- cnn minus selected: -0.02 [-0.08 to +0.05]
- selected+cnn minus selected: -0.05 [-0.09 to -0.01]
- cnn patients+extra minus cnn patients: +0.16 [+0.05 to +0.26]
- cnn pre+patients minus cnn patients: +0.04 [-0.06 to +0.12]

## What the training patients chose

| exercise | version | steps | CNN preferred to the current system |
|---|---|---|---|
| CTK | pre+patients+extra x5, patients+extra x1 | 500 x4, 200 x2 | 2 of 6 patients |
| ELK | pre+patients+extra x5, patients x1 | 200 x4, 500 x2 | 1 of 6 patients |
| RTK | pre+patients+extra x4, patients+extra x1, pre+patients x1 | 200 x3, 500 x3 | 2 of 6 patients |

## Accuracy per test patient (cnn / selected)

| patient | CTK | ELK | RTK |
|---|---|---|---|
| G1A-R1 | 0.79 / 1.00 | 1.00 / 1.00 | 0.67 / 0.89 |
| G1A-R2 | 0.67 / 0.08 | 0.00 / 0.00 | 1.00 / 1.00 |
| G1A-R3 | 0.56 / 0.78 | 0.33 / 0.33 | 0.50 / 0.50 |
| G1A-R4 | 0.79 / 0.57 | 0.69 / 0.85 | 0.85 / 1.00 |
| G1A-R5 | 1.00 / 1.00 | 1.00 / 1.00 | 0.80 / 0.80 |
| G1A-R6 | 0.70 / 0.80 | 0.89 / 1.00 | 1.00 / 1.00 |

## Good against bad from the same patient

| model | exercise | pairs | correct one scores higher |
|---|---|---|---|
| cnn | CTK | 141 | 0.87 |
| cnn | ELK | 2 | 0.50 |
| cnn | RTK | 18 | 1.00 |
| selected | CTK | 141 | 0.89 |
| selected | ELK | 2 | 0.50 |
| selected | RTK | 18 | 1.00 |

## Precision, recall and F1

Positive = incorrect. Recall = share of the incorrect recordings caught; precision = share of the recordings called incorrect that really are; F1 combines the two. Balanced accuracy = mean of the share of incorrect caught and the share of correct passed (0.50 = guessing). Average = mean of the three exercises.

| model | exercise | balanced accuracy | precision | recall | F1 | F1 macro | incorrect caught | correct called incorrect |
|---|---|---|---|---|---|---|---|---|
| majority | CTK | 0.37 | 0.08 | 0.03 | 0.05 | 0.31 | 1 of 32 | 11 |
| majority | ELK | 0.50 | 0.77 | 1.00 | 0.87 | 0.43 | 40 of 40 | 12 |
| majority | RTK | 0.50 | 0.00 | 0.00 | 0.00 | 0.46 | 0 of 7 | 0 |
| majority | average | 0.46 | 0.28 | 0.34 | 0.31 | 0.40 |  |  |
| selected | CTK | 0.69 | 0.70 | 0.59 | 0.64 | 0.70 | 19 of 32 | 8 |
| selected | ELK | 0.85 | 0.93 | 0.95 | 0.94 | 0.86 | 38 of 40 | 3 |
| selected | RTK | 0.83 | 0.71 | 0.71 | 0.71 | 0.83 | 5 of 7 | 2 |
| selected | average | 0.79 | 0.78 | 0.75 | 0.77 | 0.80 |  |  |
| cnn | CTK | 0.76 | 0.74 | 0.72 | 0.73 | 0.76 | 23 of 32 | 8 |
| cnn | ELK | 0.78 | 0.90 | 0.90 | 0.90 | 0.78 | 36 of 40 | 4 |
| cnn | RTK | 0.78 | 0.45 | 0.71 | 0.56 | 0.72 | 5 of 7 | 6 |
| cnn | average | 0.77 | 0.70 | 0.78 | 0.73 | 0.75 |  |  |
| selected+cnn | CTK | 0.62 | 0.62 | 0.47 | 0.54 | 0.62 | 15 of 32 | 9 |
| selected+cnn | ELK | 0.81 | 0.90 | 0.95 | 0.93 | 0.83 | 38 of 40 | 4 |
| selected+cnn | RTK | 0.80 | 0.56 | 0.71 | 0.62 | 0.77 | 5 of 7 | 4 |
| selected+cnn | average | 0.74 | 0.70 | 0.71 | 0.70 | 0.74 |  |  |
| old small cnn | CTK | 0.43 | 0.35 | 0.25 | 0.29 | 0.42 | 8 of 32 | 15 |
| old small cnn | ELK | 0.64 | 0.85 | 0.70 | 0.77 | 0.61 | 28 of 40 | 5 |
| old small cnn | RTK | 0.73 | 0.50 | 0.57 | 0.53 | 0.72 | 4 of 7 | 4 |
| old small cnn | average | 0.60 | 0.57 | 0.51 | 0.53 | 0.58 |  |  |
| cnn patients | CTK | 0.61 | 0.58 | 0.56 | 0.57 | 0.61 | 18 of 32 | 13 |
| cnn patients | ELK | 0.83 | 0.91 | 1.00 | 0.95 | 0.88 | 40 of 40 | 4 |
| cnn patients | RTK | 0.62 | 0.30 | 0.43 | 0.35 | 0.60 | 3 of 7 | 7 |
| cnn patients | average | 0.69 | 0.60 | 0.66 | 0.63 | 0.70 |  |  |
| cnn patients+extra | CTK | 0.83 | 0.83 | 0.78 | 0.81 | 0.83 | 25 of 32 | 5 |
| cnn patients+extra | ELK | 0.88 | 0.95 | 0.93 | 0.94 | 0.87 | 37 of 40 | 2 |
| cnn patients+extra | RTK | 0.85 | 0.50 | 0.86 | 0.63 | 0.77 | 6 of 7 | 6 |
| cnn patients+extra | average | 0.85 | 0.76 | 0.85 | 0.79 | 0.82 |  |  |
| cnn pre+patients | CTK | 0.68 | 0.71 | 0.53 | 0.61 | 0.68 | 17 of 32 | 7 |
| cnn pre+patients | ELK | 0.79 | 0.89 | 1.00 | 0.94 | 0.84 | 40 of 40 | 5 |
| cnn pre+patients | RTK | 0.72 | 0.44 | 0.57 | 0.50 | 0.70 | 4 of 7 | 5 |
| cnn pre+patients | average | 0.73 | 0.68 | 0.70 | 0.68 | 0.74 |  |  |
| cnn pre+patients+extra | CTK | 0.76 | 0.74 | 0.72 | 0.73 | 0.76 | 23 of 32 | 8 |
| cnn pre+patients+extra | ELK | 0.82 | 0.92 | 0.90 | 0.91 | 0.82 | 36 of 40 | 3 |
| cnn pre+patients+extra | RTK | 0.78 | 0.45 | 0.71 | 0.56 | 0.72 | 5 of 7 | 6 |
| cnn pre+patients+extra | average | 0.79 | 0.71 | 0.78 | 0.73 | 0.77 |  |  |
