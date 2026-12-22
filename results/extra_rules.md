# The present system under the three label rules

Balanced accuracy on unseen group1A patients (0.50 = guessing), 95% interval from drawing patients. **consensus is the rule in use** (`config.LABEL_POLICY`); the other two only show how much the result depends on it. `selected+extra` is the present system, `selected` the patients-only one (0.79). Under each rule the training data, the inner-loop choices and the test labels all follow that rule; group3 has the same label under every rule (from its file names), group2A follows the rule.

| label rule | group1A recordings | model | CTK | ELK | RTK | average |
|---|---|---|---|---|---|---|
| consensus (both physicians agree) | 168 | selected+extra | 0.75 [0.54-0.96] | 0.89 [0.47-1.00] | 0.95 [0.83-1.00] | 0.86 [0.74-0.94] |
| consensus (both physicians agree) | 168 | selected | 0.69 [0.47-0.94] | 0.85 [0.44-0.98] | 0.83 [0.71-0.99] | 0.79 [0.59-0.94] |
| strict (incorrect if either says so) | 220 | selected+extra | 0.81 [0.68-0.93] | 0.86 [0.50-0.99] | 0.74 [0.59-0.86] | 0.80 [0.67-0.89] |
| strict (incorrect if either says so) | 220 | selected | 0.70 [0.53-0.89] | 0.82 [0.50-0.93] | 0.74 [0.59-0.86] | 0.75 [0.60-0.84] |
| A (physician A alone) | 220 | selected+extra | 0.86 [0.71-0.94] | 0.93 [0.80-0.97] | 0.87 [0.72-0.94] | 0.89 [0.82-0.91] |
| A (physician A alone) | 220 | selected | 0.77 [0.66-0.90] | 0.92 [0.78-0.97] | 0.74 [0.58-0.97] | 0.81 [0.70-0.90] |

- consensus: selected+extra minus selected +0.07 [-0.01 to +0.19]
- strict: selected+extra minus selected +0.05 [+0.00 to +0.21]
- A: selected+extra minus selected +0.08 [-0.03 to +0.16]

On the 52 recordings the physicians disagree on (consensus rule, not used for training) the present system sides with physician A in 62% and with physician B in 38%.

## Precision, recall and F1: rule consensus (both physicians agree)

Positive = incorrect. Recall = share of the incorrect recordings caught; precision = share of the recordings called incorrect that really are; F1 combines the two. Balanced accuracy = mean of the share of incorrect caught and the share of correct passed (0.50 = guessing). Average = mean of the three exercises.

| model | exercise | balanced accuracy | precision | recall | F1 | F1 macro | incorrect caught | correct called incorrect |
|---|---|---|---|---|---|---|---|---|
| selected+extra | CTK | 0.75 | 0.83 | 0.59 | 0.69 | 0.75 | 19 of 32 | 4 |
| selected+extra | ELK | 0.89 | 0.95 | 0.95 | 0.95 | 0.89 | 38 of 40 | 2 |
| selected+extra | RTK | 0.95 | 0.64 | 1.00 | 0.78 | 0.86 | 7 of 7 | 4 |
| selected+extra | average | 0.86 | 0.80 | 0.85 | 0.81 | 0.83 |  |  |
| selected | CTK | 0.69 | 0.70 | 0.59 | 0.64 | 0.70 | 19 of 32 | 8 |
| selected | ELK | 0.85 | 0.93 | 0.95 | 0.94 | 0.86 | 38 of 40 | 3 |
| selected | RTK | 0.83 | 0.71 | 0.71 | 0.71 | 0.83 | 5 of 7 | 2 |
| selected | average | 0.79 | 0.78 | 0.75 | 0.77 | 0.80 |  |  |


## Precision, recall and F1: rule strict (incorrect if either says so)

Positive = incorrect. Recall = share of the incorrect recordings caught; precision = share of the recordings called incorrect that really are; F1 combines the two. Balanced accuracy = mean of the share of incorrect caught and the share of correct passed (0.50 = guessing). Average = mean of the three exercises.

| model | exercise | balanced accuracy | precision | recall | F1 | F1 macro | incorrect caught | correct called incorrect |
|---|---|---|---|---|---|---|---|---|
| selected+extra | CTK | 0.81 | 0.83 | 0.80 | 0.81 | 0.81 | 35 of 44 | 7 |
| selected+extra | ELK | 0.86 | 0.96 | 0.88 | 0.92 | 0.81 | 53 of 60 | 2 |
| selected+extra | RTK | 0.74 | 0.80 | 0.59 | 0.68 | 0.75 | 16 of 27 | 4 |
| selected+extra | average | 0.80 | 0.87 | 0.76 | 0.81 | 0.79 |  |  |
| selected | CTK | 0.70 | 0.85 | 0.50 | 0.63 | 0.68 | 22 of 44 | 4 |
| selected | ELK | 0.82 | 0.94 | 0.97 | 0.95 | 0.84 | 58 of 60 | 4 |
| selected | RTK | 0.74 | 0.80 | 0.59 | 0.68 | 0.75 | 16 of 27 | 4 |
| selected | average | 0.75 | 0.86 | 0.69 | 0.75 | 0.76 |  |  |


## Precision, recall and F1: rule A (physician A alone)

Positive = incorrect. Recall = share of the incorrect recordings caught; precision = share of the recordings called incorrect that really are; F1 combines the two. Balanced accuracy = mean of the share of incorrect caught and the share of correct passed (0.50 = guessing). Average = mean of the three exercises.

| model | exercise | balanced accuracy | precision | recall | F1 | F1 macro | incorrect caught | correct called incorrect |
|---|---|---|---|---|---|---|---|---|
| selected+extra | CTK | 0.86 | 0.89 | 0.82 | 0.85 | 0.87 | 31 of 38 | 4 |
| selected+extra | ELK | 0.93 | 0.95 | 0.93 | 0.94 | 0.93 | 38 of 41 | 2 |
| selected+extra | RTK | 0.87 | 0.32 | 1.00 | 0.48 | 0.67 | 7 of 7 | 15 |
| selected+extra | average | 0.89 | 0.72 | 0.91 | 0.76 | 0.82 |  |  |
| selected | CTK | 0.77 | 0.83 | 0.66 | 0.74 | 0.78 | 25 of 38 | 5 |
| selected | ELK | 0.92 | 0.95 | 0.90 | 0.93 | 0.92 | 37 of 41 | 2 |
| selected | RTK | 0.74 | 0.44 | 0.57 | 0.50 | 0.71 | 4 of 7 | 5 |
| selected | average | 0.81 | 0.74 | 0.71 | 0.72 | 0.80 |  |  |

