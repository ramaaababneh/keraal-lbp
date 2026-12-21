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
