# Error feedback, tested on unseen patients

Limits are learned from the other five patients. Error types come from physician A; recordings both physicians rated the same way are used.

## Rule checks

Hit: the rule fires on recordings with that error. False alarm: it fires on correct recordings. Precision, recall and F1 (evaluate.scores(), positive = has this error) compare the recordings with that error against the correct ones: recall = hit; precision = of the recordings the rule fires on, the share that have the error.

| exercise | error | measurement | message | hit | false alarm | precision | recall | F1 |
|---|---|---|---|---|---|---|---|---|
| CTK | Error1 | open_arm_angle__worse | Raise your arms higher when you open them. | 89% of 18 | 13% of 39 | 0.76 | 0.89 | 0.82 |
| CTK | Error2 | open_width__worse | Open your arms wider. | 100% of 1 | 18% of 39 | 0.12 | 1.00 | 0.22 |
| CTK | Error3 | open_elbow_off90__worse | Keep your elbows bent at a right angle (90 degrees). | 62% of 13 | 23% of 39 | 0.47 | 0.62 | 0.53 |
| ELK | Error1 | other_arm_angle__worse | Keep the lower arm down, along your body. | no examples | 17% of 12 | - | - | - |
| ELK | Error2 | lean_max__worse | Lean further to the side. | 95% of 40 | 17% of 12 | 0.95 | 0.95 | 0.95 |
| ELK | Error3 | hip_tilt__worse | Keep both buttocks on the chair. | no examples | 75% of 12 | - | - | - |
| RTK | Error1 | low_wrist_height__worse | Lift your arms up to shoulder height. | 0% of 1 | 8% of 38 | 0.00 | 0.00 | 0.00 |
| RTK | Error2 | shoulder_width_min__worse | Turn your upper body further to each side. | 100% of 6 | 5% of 38 | 0.75 | 1.00 | 0.86 |
| RTK | Error3 | hip_tilt__worse | Keep both buttocks on the chair. | no examples | 8% of 38 | - | - | - |

## CTK: arms too low (Error1) or elbows not at 90 degrees (Error3)

Balanced accuracy 0.87 on 31 incorrect recordings (guessing: 0.50).

| physician says | rule says Error1 | rule says Error3 |
|---|---|---|
| Error1 | 16 | 2 |
| Error3 | 2 | 11 |

Right per patient: G1A-R1 7/7, G1A-R2 10/11, G1A-R3 4/7, G1A-R4 4/4, G1A-R5 1/1, G1A-R6 1/1.

| error | precision | recall | F1 |
|---|---|---|---|
| Error1 (arms too low) | 0.89 | 0.89 | 0.89 |
| Error3 (elbows not at 90 degrees) | 0.85 | 0.85 | 0.85 |

## Incomplete movements

Recordings where the patient is told that the movement was incomplete or one side was cut short, by what the physicians said. A side cut short is a note next to the verdict.

| exercise | complete | one says incomplete | both say incomplete |
|---|---|---|---|
| CTK | 0 of 83 | 0 of 1 | 0 of 0 |
| ELK | 5 of 72 | 0 of 1 | 5 of 11 |
| RTK | 8 of 65 | 6 of 7 | 7 of 10 |
