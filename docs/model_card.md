# Model card: correct or incorrect low back pain exercises from a normal camera

Date: 2026-12-18 (models now also trained on the healthy groups; skeletons of extractor version 5; first version 2026-12-14). Files: `models/keraal_final.joblib` (all six patients) and
`models/without_<patient>.joblib` (the same without one patient, for trying the demo on that patient).

## What it does

Input: a video of one person sitting on a chair, facing the camera, doing one exercise twice:

| code | exercise | the two executions |
|---|---|---|
| CTK | hiding the face, then opening the arms | two openings |
| ELK | flank stretch | one side, then the other |
| RTK | torso rotation | one side, then the other |

Output: *correct*, *incorrect* with one or two sentences saying what to change, or *incomplete* when
there is hardly any movement. In ELK and RTK a note is added when one side was cut short.

Steps: video at 15 frames per second -> BlazePose skeleton (MediaPipe 1.4.0, heavy model) locked onto
the seated person -> split into the two executions -> measurements per execution -> one model per
exercise -> error rules -> message.

## The models

For each exercise, the model type that did best in cross-validation inside the training patients is
used, and each type may be trained on the patients alone or together with the healthy people of
group3 and group2A (`config.FINAL_MODEL = "selected+extra"`). No type was picked by looking at test
results. With all six patients this gives:

| exercise | model in `keraal_final.joblib` | trained on | uses |
|---|---|---|---|
| CTK | random forest | patients + healthy people | all measurements of both executions, including speed and duration |
| ELK | one limit | patients + healthy people | largest side lean |
| RTK | logistic regression | patients only | narrowing of the shoulder line and shortening of the arms in the picture (both show how far the torso turns), wrist height, tilt of the hips |

Lengths are measured in torso lengths **as seen in the picture**. BlazePose depth is not used for size:
with it, one patient's shoulder width differed by 23% between recordings, without it by 5%. Depth does
follow the timing of a torso rotation, but not its size (correlation with the Kinect range 0.1).

## Training data

Keraal dataset, group 1A: 250 recordings, 6 patients (3 Brest, 3 Roscoff). Two physicians rated every
recording. The model is trained on the 168 recordings both call correct or both call incorrect:

| | correct | incorrect |
|---|---|---|
| CTK | 39 | 32 |
| ELK | 12 (9 from one patient) | 40 (39 from three patients) |
| RTK | 38 | 7 (from two patients) |

Not used for training: 52 recordings the physicians disagree on and 30 that at least one of them calls
incomplete or motionless.

Added for CTK and ELK (and wherever the training patients choose it): group3, 3 healthy people acting out each
error and correct movements (539 recordings, 135 correct), and group2A, 6 healthy adults rated by the physicians
(43 recordings). Inside each group correct and incorrect weigh the same, so the group says nothing about the label;
group3 as a whole weighs at most as much as the patients. They are never tested.

## Results on unseen patients

Leave-one-patient-out: each patient is judged by a model trained, and chosen, on the other five.
Balanced accuracy, 0.50 = guessing. Brackets: 95% interval from drawing patients with replacement.

| | CTK | ELK | RTK | average |
|---|---|---|---|---|
| this system | 0.75 [0.54-0.96] | 0.89 [0.47-1.00] | 0.95 [0.83-1.00] | **0.86 [0.74-0.94]** |
| the same, patients only (until 2026-12-18) | 0.69 [0.47-0.94] | 0.85 [0.44-0.98] | 0.83 [0.71-0.99] | 0.79 [0.59-0.94] |
| always the more common answer | 0.37 | 0.50 | 0.50 | 0.46 |

The gain from the healthy groups is +0.07 [-0.01 to +0.19]: probably real, not proven. Most of it comes from few
recordings (ELK R2: 1; RTK R3: 4; CTK R4: 14). It was tested with a design fixed before any patient was scored
(`results/extra_summary.md`). This 0.86 is **not** the withdrawn 0.86 of 2026-12-14, which came from errors since
fixed. Some single model types score higher in the comparison. They are not quoted as the
result, because choosing one for that reason would be choosing on the test patients. The figure may still
be slightly high: some measurement settings were chosen with all six patients in view (see Limits).

**Other label rules.** Consensus (both physicians agree) is the rule in use, as the supervisor asked. For
comparison only, the same procedure with the other two rules (`results/extra_rules.md`, 2026-12-22):

| label rule | group1A recordings | CTK | ELK | RTK | average |
|---|---|---|---|---|---|
| consensus (in use) | 168 | 0.75 | 0.89 | 0.95 | **0.86** |
| strict: incorrect if either says so | 220 | 0.81 | 0.86 | 0.74 | 0.80 |
| physician A alone | 220 | 0.86 | 0.93 | 0.87 | 0.89 |

The result does not hinge on the rule (0.80 to 0.89), and the healthy groups help under every rule (+0.05 to
+0.08). Strict is lowest because the stricter physician B's extra "incorrect" calls are the hardest cases.

**Good against bad from the same patient.** Of all pairs of one correct and one incorrect recording of the
same patient, how often does the correct one score higher (0.50 = guessing)? This cannot be explained by
differences between patients. (The same for the system with and without the healthy groups.)

| | pairs | patients | correct one scores higher |
|---|---|---|---|
| CTK | 141 | 6 | 0.89 (below 0.001 by chance) |
| RTK | 18 | 1 | 1.00 (about 0.01 by chance) |
| ELK | 2 | 1 | too few pairs to say |

So the CTK model does see the difference within a person; part of its errors come from one pass mark that
does not suit everybody. For ELK nobody can tell yet whether the score is more than telling patients apart.

**Stability.** With five random seeds the average stayed between 0.78 and 0.80 (2026-12-14, not repeated since).

**Tried and not used** (all on the skeletons of 2026-12-14; decided by rules set before looking at the test scores, or because it did not help):

- Averaging all models: 0.85 to 0.86 on the test patients, but the training patients preferred it in none of
  16 folds. A candidate to test on new patients.
- Judging a CTK recording against one correct example of the same patient: 0.65 instead of 0.71.
- Correcting our elbow angles towards the Kinect: hardly better on unseen patients.

**CNN trained on all Keraal groups (Phase 12, 2026-12-18).** One small network for the three exercises,
trained on the other five patients plus the healthy groups (group3, group2A), with the training version chosen
on the training patients. Design fixed before any patient was scored. `results/cnn_summary.md`.

| | CTK | ELK | RTK | average |
|---|---|---|---|---|
| CNN | 0.76 [0.68-0.87] | 0.78 [0.39-0.92] | 0.78 [0.67-0.94] | 0.77 [0.60-0.89] |
| the system then (patients only) | 0.69 | 0.85 | 0.83 | 0.79 |
| this system (with healthy groups) | 0.75 | 0.89 | 0.95 | 0.86 |

Not better (difference -0.02 [-0.08 to +0.05]), and less stable: with other random seeds 0.77 and 0.71. It is
better on CTK, mainly patient R2 (0.67 against 0.08), and worse on ELK and RTK. Over all six patients the
present models rank recordings better in every exercise, so it is not used. The healthy groups
clearly help the CNN (+0.10 to +0.16 against the patients alone); pre-training on unlabelled movements does not.

Error messages (physician A's error types, unseen patients):

| message | found | false alarm on correct recordings |
|---|---|---|
| CTK raise your arms higher | 89% of 18 | 13% |
| CTK keep your elbows at 90 degrees | 62% of 13 | 23% |
| ELK lean further to the side | 95% of 40 | 17% |
| RTK turn further | 100% of 6 | 5% |

CTK "arms too low" against "elbows not at 90 degrees": balanced accuracy 0.87 on 31 recordings.
The other errors have no or one example, so their rules are untested.

Precision, recall and F1 of every model (positive = incorrect), with the counts behind them: `results/extra_summary.md` (the system in use and every model with and without the healthy groups), `results/evaluation_summary.md` (patients only, with DTW) and `results/cnn_summary.md` (the CNN), all three laid out for readers outside the project (short answer, small tables, details at the end); the section "Precision, recall and F1" at the end of `results/sequence_summary.md`, `results/baseline_summary.txt` (the first comparison) and, for the error messages, `results/feedback_summary.md`; computed for every model by `scores()` in `src/evaluate.py` (2026-12-22). The system in use: precision 0.80, recall 0.85, F1 0.81, F1 macro 0.83 (average of the three exercises).

Full tables: `results/evaluation_summary.md`, `results/feedback_summary.md`, `results/sequence_summary.md`.

## Limits

- **Six patients.** One unusual patient changes the numbers a lot; see the wide intervals.
- **Patient and label go together.** In 10 of the 18 patient-exercise pairs all recordings have the
  same label. This is strongest for ELK: it mostly tests whether the patients who lean are told apart
  from those who do not, not whether good and bad tries of one person are told apart.
- **The physicians disagree** on correct or incorrect in 52 of 220 complete recordings. No model can
  be more certain than its labels. On those recordings this system sides with physician A in 62% and
  with the stricter physician B in 38%.
- **Whole patients can go wrong.** For CTK, 11 of the 12 recordings of patient R2 are misjudged when the
  system has not seen that patient: incorrect movements are called correct. The skeletons are not the
  cause (the Kinect shows the same movement). This patient opens the elbows too wide, an error the other
  five rarely make: 9 of the 13 such recordings are theirs. More patients are needed to learn it.
- **Choices made on all six patients.** Kinect data of all six patients (not their labels) was used to
  choose the pose settings, the split signal and the RTK measurements. Which measurements belong to
  which error comes from the written definitions, but results were seen while the list was finalised. The idea
  for the cut-short check came from the incomplete recordings of all patients (its limit is learned from
  training patients only). The body-size fix of 2026-12-14 was chosen without labels or scores.
- **Incomplete movements are only partly caught.** Of the 21 recordings both physicians call incomplete or
  motionless, 12 are told so, mostly as a note that one side was cut short. Of the other 9, 4 are called
  incorrect and 5 correct. The note also appears on 6 of the 38 correct RTK and 1 of the 12 correct ELK
  recordings, so it does not change the verdict. It is off for CTK (no examples).
- **Live camera.** Tested on 2026-12-18 with a simulated camera (a dataset video played in real time at
  1280x720): the same verdicts as the video file, scores within 0.08. Not yet with a real webcam.
- **Demo.** Run on 18 recordings (one per patient and exercise, model without that patient), it agrees with
  the physicians on 15 (14 before the healthy groups). Its scores match the main analysis within 0.01 (2026-12-18).
- **Filming.** All training videos show one seated patient from the front at about the same distance,
  480x360 pixels, with a blurred face. Other views, standing patients or wide clothes are untested.
- No new patients, other hospitals or healthy people were tested.

## Use

For research and demonstration. It is not a medical device and does not replace a physician or
physiotherapist. Everything runs on the local computer; no video is sent anywhere.

## Rebuild

From the project folder, with the Python 3.11 environment in `.venv`:

```
python src/run_all.py                 (all steps below, in order; --from NAME starts at a later one)

python src/build_manifest.py
python src/extract_blazepose.py       (about 1.5 hours with three copies sharing the work, e.g. --only=-R1-)
python src/build_labels.py
python src/build_splits.py
python src/preprocess_skeletons.py
python src/features.py
python src/evaluate.py
python src/feedback.py
python src/sequence_model.py
python src/final_model.py
python src/self_check.py              (measurements behave, saved models repeat the reported scores)
```
