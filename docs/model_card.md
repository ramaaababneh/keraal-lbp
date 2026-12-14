# Model card: correct or incorrect low back pain exercises from a normal camera

Date: 2026-12-14. Files: `models/keraal_final.joblib` (all six patients) and
`models/without_<patient>.joblib` (the same without one patient, for trying the demo on that patient).

## What it does

Input: a video of one person sitting on a chair, facing the camera, doing one exercise twice:

| code | exercise | the two executions |
|---|---|---|
| CTK | hiding the face, then opening the arms | two openings |
| ELK | flank stretch | one side, then the other |
| RTK | torso rotation | one side, then the other |

Output: *correct*, *incorrect* with one or two sentences saying what to change, or *incomplete* when
there is hardly any movement.

Steps: video at 15 frames per second -> BlazePose skeleton (MediaPipe 1.4.0, heavy model) locked onto
the seated person -> split into the two executions -> a few measurements per execution -> logistic
regression per exercise -> error rules -> message.

## What it measures

Only what the written error definitions ask for:

| exercise | measurements |
|---|---|
| CTK | arm angle, elbow height, wrist height, opening width and elbow angle while the arms are open |
| ELK | side lean (typical and largest), angle of the lower arm, tilt of the hips |
| RTK | narrowing of the shoulder line and shortening of the arms in the picture (both show how far the torso turns), wrist height, tilt of the hips |

Recording length and speed are left out on purpose: in this data they mostly tell patients apart.

BlazePose depth follows the timing of a torso rotation, but not its size (correlation with the Kinect
range 0.1). The narrowing of the shoulder line does follow it (about 0.6 to 0.7), so RTK uses that.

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

## Results on unseen patients

Leave-one-patient-out: each patient is judged by a model trained on the other five. Balanced accuracy,
0.50 = guessing. Brackets: 95% interval from drawing patients with replacement.

| | CTK | ELK | RTK | average |
|---|---|---|---|---|
| this model | 0.78 [0.64-0.94] | 0.88 [0.50-1.00] | 0.92 [0.83-1.00] | 0.86 [0.68-0.96] |
| cautious estimate | 0.71 [0.53-0.91] | 0.75 [0.42-0.87] | 0.80 [0.69-0.97] | 0.76 [0.59-0.89] |
| always the more common answer | 0.37 | 0.50 | 0.50 | 0.46 |

**Read the first row with care.** The model type was fixed after seeing results on these same six
patients, so it is somewhat optimistic. In the cautious estimate the model type is picked automatically
inside the five training patients. A new patient will probably fall between the two.

Error messages (physician A's error types, unseen patients):

| message | found | false alarm on correct recordings |
|---|---|---|
| CTK raise your arms higher | 89% of 18 | 13% |
| CTK keep your elbows at 90 degrees | 62% of 13 | 23% |
| ELK lean further to the side | 92% of 40 | 17% |
| RTK turn further | 100% of 6 | 5% |

CTK "arms too low" against "elbows not at 90 degrees": balanced accuracy 0.87 on 31 recordings.
The other errors have no or one example, so their rules are untested.

Full tables: `results/evaluation_summary.md`, `results/feedback_summary.md`, `results/sequence_summary.md`.

## Limits

- **Six patients.** One unusual patient changes the numbers a lot; see the wide intervals.
- **Patient and label go together.** In 10 of the 18 patient-exercise pairs all recordings have the
  same label. This is strongest for ELK: it mostly tests whether the patients who lean are told apart
  from those who do not, not whether good and bad tries of one person are told apart.
- **The physicians disagree** on correct or incorrect in 52 of 220 complete recordings. No model can
  be more certain than its labels. On those recordings this model sides with the stricter physician (B)
  in 63%.
- **Choices made on all six patients.** Kinect data of all six patients (not their labels) was used to
  choose the pose settings, the split signal and the RTK measurements. Which measurements belong to
  which error comes from the written definitions, but results were seen while the list was finalised.
- **Incomplete movements are mostly missed.** Only a patient who hardly moves is caught (1 of the 21
  recordings both physicians call incomplete or motionless).
- **Filming.** All training videos show one seated patient from the front at about the same distance,
  480x360 pixels, with a blurred face. Other views, standing patients or wide clothes are untested.
- No new patients, other hospitals or healthy people were tested.

## Use

For research and demonstration. It is not a medical device and does not replace a physician or
physiotherapist. Everything runs on the local computer; no video is sent anywhere.

## Rebuild

From the project folder, with the Python 3.11 environment in `.venv`:

```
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
python src/demo.py --exercise ELK --video my_video.mp4
```
