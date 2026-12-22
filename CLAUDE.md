# Keraal LBP rehabilitation assessment — project guide

Read this file and `docs/handoff.md` (current state, open points, moving to another computer) at the
start of every session; `docs/audit.md` and `docs/work_plan.md` when the background is needed.
All phases (0, 1, 4, 2, 3, 5, 6, 7, 8) were done on 2026-12-14. Results: `docs/model_card.md`.
Since 2026-12-15 the project extends to all Keraal groups and a CNN (phases 9-12 in `docs/work_plan.md`, all done
by 2026-12-18; new-data audit in `docs/audit_v2.md`).
Update `docs/handoff.md` at the end of every working session.

## Goal
Assess low back pain rehab exercises from an ordinary camera: BlazePose skeletons -> movement
measurements (joint angles, trunk lean, torso rotation) -> models trained on physician labels that
say whether each recording is correct and, if not, which error. Tested on unseen patients.
Deliverables: validated model, comparison of ML approaches, demo that gives movement feedback.

## Scope (decided by the owner on 2026-12-15; replaces "group1A only")
All Keraal groups are now in `data/raw`, each with a fixed role:

| group | who | role |
|---|---|---|
| group1A | 6 patients, R1–R3 (Brest), R4–R6 (Roscoff), 250 recordings | **test** (leave-one-patient-out) and training on the other 5 |
| group3 | 3 healthy people acting out errors, 540 recordings | training only |
| group2A | 6 healthy adults with physician labels, 51 recordings | training only |
| group1B, group2B | unlabelled, no person ID | pre-training only, never labels or testing |
| poppyMovements | the coaching robot's movements | not used |

- Only group1A patients are ever tested; headline results stay comparable with the group1A-only 0.79.
- Whether group3 / group2A / pre-training are used is decided on the training patients (inner loop),
  never by test scores.
- group1B may contain the group1A patients and the audit could not rule it out, so it is NOT used
  (pre-training uses group2B). Only the owner can change this, accepting the risk.
- In code: `config.ROLE`. `splits.csv` holds group1A only (the phase 2-8 models read it, unchanged);
  `splits_all.csv` holds every group with its role. `config.EXTRACT_GROUPS` says which videos are extracted.
- Exercises: CTK (hiding face / breathing), ELK (flank stretch), RTK (torso rotation).
- Never modify, move or delete anything in `data/raw`. Fix code, not data.
- Everything runs locally on this PC. Do not upload data or videos anywhere. The only exception is the git
  repository on GitHub (see Conventions): it holds what git tracks, never the files that `.gitignore` excludes.

## Data facts (verified in the audit)
- BlazePose JSON: `{"positions": {"1.0": {"Nose": [x, y, z], ...}}}`, 33 joints, x/y = image
  fractions, z = relative depth, no visibility score. Video size 480x360.
- Recordings are **15 fps**. Video, Kinect and OpenPose all have 15 x annotated seconds frames.
  Do not use 30. The .mp4 container *label* says 10 fps and is wrong; the video frame count is right.
- Shipped BlazePose files are unreliable: frames were dropped and the rest renumbered
  (61 recordings lack more than 2 s; 43 of the 163 included; 41 of those from Roscoff, 33 correct),
  so their timing cannot be trusted. Our own extraction (Phase 4) replaces them.
- In 32 recordings the shipped BlazePose and OpenPose skeletons are in different places
  (`results/skeleton_check.csv`, mostly R4). Settled in Phase 4: either one can be wrong. Shipped
  BlazePose often follows a second person at the image edge; OpenPose often locks onto a fixed spot
  (0.64, 0.28) in R4. Our own skeletons are on the patient (checked by the user on overlay images).
- The shipped BlazePose files are mirrored left-right compared with the video; OpenPose matches it.
- The videos have an **orange skeleton drawn on the patient**. It makes MediaPipe lose the patient and
  mix up left and right, so `extract_blazepose.py` paints it over in memory. The demo's videos have none.
- Faces are blurred in the videos. Wrists are unreliable while the hands are at the face (CTK).
- BlazePose (shipped and ours) swaps left and right in some frames; `fix_sides()` corrects this
  because patients face the camera. The shipped ELK R1 files are badly affected.
- Some R4/R5 videos have blank (flat grey) frames, about one in 12; nobody can be found there.
- Annotations: `.anvil` files, UTF-16 XML, annotatorA / annotatorB. Tracks: "Global evaluation"
  (Correct | Incorrect | Incomplete | Motionless), "Global error" (type Error1/2/3/Other,
  severity, bodyPart), "Temporal error" (start/end in seconds). Ignore the stray `.anvil` file.
- Error meanings: CTK E1 arms not raised enough, E2 arms not opened wide enough, E3 elbows not
  bent to 90°. ELK E1 non-raised arm not along body, E2 does not lean sideways, E3 lifts buttocks.
  RTK E1 arms not raised to horizontal, E2 does not rotate torso enough, E3 lifts buttocks.
- 7 recordings have broken shipped skeleton files (1–51 frames); excluded until re-extracted.
  Keep the 60-frame minimum until then (a 51-frame file must not slip back in under 15 fps).
- New groups (`docs/audit_v2.md`, 2026-12-15): 15 fps everywhere; G1B, G2A and G2B are like G1A
  (480x360, drawn skeleton). G3 is 960x540, has NO drawn skeleton, and lasts about 14 s, still with two
  executions. G3 labels are in the file name: session T1/T2/T3 = Error1/2/3 plus 5 correct each;
  B1/B2/B3 = left / right / both arms. 24 videos are unreadable (18 G1B, 5 G2B, G3 RTK-P1T1-E1B3-0).
  Whether G1B contains the G1A patients cannot be settled (no copies; body sizes too weak).
- **Each recording contains two executions**: CTK two arm openings; ELK and RTK one side, then
  the other. The physician label covers the whole recording (both executions).

## Working decisions (record any change here)
- Settled by the owner on 2026-12-15: labels = consensus (both physicians agree), final. The data is
  from the official Keraal site and the owner sees no licence restriction. There are no grading details,
  so nothing is waited for from the supervisor.
- Labels: main rule = consensus (both physicians agree). Also report strict (incorrect if either
  says Incorrect) and annotator-A-only, plus model behaviour on the 61 disputed recordings.
  The rule is one setting in `src/config.py`; never hard-code it elsewhere.
- Error-type labels come from annotator A (A did 98 of 113 temporal annotations).
- Incomplete / Motionless: excluded from training; the demo reports them as "movement incomplete,
  repeat the full movement" using range-of-motion and duration checks.
- Error feedback: rule checks (`src/feedback.py`), limits learned from training folds only.
  CTK: arms too low = Error1, otherwise Error3 (a trained classifier was worse than guessing);
  ELK incorrect = Error2; RTK rules.
- Final model: since 2026-12-18 (owner's decision after Phase 13) `FINAL_MODEL = "selected+extra"`: the inner
  loop chooses per exercise the model type AND whether it is trained with group3 + group2A (`src/extra_data.py`;
  `final_model.py` uses `extra_data.fold`). Quote the `selected+extra` row of `results/extra_summary.md`
  (macro .86 [.74-.94]); .79 is the patients-only system it replaced. Before: "selected" (2026-12-14 evening),
  before that `clinical_logreg`. Never switch to a model because its test score is higher.
- Body size: lengths are in torso lengths as seen in the picture, WITHOUT depth (fixed 2026-12-14; old
  outputs in `archive/2026-12-14_before_scale_fix/`). `src/self_check.py` guards this; run it after changes.
- Extractor version 5 (2026-12-16), used for every group: poses with the hips above the shoulders are rejected, and
  the seat is the person nearest to where the Kinect says the patient sits. Version 4 had lost G3 P3 and G2A S2.
  Any change to the extractor means extracting ALL groups again, or the skeletons would give the group away.
- In the new-group check, low wrist correlations in RTK Error1 (arms not raised, so wrists hardly move) and
  "left/right mixed up" in CTK (both arms move alike) are not tracking faults; the one-arm test is 60 of 60 right.
- Pose tracking: `best_pose()` in `src/extract_blazepose.py` is the only routine; the demo uses it too.
- Same-patient pairs (`evaluate.same_patient_pairs`): CTK .89 of 141 pairs, RTK 1.00 of 18 (one patient),
  ELK only 2 pairs, so the ELK score may only tell patients apart. Say so when quoting it.
- Incomplete: "hardly any movement" gives the verdict incomplete. In ELK and RTK, one side cut short
  (`side_ratio`) only adds a note, because it has false alarms; it never changes the verdict.
- Skeletons: train on our own (`data/extracted/`), approved by the user on 2026-12-14. Never mix them
  with the shipped ones: which source a recording came from would give away patient and label.
  The demo must use the same extractor (`src/extract_blazepose.py`) and settings.
- Torso rotation: BlazePose depth gives the timing but not the size of a rotation (checked against
  Kinect). The size is measured by how much the shoulder line narrows and the arms shorten in the
  picture. Where an angle is still used, take the shoulder line alone (hip depth is too noisy).
- Working mode: the user asked on 2026-12-14 to go on through the remaining phases without waiting for
  approval. Still commit and report after each phase. When the user only asks a question, change nothing.
- Executions: split each recording into its two executions, mirror each to one canonical side,
  (`src/features.py`) compute features per execution, then combine them into recording-level features
  (e.g. worse of the two, mean, asymmetry) because labels are per recording.
  If splitting fails for a recording, fall back to side-symmetric features and log it.
- Demo: recorded video or `--camera`; the camera was only tested with a simulated one (no camera here). The owner
  will test a real webcam. `results/extra_summary.md` holds the final system's numbers.
- Tried and dropped: averaging all models (test .85, but the training patients preferred it in 0 of 16
  folds; rule set beforehand; try it on new patients), judging against one correct example of the same
  patient (CTK .65 instead of .71), correcting our elbow angles towards the Kinect (agreement .67 -> .70 on unseen
  patients). CTK R2 fails because 9 of the 13 elbow errors are R2's, not because of bad skeletons.
- CNN (Phase 12, `src/cnn.py`, 2026-12-18): 0.77 against 0.79, seeds 0.71-0.77; not adopted (the training patients
  prefer the present models in every exercise). group3/group2A help it (+0.10 to +0.16), pre-training does not.
  Better on CTK R2 (0.67 vs 0.08). Do not tune it further on these 6 patients: that would be choosing on the test.
- Healthy groups in the present models (Phase 13, `src/extra_data.py`, 2026-12-18): `selected+extra` 0.86 [0.74-0.94]
  vs 0.79, difference +0.07 [-0.01 to +0.19]: adopted by the owner. Do not confuse this 0.86 with the withdrawn
  one of 2026-12-14. Feedback rules (`feedback.py`) are still learned from the patients only.
- The owner decided on 2026-12-18 not to contact the Keraal team.
- Report/presentation: skeleton drawings are preferred; the owner sees no licence limit on video frames.
  Claude still does not open images that show patients (owner's rule).

## Evaluation rules
- Leave-one-patient-out, 6 folds. Nothing from the test patient is used for any fitting
  (scaling, thresholds, feature selection, tuning, rule thresholds).
- Report per exercise plus macro average across exercises; never a single pooled score as headline.
- Confidence intervals: patient-level (cluster) bootstrap, and mean ± SD over folds.
- Hyperparameters and decision thresholds tuned by inner cross-validation on training patients.
- Always include the majority baseline for comparison.

## Conventions
- Python 3.11 in `.venv` (create with `py -3.11 -m venv .venv`). Python 3.14 is also installed: never use it.
- Pin versions in `requirements.txt`. Fixed random seeds.
- Every model's test scores come from `scores()` in `src/evaluate.py` (balanced accuracy, precision, recall, F1,
  F1 macro, AUC, counts; positive = incorrect). The supervisor wants these for every model: a new model
  script uses this function, never its own metric code (owner, 2026-12-22).
- Shared settings (FPS, groups, label rule, paths, seed) live in `src/config.py` only.
- Scripts live in `src/`, run from the project root, e.g. `python src/build_splits.py`.
- Paths: relative, built with pathlib, stored with forward slashes in CSVs.
- Git: since 2026-12-23 (owner's decision) the repository is pushed to GitHub so the supervisor and others can
  read it (before: local git only). Commit after each completed phase with a clear message; push only when the
  owner asks. Do not commit `data/raw/`, `data/extracted/`, `*.npz`, `*.mp4`, `.venv/`, `__pycache__/`, `archive/`,
  `results/camera_tests/` (the owner's webcam tests).
- Before overwriting pipeline outputs, copy the old ones into `archive/<date>_<phase>/`.
- After each phase: report what changed, before/after numbers, anything surprising, then stop.
- If something in the data contradicts this file, stop and say so instead of working around it.
