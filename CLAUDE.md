# Keraal LBP rehabilitation assessment — project guide

Read this file, `docs/audit.md` and `docs/work_plan.md` at the start of every session.
Work one phase of `docs/work_plan.md` at a time, then stop and report.

## Goal
Assess low back pain rehab exercises from an ordinary camera: BlazePose skeletons -> movement
measurements (joint angles, trunk lean, torso rotation) -> models trained on physician labels that
say whether each recording is correct and, if not, which error. Tested on unseen patients.
Deliverables: validated model, comparison of ML approaches, demo that gives movement feedback.

## Scope (fixed)
- Data: `data/raw/group1A` ONLY. 250 recordings, 6 patients: R1–R3 (Brest), R4–R6 (Roscoff).
- Exercises: CTK (hiding face / breathing), ELK (flank stretch), RTK (torso rotation).
- Never modify, move or delete anything in `data/raw`. Fix code, not data.
- Everything runs locally on this PC. Do not upload data or videos anywhere.

## Data facts (verified in the audit)
- BlazePose JSON: `{"positions": {"1.0": {"Nose": [x, y, z], ...}}}`, 33 joints, x/y = image
  fractions, z = relative depth, no visibility score. Video size 480x360.
- Skeleton frame rate is **15 fps** (frames / annotated seconds = 15.0). Do not use 30.
- .mp4 container reports 10 fps and frame counts can differ from the skeleton: do not trust it.
- Annotations: `.anvil` files, UTF-16 XML, annotatorA / annotatorB. Tracks: "Global evaluation"
  (Correct | Incorrect | Incomplete | Motionless), "Global error" (type Error1/2/3/Other,
  severity, bodyPart), "Temporal error" (start/end in seconds). Ignore the stray `.anvil` file.
- Error meanings: CTK E1 arms not raised enough, E2 arms not opened wide enough, E3 elbows not
  bent to 90°. ELK E1 non-raised arm not along body, E2 does not lean sideways, E3 lifts buttocks.
  RTK E1 arms not raised to horizontal, E2 does not rotate torso enough, E3 lifts buttocks.
- 7 recordings have broken shipped skeleton files (1–51 frames); excluded until re-extracted.
- Patients do ELK and RTK on both sides: features must be side-invariant.

## Working decisions (provisional until the supervisor answers; record any change here)
- Labels: main rule = consensus (both physicians agree). Also report strict (incorrect if either
  says Incorrect) and annotator-A-only, plus model behaviour on the 61 disputed recordings.
  The rule is one setting in `src/config.py`; never hard-code it elsewhere.
- Error-type labels come from annotator A (A did 98 of 113 temporal annotations).
- Incomplete / Motionless: excluded from training; the demo reports them as "movement incomplete,
  repeat the full movement" using range-of-motion and duration checks.
- Error feedback: CTK Error1-vs-Error3 classifier + rule checks; ELK incorrect = Error2;
  RTK rule checks. Rule thresholds are learned from training folds only.
- Skeletons: extract our own with a pinned MediaPipe version, compare with the shipped ones,
  and train on our own if they agree (the demo must use the same extractor and landmark type).
- Repetitions: assume one exercise execution per recording until Phase 1 checks it.
- Demo: recorded-video input first; camera input is a command-line option for later.
- Report/presentation: use skeleton drawings, not patient video frames, unless the licence allows.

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
- Shared settings (FPS, groups, label rule, paths, seed) live in `src/config.py` only.
- Scripts live in `src/`, run from the project root, e.g. `python src/build_splits.py`.
- Paths: relative, built with pathlib, stored with forward slashes in CSVs.
- Local git only (no remote). Commit after each completed phase with a clear message.
  Do not commit `data/raw/`, `data/extracted/`, `*.npz`, `*.mp4`, `.venv/`, `__pycache__/`, `archive/`.
- Before overwriting pipeline outputs, copy the old ones into `archive/<date>_<phase>/`.
- After each phase: report what changed, before/after numbers, anything surprising, then stop.
- If something in the data contradicts this file, stop and say so instead of working around it.
