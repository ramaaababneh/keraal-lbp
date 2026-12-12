# Work plan

One phase per session. At the end of each phase: archive old outputs, commit, report, stop.
Finding numbers (F1–F12) refer to `docs/audit.md`.

## Phase 0 — Setup
- Create `.venv` with `py -3.11 -m venv .venv`; write a pinned `requirements.txt`
  (numpy, pandas, scikit-learn, matplotlib, scipy) and install it.
- `git init` (no remote), add `.gitignore` (see CLAUDE.md), commit the untouched code as "baseline before fixes".
- Copy current `data/processed/` and `results/` to `archive/<date>_baseline/`.
- Report: Python version in the venv, installed packages, commit id.

## Phase 1 — Frame rate, scope, config (F1, F2, F11)
- Create `src/config.py` with: FPS = 15, GROUPS = ["G1A"], LABEL_POLICY = "consensus",
  paths, SEED. Make every script read from it and remove local copies of these values.
- Restrict every step to G1A. Store CSV paths as relative forward-slash paths.
- Recompute temporal error frames and QC flags with 15 fps.
- Re-run: build_manifest, build_labels, build_splits, preprocess_skeletons, train_baselines
  (only the patients-only variant remains meaningful; drop the G2A/G3 variants).
- Repetition check: plot wrist height (CTK), trunk side lean (ELK) and torso rotation (RTK)
  over time for one recording per patient per exercise; save to `results/figures/`;
  state whether each recording shows one execution or several.
- Checks to report: recordings included (expect 163 under consensus); temporal errors ending
  after the last frame (expect 0); how many recordings the length QC flag now marks;
  per-exercise results next to the old patients_only results.

## Phase 2 — Features (F4, F12)
- Detect the active side per recording (ELK: raised arm; RTK: rotation direction) and mirror
  skeletons to one canonical side before computing features.
- Replace left/right features with active-arm / other-arm features where relevant.
- Add duration, range-of-motion and velocity features (computed at 15 fps, before resampling).
- Re-run baselines; report per-exercise change, especially ELK.

## Phase 3 — Honest evaluation (F3, F5, F7, F8, F12)
- New `src/evaluate.py`: per exercise + macro average, balanced accuracy, macro-F1, AUC,
  per-patient table, patient-level bootstrap CI, mean ± SD over folds, majority baseline.
- Inner leave-one-patient-out CV on the 5 training patients for hyperparameters and threshold.
- Run under consensus (main), strict and A-only; score the 61 disputed recordings separately.
- Output `results/evaluation_summary.md` with clear tables.

## Phase 4 — Own BlazePose extraction (F9, F10)
- `src/extract_blazepose.py`: pinned MediaPipe Pose (same model and landmark type the demo will
  use), every G1A video -> `data/extracted/` in the same JSON layout as the shipped files.
- Compare with shipped skeletons: frame counts per video, per-joint agreement after alignment.
- Compare torso rotation from BlazePose with Kinect on the same recordings.
- Recover the 7 broken recordings if extraction works for them.
- Report the comparison and recommend which skeletons to train on; wait for approval to switch.

## Phase 5 — Error feedback (F6)
- CTK: Error1 vs Error3 classifier on recordings labelled incorrect (leave-one-patient-out).
- Rule checks for all three exercises based on the written error definitions
  (e.g. arm elevation, elbow angle, side lean, torso rotation, hip lift), thresholds learned
  from training folds only. ELK incorrect -> Error2 message.
- Plain-English feedback messages per error; evaluate rules against annotator-A error labels.

## Phase 6 — Sequence model
- Small 1D-CNN or GRU (PyTorch, CPU) on the per-frame signals, same folds and evaluation.
- Compare with feature models in one table. A weak result with this little data is a valid finding.

## Phase 7 — Final model and model card
- Pick the model per exercise using inner-CV results only. Retrain on all G1A, save to `models/`.
- Write `docs/model_card.md`: data, labels, evaluation, results, limitations (6 patients,
  label disagreement, patient confounding), intended use.

## Phase 8 — Demo
- `src/demo.py --video <path>` (default) or `--camera <index>` (later).
- MediaPipe live -> resample to 15 fps -> same normalisation -> segment executions -> features
  -> model + rules -> on-screen feedback; save an annotated output video.
- Test on recordings of a patient the saved model was not trained on (use a fold model).
