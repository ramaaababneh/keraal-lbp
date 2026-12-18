# Work plan

One phase per session. At the end of each phase: archive old outputs, commit, report, stop.
Finding numbers (F1–F12) refer to `docs/audit.md`.
Status 2026-12-14: all phases done; results and limits in `docs/model_card.md`. Follow-up the same day:
body-size fix, automatic model choice, check for a side cut short, `self_check.py`, `run_all.py`, README.
Order: 0, 1 (done, commit 33c9d01), 4, 2, 3, 5, 6, 7, 8. Phase 4 moved forward because the
shipped BlazePose files drop frames and may not always follow the patient.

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

## Phase 2 — Executions and features (F4, F12) — run after Phase 4, on our own skeletons
- Split each recording into its two executions (CTK: two arm openings by wrist height;
  ELK: lean to one side then the other; RTK: rotation one way then the other). Use smoothed
  signals and keep the split rule simple; save the split points to a CSV.
- Check the split: success rate per exercise, plus a figure with split points for 3 recordings
  per exercise. Recordings where it fails use side-symmetric features instead (logged).
- Mirror each execution to one canonical side; use active-arm / other-arm features.
- Compute features per execution, then combine to recording level: worse of the two
  (relative to a correct movement), mean, and left-right asymmetry.
- Add duration, range-of-motion and velocity features (at 15 fps, before resampling).
- Re-run baselines; report per-exercise change, especially ELK.

## Phase 3 — Honest evaluation (F3, F5, F7, F8, F12)
- New `src/evaluate.py`: per exercise + macro average, balanced accuracy, macro-F1, AUC,
  per-patient table, patient-level bootstrap CI, mean ± SD over folds, majority baseline.
- Inner leave-one-patient-out CV on the 5 training patients for hyperparameters and threshold.
- Run under consensus (main), strict and A-only; score the 61 disputed recordings separately.
- Output `results/evaluation_summary.md` with clear tables.

## Phase 4 — Own BlazePose extraction (F9, F10) — next
- First settle the skeleton_check question: for 6 flagged recordings (4 R4, 1 R5, 1 R6) and
  2 unflagged ones, draw the shipped BlazePose and the (un-mirrored) OpenPose skeletons on one
  video frame each; save to `results/figures/skeleton_overlay/`. State which skeleton is on the
  patient. View the images locally; do not upload them anywhere.
- `src/extract_blazepose.py`: pinned MediaPipe Pose Landmarker (record the version and model
  file), run on EVERY video frame, one output frame per video frame (no dropping or
  renumbering; mark undetected frames as missing). Output `data/extracted/` in the same JSON
  layout as the shipped files. Use the image (normalised) landmarks and also save visibility.
- Lock onto the patient: allow several detected poses and keep the one closest to that
  patient's usual seat position (median over their recordings), with a consistency check
  between frames. Log recordings where the choice was uncertain.
- Checks: frames = video frames = 15 x annotated seconds for every recording; share of
  missing frames; agreement with shipped BlazePose on recordings where it is complete;
  torso rotation vs Kinect on the same recordings.
- Recover the 7 broken recordings and the 43 with missing frames.
- Report and recommend which skeletons to train on; wait for approval before switching
  the pipeline. Run time on CPU is expected to be long: run it in the background if needed.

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

---

# Extension: all Keraal groups and a CNN (decided 2026-12-15)

Split (fixed by the owner): test only on group1A patients, leave-one-patient-out as before; group3 and
group2A for training only; group1B and group2B (unlabelled) for pre-training only. Baseline to beat:
group1A-only macro balanced accuracy 0.79 (`docs/model_card.md`). Earlier small CNN: 0.63 (0.60 on
the version 5 skeletons).

## Phase 9 — Audit of the new data (read only) — done 2026-12-15, `docs/audit_v2.md`
- Per group: file pairing across modalities, frame rate, picture size, video length, broken files.
- Labels: group2A annotation files, group3 labels in the file names (meaning of B1/B2/B3).
- Two executions per recording? Drawn skeleton on the videos? group1B overlap with group1A patients?
- Output `docs/audit_v2.md`.

## Phase 10 — Settings and scripts for all groups — done 2026-12-15
- Archive the current outputs first. Groups and their roles in `src/config.py` only.
- Manifest, labels and splits for every group; per-group video facts (fps, size).
- group1A results must come out unchanged (`src/self_check.py`).

## Phase 11 — Skeletons for the new videos — done 2026-12-16
- Result: 976 of 990 videos extracted (G1A 250, G3 539, G2A 51, G2B 136); 14 cannot be read.
- The first run (version 4) followed the wrong person or an upside-down pose in G3 P3, G2A S2 and about 10 G2B
  recordings. Version 5 rejects upside-down poses and finds the seat with help from the Kinect. All groups were
  extracted again with it, so that one extractor made all skeletons. Group1A result 0.79 before and after.
- Usable: G3 539 and G2A 43 with labels, G2B 130 for pre-training. Checks: `results/extraction_check_new_summary.txt`.
- The plan was:
- First adapt the extractor: seat per person (G3 P1-P3, G2B none: per recording), 960x540 for G3,
  paint-over step tried with and without on G3. Then add G3, G2A, G2B to `config.EXTRACT_GROUPS`.
- `src/extract_blazepose.py` on G3 (539), G2A (51), G2B (144): about 12 hours, in the background.
  Not G1B (audit N9).
- Same checks as Phase 4: frame counts, missing frames, patient lock-on.

## Phase 12 — CNN — done 2026-12-18 (design fixed before any patient was scored)
- Result (`results/cnn_summary.md`): `cnn` 0.77 [0.60-0.89] against 0.79 for the current system; difference
  -0.02 [-0.08 to +0.05]. Seed sets 1 and 2: 0.77 and 0.71. The CNN is not better; the final system stays.
- Extra data (group3, group2A) helps the CNN in all three seed sets (+0.10 to +0.16); pre-training does not.
- `src/cnn.py`: one small CNN for the three exercises, 19 signals per execution. Only the group3 actors were used
  to try it out (`--dev`, AUC on an unseen actor: CTK .96, ELK .86, RTK .97). Nothing was tuned after that.
- Four training versions: group1A patients only; with group3 and group2A; each with and without pre-training on
  unlabelled movements (group2B, group2A, group3; never group1A). Test: unseen group1A patients, 6 folds.
- The inner loop (training patients only) chooses the version, the training steps and the threshold. The result is
  the row `cnn`, whatever it is; the four versions are shown only to explain it.
- `selected+cnn`: the present automatic choice with the CNN as one more candidate. Compared with 0.79.
- Seed set 0 is the result. Seed sets 1 and 2 only show how much it depends on chance.
- The final system changes only where the training patients prefer the CNN, never because of its test score.

## Phase 13 — Healthy groups for the present models — done 2026-12-18 (design fixed before any patient was scored)
- Result (`results/extra_summary.md`): `selected+extra` 0.86 [0.74-0.94] (CTK .75, ELK .89, RTK .95) against
  `selected` 0.79, repeated exactly. Difference +0.07 [-0.01 to +0.19]. The gain rests on few recordings: ELK R2
  (1 recording), RTK R3 (4), CTK R4 (14). Over all six patients the training patients prefer the extra data for
  CTK and ELK. Adopted by the owner on 2026-12-18: `FINAL_MODEL = "selected+extra"`, saved models retrained.
- Asked by the owner after Phase 12. `src/extra_data.py`: the same measurements for group3 and group2A; every model
  type of `evaluate.py` (not dtw_1nn) trained on the patients only and on patients plus the extra people. Classes
  weigh the same inside every group; group3 weighs at most as much as the patients.
- The inner loop on the training patients chooses (best inner AUC, as before). The result is `selected+extra`,
  whatever it is; `selected` must repeat 0.79. The saved models change only if the training patients prefer it
  over all six patients, never because of the test score.
