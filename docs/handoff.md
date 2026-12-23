# Handoff: where the project stands

For a new Claude session, possibly on another computer, and for the project owner.
Last updated: 2026-12-22. Update this file at the end of every working session.

## Status in short

- 2026-12-15: the owner added all Keraal groups and asked for a CNN. Phases 9 to 12 are done (audit in
  `docs/audit_v2.md`; settings; skeletons; CNN).
- Phase 12 (2026-12-18): the CNN on all groups scores 0.77 [0.60-0.89] against 0.79 for the current system (other
  seeds 0.77, 0.71). Not adopted; the saved models are unchanged. The healthy groups help it a lot (+0.10 to +0.16);
  pre-training does not. Rerun: `.venv\Scripts\python.exe src/cnn.py` (about 15 minutes; `--seed-set 1` for a
  repeat; `--dev` tries it on the group3 actors only). No next step was requested.
- Phase 13 (2026-12-18, asked by the owner): group3 and group2A added to the present models' training:
  0.86 [0.74-0.94] against 0.79 (difference +0.07 [-0.01 to +0.19]). **Adopted by the owner the same day**:
  `config.FINAL_MODEL = "selected+extra"`; saved models, demo and model card switched. Self-check passed; the demo
  on 18 recordings agrees with the physicians on 15 and repeats the tested scores; a simulated webcam gives the
  same verdicts as the video file. Rerun: `src/run_all.py --from extra_data`.
- 2026-12-22, asked by the owner (for questions from the supervisor): the present system under the other two
  label rules, comparison only (consensus stays the rule): strict 0.80, physician A 0.89, consensus 0.86.
  `results/extra_rules.md`; rerun `src/extra_data.py --policy strict`, `--policy A` (about 1 h each),
  then `--rules-report`. Self-check passed afterwards. Since 2026-12-21 the owner has also been going through
  the project step by step in Arabic (steps 1-4 explained so far; nothing changed by that).
- 2026-12-22, asked by the owner for the supervisor: precision, recall and F1 (positive = incorrect) and the counts behind them are now computed for every model by the one shared scoring function `scores()` in `src/evaluate.py` (the owner's choice: no separate script; the supervisor wants these for every model). They are in every `*_results.csv` and in a section "Precision, recall and F1" at the end of the evaluation, extra, cnn and sequence summaries. Rewritten with `--report` from the saved predictions (nothing trained again; `sequence_model.py --report` is new); old figures unchanged, checked. Old files: `archive/2026-12-22_before_metrics_in_scores/`. Also done for every other model: the first comparison (`train_baselines.py`, new `--report`), the error-message rules (`feedback_summary.md`: precision, recall, F1 per rule and for CTK Error1 against Error3), the label-rule comparison (`extra_rules.md`) and the CNN seed repeats. System in use: precision 0.80, recall 0.85, F1 0.81.
- 2026-12-22, asked by the owner (the supervisor found the summaries hard to read): `extra_summary.md`, `evaluation_summary.md` and `cnn_summary.md` (and the CNN seed repeats) now share one simple layout: in short, the four scores in words, small tables, then "Details (for questions)". Shared pieces in `src/evaluate.py` (`MODEL_NAMES`, `score_words`, `exercise_table`, `detail_tables`). Layout only: every `*_results.csv` is identical. Old files: `archive/2026-12-22_before_clearer_summary/`.
- The owner decided not to contact the Keraal team. **Next for the owner: test a real webcam** (README, "Using a
  webcam"). Options listed on 2026-12-18 and not started: volunteers acting out errors like group3, KIMORE,
  lighter pose model, report update.
- Phase 11, finished 2026-12-16: all skeletons were made with extractor version 5 (commit `9ffce41`): G1A 250,
  G3 539, G2A 51, G2B 136. 14 videos cannot be read: 5 G2B do not open, 9 are cut short (8 G2B and
  G3-RTK-P1T1-E1B3-0). The owner left the choice to Claude, who extracted group1A again too, so that all
  groups come from the same extractor.
- Ready for the CNN in `data/processed/splits_all.csv`: 168 group1A (test patients), 539 G3 and 43 G2A
  (training), 130 G2B (pre-training, without labels). group1B stays out (owner, 2026-12-15).
- All phases (0 to 8) and a follow-up review are finished; their results were rerun on the new skeletons.
  `src/self_check.py` passed all 5 checks on 2026-12-16.
- Result on unseen patients (balanced accuracy, 0.50 = guessing), since 2026-12-18: CTK 0.75, ELK 0.89, RTK 0.95,
  average **0.86 [0.74-0.94]** (models also trained on the healthy groups). Patients only: 0.79. New CNN: 0.77.
  The 0.86 of 2026-12-14 was withdrawn (errors since fixed): it is a different figure; say so when quoting.
- `docs/progress_report.pdf` still shows the numbers of 2026-12-14 (0.79): not updated yet.
- Old versions: `archive/2026-12-16_before_extractor_v5/` (skeletons), `archive/2026-12-16_before_v5_results/`.
- The raw data is in `data/raw`: all five groups plus poppyMovements (about 35 GB), checked on 2026-12-15.
- The owner has run the demo on a dataset video. Not tried yet: a video of their own, and a real webcam.

## What to read, in this order

1. `CLAUDE.md`: rules, data facts and decisions (Claude Code loads it by itself).
2. This file.
3. `docs/model_card.md`: the models, results and limits.
4. Only when needed: `docs/audit.md` (the problems found at the start), `docs/work_plan.md` (the phases),
   `README.md` (how to install and use), `docs/progress_report.pdf` (report for the supervisor).

## How the owner likes to work

- Simple, plain English and short answers; short tables are welcome.
- Work on without asking for approval unless it is really necessary; choose the best option and report.
- When they ask a question only, answer it and change nothing.
- If nothing is needed from them, say so plainly.
- Hard limits stay: never change `data/raw`, never upload data or videos, and do not open images that
  show patients (drawings of skeletons are fine).

## How the system works

Video at 15 frames per second -> MediaPipe Pose Landmarker heavy (33 body points) -> split into the two
executions -> clinical measurements -> one model per exercise -> rules that explain the error.
Final models: CTK random forest and ELK one limit on the side lean (both also trained on the healthy groups),
RTK logistic regression (patients only). The choice was
made automatically from the training patients. One recording takes about a minute, nearly all of it
for finding the skeleton.

## Open points

Settled by the owner on 2026-12-15: labels = both physicians agree; no licence restriction (data from the
official Keraal site); no grading details. The owner added all Keraal groups and asked for a CNN: see the
new phases 9-12 in `docs/work_plan.md` and the split in `CLAUDE.md`.

For the owner: test a video of their own and a real webcam; add an author name to the report if wanted.

Waiting on the supervisor (2026-12-22): the owner will ask her about KIMORE (public Kinect + RGB data, 78 people,
5 low back pain exercises; trunk side tilt is like ELK, trunk rotation like RTK, arm lifting only partly like CTK;
standing; clinician scores, not correct/incorrect, so a cut-off must be agreed). If she agrees: training only,
like group3, inner loop decides; audit the data first. Do not download it before the owner says so.

Ideas discussed but **not requested**. Do not start them without a clear request:

| idea | what was said |
|---|---|
| Recognise the exercise automatically | Possible, but choosing it by hand is safer. A warning when the choice does not fit the video is the better first step. |
| Windows app (PySide6) | Feasible. Order: video files, webcam recording with a verdict at the end, faster tracking, live hints. |
| Live hints while holding a position | New work, based on simple measurements. The models judge the whole movement, not one pose. |
| Faster tracking | Track while recording, one pass instead of two, or a lighter pose model. Any change means extracting the training skeletons again and checking the accuracy. |
| Averaging all models | 0.85 on the test patients, but the training patients did not prefer it. Try it only on new patients. |

Already tried and dropped: see "Tried and dropped" in `CLAUDE.md`. Do not repeat these.

## GitHub (since 2026-12-23)

The repository is on GitHub and **public** (the owner's choice, so the link can be sent without invitations):
`https://github.com/ramaaababneh/keraal-lbp` (remote `origin`, branch `main`). Anyone can read everything in it.
It holds only what git tracks; `.gitignore` keeps out the raw data, skeletons, videos, `archive/` and
the owner's webcam tests (`results/camera_tests/`). Check new files before committing them. The owner pushes from their own terminal with
`git -c credential.helper=manager push` (Claude Code's auto mode blocks the push). The commit history shows the
authors' email addresses to everyone with access.

## Moving to another computer

**Copy the whole project folder.** A git clone is not enough: git leaves out the skeletons, the cleaned data,
the pose model and the raw data.

| folder | needed? |
|---|---|
| `src`, `docs`, `models`, `results`, `CLAUDE.md`, `README.md`, `requirements.txt` | yes |
| `data/extracted` (about 550 MB), `data/processed` (34 MB) | yes; extracting again takes hours |
| `.git` (hidden) | yes, it holds the history. Leave it out of copies for other people: it contains the owner's email address. |
| `data/raw` (all groups) | for extracting the new groups and for rebuilding from the videos. If it is already on the other computer, put it back at exactly this path. |
| `archive`, `demo_output` | optional: old results and demo videos |
| `.venv` | no, it does not work on another computer; create it again |

On the new computer, with Python 3.11 installed, in the project folder:

```
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe src/self_check.py
```

All 5 checks should say `ok`. If git complains about "dubious ownership", run the command it prints.

Then open the project folder itself (the one containing `CLAUDE.md`) in VS Code, start Claude Code and say:
**"Read docs/handoff.md and tell me where we are."**
The old chat and Claude's private memory stay on the old computer; what matters from them is in these files.

## Useful commands

```
.venv\Scripts\python.exe src/demo.py --exercise ELK --video my_video.mp4     (or --camera 0)
.venv\Scripts\python.exe src/self_check.py
.venv\Scripts\python.exe src/run_all.py --from preprocess_skeletons
```

For a dataset recording the demo picks the model that has not seen that patient, as long as the file keeps
its original name.

## Changing the supervisor report

The text is in `docs/report_source/content.py`. Use a separate environment outside the project, so that the
pinned one stays clean, with `python-docx==1.2.0` and `pymupdf==2.2`. Microsoft Edge makes the PDF.

```
python docs/report_source/build.py docs/report_source
python docs/report_source/final.py
```

Then copy the new `progress_report.docx` and `.pdf` from `docs/report_source` to `docs`. `figs.py` redraws the
two figures (project environment, from the project root, with `docs/report_source` as argument).
