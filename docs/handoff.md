# Handoff: where the project stands

For a new Claude session, possibly on another computer, and for the project owner.
Last updated: 2026-12-15. Update this file at the end of every working session.

## Status in short

- 2026-12-15: the owner added all Keraal groups and asked for a CNN. Done: decisions recorded, audit of
  the new data (Phase 9, `docs/audit_v2.md`), settings and scripts for all groups (Phase 10; group1A results
  unchanged). Phase 11 started: extractor adapted (commit `bdcd109`; group1A still byte-identical) and
  extraction of group3, group2A, group2B (990 videos incl. the 250 done) running as a separate Windows
  process since 2026-12-15. Progress: `data/extracted/phase11_progress.log`, or
  `.venv\Scripts\python.exe src/extract_blazepose.py --status`. If it stops (PC off, sleep), run
  `.venv\Scripts\python.exe src/extract_blazepose.py --workers 3` again: finished videos are skipped
  (3 workers: about 3x faster, the most this PC's 16 GB allows). 14 videos cannot be read and are skipped:
  5 G2B that do not open (audit) and 9 cut short, i.e. fewer readable frames than Kinect rows (8 G2B, plus
  G3-RTK-P1T1-E1B3-0, which the audit listed as 0 frames). Extracted: G1A 250, G3 539, G2A 51, G2B 136.
  group1B stays out: the owner confirmed on 2026-12-15 (it may contain the test patients). When done:
  rerun build_manifest / build_labels / build_splits, then the Phase 4 checks; then Phase 12 (CNN).
- All phases (0 to 8) and a follow-up review are finished.
- Last code commit before this file: `4f59e7e`. `src/self_check.py` passed all 5 checks on 2026-12-15.
- Result on unseen patients (balanced accuracy, 0.50 = guessing): CTK 0.71, ELK 0.84, RTK 0.83,
  average **0.79 [0.59-0.93]**. An earlier figure of 0.86 is withdrawn; never quote it as the result.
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
Final models: CTK random forest, ELK one limit on the side lean, RTK logistic regression. The choice was
made automatically from the training patients. One recording takes about a minute, nearly all of it
for finding the skeleton.

## Open points

Settled by the owner on 2026-12-15: labels = both physicians agree; no licence restriction (data from the
official Keraal site); no grading details. The owner added all Keraal groups and asked for a CNN: see the
new phases 9-12 in `docs/work_plan.md` and the split in `CLAUDE.md`.

For the owner: test a video of their own and a real webcam; add an author name to the report if wanted.

Ideas discussed but **not requested**. Do not start them without a clear request:

| idea | what was said |
|---|---|
| Recognise the exercise automatically | Possible, but choosing it by hand is safer. A warning when the choice does not fit the video is the better first step. |
| Windows app (PySide6) | Feasible. Order: video files, webcam recording with a verdict at the end, faster tracking, live hints. |
| Live hints while holding a position | New work, based on simple measurements. The models judge the whole movement, not one pose. |
| Faster tracking | Track while recording, one pass instead of two, or a lighter pose model. Any change means extracting the training skeletons again and checking the accuracy. |
| Averaging all models | 0.85 on the test patients, but the training patients did not prefer it. Try it only on new patients. |

Already tried and dropped: see "Tried and dropped" in `CLAUDE.md`. Do not repeat these.

## Moving to another computer

**Copy the whole project folder.** A git clone is not enough: git leaves out the skeletons, the cleaned data,
the pose model and the raw data.

| folder | needed? |
|---|---|
| `src`, `docs`, `models`, `results`, `CLAUDE.md`, `README.md`, `requirements.txt` | yes |
| `data/extracted` (175 MB), `data/processed` (32 MB) | yes; extracting again takes hours |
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
