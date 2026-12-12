# Keraal project audit

Dec 11, 2026 · @frida

## Status and scope

The data-preparation pipeline is careful and leak-free, but the models are weak and four requirements have not been started. Within the agreed scope (group1A only), the best existing baseline, a random forest trained on patients only, reaches a balanced accuracy of 0.74 on CTK and 0.52 on RTK, and 0.35 on ELK, which is below chance. Five high-severity issues explain much of this, and all five can be fixed.

- **Agreed scope:** group1A only, which is 250 recordings from 6 patients. 163 of them are usable after the current exclusions. The existing scripts still train on G2A and G3, so the relevant baseline numbers are the `patients_only` rows in `baseline_results.csv`.
- **Audited:** the 7 scripts in `src/`, every file in `data/processed/` and `results/`, `inventory_report.txt`, and sample raw files (BlazePose JSON, Kinect, .anvil, 2 videos) from `Desktop\keraal-project1\keraal-project`. Access was read-only and nothing was changed.
- **Re-checked independently:** the skeleton frame rate (from annotation lengths and video metadata via ffprobe), the label/side balance per exercise, the threshold behaviour from `baseline_predictions.csv`, and the per-patient fold accuracy.
- **Not available:** `notebooks/` is empty. There is no README, requirements file or git history. No requirements or grading rubric was provided, so coverage is measured against the project description.

## Requirements coverage

Of eight requirements, two are done (one needs fixes), two are partial and four are not started.

| Requirement (from project description) | Status | Evidence |
| --- | --- | --- |
| Videos converted to 3D skeletons with BlazePose | Not done by the team | Uses the BlazePose JSON shipped with Keraal. No extraction script exists. |
| Movement measurements (joint angles, trunk lean, torso rotation) | Done, needs fixes | 14 signals × 7 statistics = 98 features in `train_baselines.py`. ELK/RTK features depend on which side is used (finding F3). |
| Model judges each repetition correct / incorrect | Baseline only | G1A only, random forest, balanced accuracy: CTK 0.74, RTK 0.52, ELK 0.35. The scripts still train on G2A/G3 by default (F2). |
| Model says which error occurred | Not started | Labels are prepared in `splits.csv`, but no model uses them. In G1A only, CTK has two error types with enough examples (Error1 18, Error3 13). ELK is always Error2, and RTK has 7 errors in total (F6). |
| Tested on patients never seen in training | Done | Leave-one-patient-out over the 6 G1A patients. With G1A only, each fold trains on the other 5 patients. |
| Comparison of ML approaches | Partial | Logistic regression, random forest, gradient boosting, DTW-1NN and a majority baseline. No sequence/deep model and no tuning. Three of the 4 training-data variants use G2A/G3 and are out of scope. |
| Validated final model | Not started | No saved model, no selection step, no held-out confirmation. |
| Live webcam demo with feedback | Not started | No code. Plain-English error meanings already exist in `labels.csv` (`type_A_meaning`). |

## Findings

Five high-severity findings (F1–F5) affect the results directly and should be fixed before any new modelling.

| # | Severity | Finding | Evidence | Fix |
| --- | --- | --- | --- | --- |
| F1 | High | Frame rate hard-coded as 30 fps in steps 3–4. The skeletons are 15 fps. | `FPS = 30` in `build_labels.py` and `build_splits.py`. Frames ÷ annotated seconds = 15.0 for 206 of 301 recordings, which your own `preprocess_summary.txt` also shows. As a result, 47 of 113 temporal errors end after the last skeleton frame, and the length-mismatch QC flag fires on every recording. The anonymised .mp4 files report 10 fps, and their frame counts do not always match the skeleton (RTK-R6-075: 431 video frames vs 354 skeleton frames). | Set 15 fps, then rebuild `temporal_errors.csv` and the QC flags. The demo must resample webcam input to 15 fps. |
| F2 | High | The pipeline does not match the G1A-only scope. | `build_labels.py` keeps G1A, G2A and G3. The default training variant `all` uses them, so 582 of the 745 included recordings are out of scope, and every headline number in `baseline_summary.txt` depends on them. | Restrict the steps to G1A and rerun them. Use the `patients_only` numbers as the starting baseline. |
| F3 | High | Labels are confounded with patient identity. | 10 of 18 patient × exercise cells contain only one class. For ELK, R1, R4 and R5 are all incorrect and R6 is all correct. On G1A only, ELK is systematically inverted: gradient boosting gets balanced accuracy 0.04 and AUC 0.08. Per-fold accuracy swings from 0.00 to 1.00. | Report per-patient results, add per-subject normalisation, and state this as a limitation. |
| F4 | High | ELK and RTK features depend on the side the patient uses. | Patients raise the left arm in 25 G1A ELK recordings and the right in 25, and rotate both ways in RTK. Features are signed left/right (`trunk_lean_side__min`, `wrist_height_L__max`), so the same correct movement can look opposite. | Detect the active side, mirror to one canonical side, and use active-arm / other-arm features. |
| F5 | High | The pooled "ALL" score is inflated by differences between exercises. | On G1A only, a majority-class guess per exercise already scores a pooled balanced accuracy of 0.62. The random forest's pooled 0.65 is barely above that. | Report each exercise separately, and use the macro average across exercises as the headline number. |
| F6 | Medium | Too little data for some targets. | 163 usable recordings: CTK 70, ELK 50, RTK 43. RTK has only 7 incorrect recordings. Error types: CTK has Error1 18 / Error3 13, ELK has only Error2 (38), RTK has Error1 1 / Error2 6. | Train an error-type classifier for CTK only. For ELK, incorrect means Error2. For RTK, use rule-based checks of the measurements against the written error definitions. |
| F7 | Medium | The exclusions remove a third of the data, including the hardest cases. | Of 250 G1A recordings, 51 are dropped for physician disagreement, 29 as Incomplete/Motionless and 7 for quality. | Also report results with annotator-A and strict labels, which recovers recordings. Decide how Incomplete is handled in the demo. |
| F8 | Medium | Confidence intervals are too narrow. | The bootstrap resamples recordings, but recordings from the same patient are correlated and there are only 6 patients. | Use a patient-level (cluster) bootstrap, or the mean ± SD across folds. |
| F9 | Medium | Training skeletons do not come from your own BlazePose run. | Shipped JSON has x, y, z only (no visibility score), from an unknown model version. 7 G1A recordings have broken skeleton files (1–51 frames for videos of 26–35 s) and are excluded. | Re-extract the 250 G1A videos with the same MediaPipe version and landmark type that the demo uses. This also recovers those 7 recordings. |
| F10 | Medium | Torso rotation relies on single-camera depth (z). | `torso_rotation` uses the BlazePose z-axis, which is the noisiest coordinate. | Check it against the G1A Kinect skeletons before using it for RTK feedback. |
| F11 | Low | The project cannot be reproduced as it stands. | No git, README or `requirements.txt`. CSVs store Windows backslash paths. Bytecode shows Python 3.14, which MediaPipe may not support yet. | Set up a git repo with a pinned Python 3.11 environment, use relative POSIX paths, and add a one-command run script. |
| F12 | Low | Modelling choices are untested. | Hyperparameters are fixed and the decision threshold is fixed at 0.5. Resampling to 100 steps throws away duration and speed, which may help detect Incomplete. | Tune hyperparameters and the threshold in an inner CV, and add duration/velocity features. |

## What is already solid

The foundation is worth keeping. Fix it in place rather than rewriting it.

- **Evaluation design:** leave-one-patient-out, with the scaler fitted inside each fold and DTW normalisation computed from training data only. G2A and G3 are never tested. No data leakage was found.
- **Label work:** annotations are parsed against the official Keraal spec, error codes are translated into plain-English meanings, and agreement is measured with Cohen's kappa (G1A correct vs not: 76.8% agreement, κ 0.54; error type when both said Incorrect: κ 0.79). This is strong material for the thesis.
- **One source of truth for splits:** every model reads `splits.csv`, and the label policy and exclusions are set in a single `CONFIG`.
- **Pipeline hygiene:** numbered steps, a docstring on every script, raw data never modified, and summaries and a sanity plot at each stage.
- **G1A-only evaluation is ready to use:** patient folds are already assigned in splits.csv, so G1A-only runs need no new split logic, and a patients-only baseline already exists for comparison.

## Prioritised improvement plan

Fix the data and evaluation first, because every later result depends on them. Then add the missing deliverables in order of grading weight.

1. **Fix the frame rate (F1):** set 15 fps and rebuild labels, splits and temporal errors. This takes hours, not days.
2. **Restrict to G1A and make the project reproducible (F2, F11):** limit every step to G1A, then set up a private git repo, README, `requirements.txt` (Python 3.11) and a run-all script.
3. **Side-invariant features (F4):** detect the active side and mirror ELK/RTK to a canonical side, then rerun the baselines. This is the most likely large gain for ELK.
4. **Honest evaluation (F3, F5, F7, F8):** report each exercise separately with a macro average, a patient-level bootstrap and a per-patient results table, under the consensus, A-only and strict label policies.
5. **Error feedback (F6):** an Error1-vs-Error3 classifier for CTK. For ELK, incorrect means Error2. For RTK, use rule-based checks of the measurements against the written error definitions. The rules also produce the demo's feedback text.
6. **Own BlazePose extraction (F9, F10):** re-extract the 250 G1A videos with the demo's pinned MediaPipe version, compare with the shipped skeletons and Kinect, and switch training to the new skeletons if they agree.
7. **Sequence model for the comparison:** a small 1D-CNN or GRU on the time-series signals, under the same folds. Expect it to struggle with 163 recordings, which is itself a valid finding.
8. **Final model and validation:** select a model by the inner-CV result only, save it, and write a model card listing the limitations.
9. **Webcam demo:** MediaPipe live → resample to 15 fps → the same normalisation → repetition segmentation → model and rules → feedback text.

## Data gaps and open questions

Five questions need answers from the team or the supervisor before the plan can be finalised.

| Gap | Why it matters | Who can answer |
| --- | --- | --- |
| **Which rule turns the two physicians' ratings into one label.** In group1A, two physicians (A and B) each rated all 250 recordings as Correct, Incorrect, Incomplete or Motionless. They disagree on 61 recordings; most often A said Correct and B said Incorrect (45 cases). Three rules are possible: **consensus** keeps only the recordings both physicians rate the same; **A-only** uses physician A's rating; **strict** marks a recording incorrect if either physician says Incorrect. | The rule sets how many recordings the models can learn from and be tested on (consensus 163, strict 214, A-only 216), so every accuracy figure depends on it. Consensus gives the cleanest labels but drops the borderline cases that real patients produce. The code uses consensus for now. | Supervisor |
| Official skeleton frame rate and file format | Confirms the 15 fps finding and the timing of temporal errors. | Keraal documentation (`readme_files_format.txt`) |
| Is each recording a single repetition? | The demo must segment repetitions from a live stream, and the model has to see input in the same shape it was trained on. | Keraal documentation, checked against the videos |
| Dataset licence terms for cloud processing and sharing | This decides whether the G1A videos can be processed in Claude's cloud workspace, or whether only skeletons can be. | Team (licence agreement) |
| How the project will be graded (the official list of requirements) | Without it, we can only check the work against the short project description, so we might miss something the graders expect. | Supervisor |

## Conclusion

The project has a sound, leak-free evaluation design and thorough label preparation. Within the G1A-only scope, its weak results come mainly from five fixable issues: the wrong frame rate, a pipeline still built on out-of-scope groups, patient-label confounding, side-dependent features and an inflated pooled score. Plan items 1–4 should come first, because every later result depends on them. After that, error feedback, your own BlazePose extraction and the webcam demo are the main remaining work for the month.
