# Audit of the new data (Phase 9)

Date: 2026-12-15. Read only: nothing in `data/raw` was changed.
Script: `src/audit_new_data.py`. Tables: `results/audit_v2/summary.txt`; one row per recording in
`results/audit_v2/recordings.csv`.

## In short

- All five Keraal groups are complete: 2,621 recordings. Every recording has its BlazePose, Kinect and
  OpenPose file, and every labelled one has both annotation files.
- The new groups were recorded the same way as group1A: 15 frames per second, and the same drawn
  skeleton on the video. The exception is group3: larger picture, no drawn skeleton, recordings half as long.
- 24 videos cannot be read (18 group1B, 5 group2B, 1 group3).
- group3 adds 539 usable labelled recordings, two to three times more than group1A. Its labels
  also say which arm made the error. group2A adds only 43 usable recordings.
- **Whether group1B contains the six group1A patients cannot be settled.** No recording is copied
  between the groups, but body measurements cannot tell people apart well enough. Following the rule
  in `CLAUDE.md`, group1B stays unused. Pre-training uses group2B instead.

## What is there

| group | who | recordings | labels | role |
|---|---|---|---|---|
| group1A | patients R1–R6 | 250 | 2 physicians; 168 agreed Correct/Incorrect | test, and training for the other folds |
| group3 | healthy P1–P3, each 3 sessions | 540 | from the file name | training |
| group2A | healthy S1–S6 | 51 | 2 physicians; 43 agreed Correct/Incorrect | training |
| group2B | healthy, no person ID | 149 | none | pre-training |
| group1B | patients, no person ID (198 Brest, 1,433 Roscoff) | 1,631 | none | not used (see below) |
| poppyMovements | the robot's movement commands | 18 files | – | not used |

## Findings

| # | finding | evidence | what to do |
|---|---|---|---|
| N1 | **The frame rate is 15 fps in every group.** The video files say 10, as in group1A, and that label is wrong. | Video frames ÷ annotated seconds = 15.00 in 250 of 250 group1A and 49 of 51 group2A recordings. In every group the Kinect has as many frames as the video (93–100% of recordings). Vicon (group3) has 1.93 frames per video frame. | Keep `FPS = 15` for all groups. |
| N2 | **24 videos cannot be used.** | group1B: 13 do not open, 5 have broken headers (frame count negative, one 80×80). group2B: 5 do not open. group3: `RTK-P1T1-Unknown-E1B3-0` has 0 frames. 2 of 263 videos counted frame by frame had a wrong frame count in the header (both group1B). | Skip them. The extractor already stops on a frame-count mismatch. group3 loses 1 of 540. |
| N3 | **group3 has a larger picture: 960×540 (16:9).** The others are 480×360. | Video headers. | Picture size per group in `config.VIDEO_SIZE` (done). The extractor needs checking at this size (Phase 11). |
| N4 | **group3 has no drawn orange skeleton.** All other groups have it, like group1A. | Repainted share of the picture: group3 0.01%, the others 0.8–1.0%. | Phase 11: try group3 with and without the paint-over step, and keep whichever follows the body better. |
| N5 | **group3 recordings are short (about 14 s, against 26 s), but still hold two executions.** | Two executions found in 90% (CTK), 100% (ELK) and 82% (RTK) of group3 recordings. In group1A it is 95%, 82% and 89%, with the same rule on the shipped skeletons. | The split works. Duration features will differ between patients and actors: the CNN must not learn "short = group3". |
| N6 | **group3 labels: one error per session, and B1/B2/B3 = left / right / both arms.** | Session T1 = Error1, T2 = Error2, T3 = Error3, each with 5 correct repetitions. Each person and exercise has 15 correct and 45 incorrect. For "arms not raised" (CTK and RTK Error1), Kinect shows the left arm low in B1, the right arm low in B2 and both low in B3. | 135 correct and 404 incorrect usable recordings. Keep the variant (`variant` column). It can train per-arm feedback. |
| N7 | **The error mix differs between actors and patients.** | group1A agreed incorrect: CTK mostly Error1 or Error3, ELK all Error2, RTK mostly Error2. group3 has every error equally often, including some that are rare or absent in the patients: CTK Error2 occurs once; ELK Error1 and Error3 and RTK Error3 never occur. | The CNN may learn errors that never occur in the test patients. Weigh or select group3 by inner validation, not by assumption. |
| N8 | **group2A is small and uneven.** | 43 usable: CTK 16 correct / 4 incorrect, ELK 3 / 1, RTK 15 / 4. The physicians disagree on 4. Two annotator-B files have a broken time ("tart:" instead of a number); the label reader already treats it as blank. | Little gain. Include it, but expect little effect. |
| N9 | **group1B: same patients as group1A? Cannot be ruled out.** | (a) No group1A recording is stored again in another group (847 candidate pairs; Kinect and OpenPose files all differ, and the first 30 Kinect frames never match within 1 cm). (b) Recording numbers are counted separately per group (223 site/exercise/number combinations occur in two groups). (c) Kinect body measurements are too weak: they put a group1A recording with its own patient only 66% of the time, and 61% of group3 recordings (known other people) fall inside the "same patient" range. | Do not use group1B (rule in `CLAUDE.md`). If the owner accepts the risk later, it could be used for pre-training only, and the report must say so. |
| N10 | **The shipped skeletons have the same faults in the new groups.** | Shipped BlazePose misses more than 2 s in 316 of 1,618 group1B videos, and 55 files are shorter than 4 s. | No change: we extract our own skeletons. |
| N11 | **One group2B video is 3 minutes long.** | `G2B-ELK-Roscoff-005`: 2,674 video frames, but only 696 Kinect frames. | Check before pre-training; probably leave it out. |
| N12 | **Blank frames are rare.** | Sampled frames that are flat grey: group1A 7 of 750, group1B 8 of 4,854, group2B 1 of 432, group3 0 of 1,620. | No action. |

## Settled in Phase 11 (2026-12-16)

- N2: 14 of the 990 videos to extract cannot be used: 5 group2B do not open, and 9 are cut short (8 group2B and the group3 one).
- N3: the 960×540 picture works; the tracking crop has the same proportions as for the others.
- N4: painting over changes only 0.03% of the group3 picture and moves the joints by 0.2–0.4 pixels, so it stays on.
- N8: 43 usable group2A recordings, as expected.
- N11: `G2B-ELK-Roscoff-005` is left out: nobody is found in 57% of its frames.
- New: the first extraction lost group3 P3 (upside-down poses) and group2A S2 (wrong person). Fixed in extractor version 5.

## What this means for the next phases

- **Extraction (Phase 11), about a minute per recording:**
  - group3: 539 recordings, about 9 hours;
  - group2A: 51 recordings, about 1 hour;
  - group2B: 144 recordings, about 2.5 hours.

  group1B (about 27 hours) is not needed.
- **Extractor changes first:**
  - **Seat per person:** the usual seat is found per person. group3 has people (P1–P3; perhaps per session, because the camera may move). group2B has no IDs, so each recording finds its own seat.
  - **Picture size:** 960×540 for group3.
  - **Paint-over step:** test it on group3 (N4).
- **CNN (Phase 12):** each fold has about 140 group1A recordings from 5 patients, plus 43 from group2A and 539 from group3. Testing is still on the unseen group1A patient only. Whether group3 and group2A help is decided by the inner loop on the training patients.
