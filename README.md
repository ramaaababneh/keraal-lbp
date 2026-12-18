# Keraal: checking low back pain exercises with an ordinary camera

A patient does one of three exercises in front of a camera. The program says whether the movement was
correct and, if not, what to change. It was trained on recordings rated by physicians and tested on
patients it had never seen.

**Start here:** `docs/progress_report.pdf` (what was done and why) and `docs/model_card.md` (results and
limits). This is a research project, not a medical device.

## Set up

You need Windows and Python 3.11 (not a newer version). In the project folder:

```
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If `models/mediapipe/pose_landmarker_heavy.task` is missing, the demo prints the download address.

## Try the demo

```
.venv\Scripts\python.exe src/demo.py --exercise ELK --video my_video.mp4
```

| code | exercise | what to do |
|---|---|---|
| CTK | hiding the face, then opening the arms | open the arms twice |
| ELK | flank stretch | lean to one side, then the other |
| RTK | torso rotation | turn to one side, then the other |

Sit on a chair facing the camera, 2 to 3 m away, alone in the picture, with both stretched arms in view.
The result is printed and saved in `demo_output` as a video with the skeleton drawn on it.

- `--skeleton-only` hides the person in the saved video.
- `--camera 0` records from a camera. You get 8 seconds to sit down (`--countdown`), and recording stops
  after 60 seconds (`--seconds`) or when you press q. Then it takes about a minute to judge.
  Tested with a simulated camera (a dataset video played in real time at webcam size): same verdicts as
  the video file. Not yet tested with a real webcam.

### Using a webcam

```
.venv\Scripts\python.exe src/demo.py --exercise CTK --camera 0
```

- `0` is the built-in camera; try `1` for a USB webcam. "Cannot open camera" means another program
  (Teams, Zoom, the Camera app) is using it, or Windows blocks camera access for desktop apps
  (Settings > Privacy > Camera).
- Put the camera at chest height, 2 to 3 m away, so that you are seen from the head to the hips with
  both arms stretched out to the sides. Good light from the front, nobody else in the picture.
- Sit down during the countdown, do the exercise twice (CTK: open the arms twice; ELK and RTK: one
  side, then the other), then press q. Each execution should take a few seconds; at least 6 s in all.
- The window shows the camera as a mirror; this does not affect the result.

## Check this copy

```
.venv\Scripts\python.exe src/self_check.py
```

Needs no videos. It checks that the measurements behave as they should and that the saved models give
exactly the reported scores.

## Rebuild the results

```
.venv\Scripts\python.exe src/run_all.py --from preprocess_skeletons
```

starts from the extracted skeletons (all groups, in `data/extracted`). Without `--from`, it starts from the
original recordings, which must be in `data/raw` (from the Keraal website; not included in shared copies). Extracting the
skeletons then takes several hours and can be stopped and resumed.

## What is where

| folder | contents |
|---|---|
| `src` | all scripts; shared settings are in `src/config.py` |
| `data/extracted` | our skeletons, one file per recording |
| `data/processed` | ratings, patient folds and cleaned skeletons |
| `results` | accuracy tables (`extra_summary.md`: the final system; `evaluation_summary.md`, `feedback_summary.md`, `cnn_summary.md`) and figures |
| `models` | the final model, and six versions that each leave one patient out |
| `docs` | progress report, model card, starting audit and work plan |
