"""
Shared settings. Every script reads these from here; never redefine them elsewhere.

Paths are relative to the project root, so run scripts from there,
e.g. python src/build_splits.py
"""
from pathlib import Path

# ---------------------------------------------------------------- scope
GROUPS = ["G1A"]                        # only group in scope (6 patients, R1-R6)
GROUP_FOLDERS = {"G1A": "group1A"}      # group code -> folder name in data/raw
EXERCISES = ["CTK", "ELK", "RTK"]

# ---------------------------------------------------------------- data facts
# Skeleton frames per second. Video, Kinect and OpenPose all have 15 x annotated seconds
# frames. Shipped BlazePose files can have fewer: frames were dropped and the rest renumbered.
FPS = 15
VIDEO_SIZE = {"G1A": (480, 360)}        # width, height in pixels

# ---------------------------------------------------------------- labels
# which rating is the "truth" for correct (1) / incorrect (0):
#   consensus : only recordings where annotators A and B agree
#   A         : annotator A alone
#   strict    : incorrect if EITHER annotator says Incorrect
LABEL_POLICY = "consensus"

# ---------------------------------------------------------------- quality control
# Shorter skeletons are broken files (1-51 frames for videos of 26-35 s) and are excluded.
MIN_SKELETON_S = 4
# Annotated length and skeleton length may differ by this much before a recording is flagged.
MAX_LENGTH_DIFF_S = 2

# ---------------------------------------------------------------- final model
# "selected": per exercise, the model type that does best in the inner loop on the training
# patients (evaluate.pick_model). Its test score is the score of exactly this procedure, so no
# model was picked by looking at test results. A model name (e.g. "clinical_logreg") fixes the type.
FINAL_MODEL = "selected"

# ---------------------------------------------------------------- reproducibility
SEED = 0

# ---------------------------------------------------------------- paths
RAW = Path("data/raw")
PROCESSED = Path("data/processed")
EXTRACTED = Path("data/extracted")      # our own BlazePose skeletons (Phase 4)
MODELS = Path("models")                 # trained models for the demo
RESULTS = Path("results")
FIGURES = RESULTS / "figures"

# ---------------------------------------------------------------- skeletons used for training
#   own     : data/extracted, made by extract_blazepose.py (the demo uses the same extractor)
#   shipped : the dataset's own BlazePose files (faulty, kept for comparison)
# Never mix the two: the source would give away patient and label.
SKELETON_SOURCE = "own"

# ---------------------------------------------------------------- pose model (extraction AND demo)
# "heavy" follows the arms clearly better than "full" here and still runs at about 25 fps on this PC.
POSE_MODEL = Path("models/mediapipe/pose_landmarker_heavy.task")
POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task")
POSE_MODEL_SHA256 = "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b"
