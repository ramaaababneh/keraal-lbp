"""
Shared settings. Every script reads these from here; never redefine them elsewhere.

Paths are relative to the project root, so run scripts from there,
e.g. python src/build_splits.py
"""
from pathlib import Path

# ---------------------------------------------------------------- scope
# Every Keraal group, each with one fixed role (owner's decision, 2026-12-15):
#   test      patients that are tested, leave-one-patient-out; also training for the other folds
#   train     extra labelled training data, never tested
#   pretrain  unlabelled: only for learning movement without labels, never labels or testing
GROUP_FOLDERS = {"G1A": "group1A", "G1B": "group1B", "G2A": "group2A", "G2B": "group2B", "G3": "group3"}
ROLE = {"G1A": "test", "G3": "train", "G2A": "train", "G1B": "pretrain", "G2B": "pretrain"}
GROUPS = list(GROUP_FOLDERS)            # listed by build_manifest / build_labels
TEST_GROUPS = [g for g, r in ROLE.items() if r == "test"]
# splits.csv holds only TEST_GROUPS, so the feature models, evaluation, feedback and demo of
# phases 2-8 are unchanged; splits_all.csv holds every group with its role (for the CNN, phase 12).
# Groups whose videos extract_blazepose.py processes. The new groups need the extractor adapted
# first (seat per person, no person ID in G1B/G2B, other picture size): phase 11.
EXTRACT_GROUPS = ["G1A", "G3", "G2A", "G2B"]  # in this order; never G1B (audit_v2 N9)
EXERCISES = ["CTK", "ELK", "RTK"]

# ---------------------------------------------------------------- data facts
# Skeleton frames per second. Video, Kinect and OpenPose all have 15 x annotated seconds
# frames. Shipped BlazePose files can have fewer: frames were dropped and the rest renumbered.
FPS = 15
# width, height in pixels (docs/audit_v2.md); group3 is filmed at a larger size
VIDEO_SIZE = {"G1A": (480, 360), "G1B": (480, 360), "G2A": (480, 360), "G2B": (480, 360), "G3": (960, 540)}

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
# "selected+extra" (since 2026-12-18, owner's decision after Phase 13): the same choice, but every model
# type may also be trained with the healthy groups in EXTRA_GROUPS (extra_data.py); result 0.86.
FINAL_MODEL = "selected+extra"
EXTRA_GROUPS = ["G3", "G2A"]            # labelled extra people for training; never tested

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
