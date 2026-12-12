"""
Draw the shipped BlazePose and OpenPose skeletons on a video frame, to see who they follow.

Usage:
    python src/plot_skeleton_overlay.py

Writes one image per recording into results/figures/skeleton_overlay/. These images show
PATIENT VIDEO FRAMES: the folder is ignored by git; keep the files on this PC.

The shipped BlazePose is mirrored compared with the video, so it is flipped (x -> 1 - x);
OpenPose already matches the video. Our own skeleton is drawn too if it has been extracted.
"""
import json

import cv2
import numpy as np
import pandas as pd

from config import FIGURES, PROCESSED
from extract_blazepose import outputs, read_video

FLAGGED = ["G1A-CTK-R4-Roscoff-007", "G1A-CTK-R4-Roscoff-019", "G1A-ELK-R4-Roscoff-015",
           "G1A-RTK-R4-Roscoff-022", "G1A-CTK-R5-Roscoff-005", "G1A-CTK-R6-Roscoff-069"]
UNFLAGGED = ["G1A-CTK-R4-Roscoff-047", "G1A-CTK-R1-Brest-022"]
WHEN = 0.35   # share of the recording: during the first execution
SCALE = 3

BP_LINES = [("Left_shoulder", "Right_shoulder"), ("Left_hip", "Right_hip"), ("Left_shoulder", "Left_hip"),
            ("Right_shoulder", "Right_hip"), ("Left_shoulder", "Left_elbow"), ("Left_elbow", "Left_wrist"),
            ("Right_shoulder", "Right_elbow"), ("Right_elbow", "Right_wrist"), ("Left_hip", "Left_knee"),
            ("Left_knee", "Left_ankle"), ("Right_hip", "Right_knee"), ("Right_knee", "Right_ankle")]
OP_LINES = [("Head", "mShoulder"), ("lShoulder", "rShoulder"), ("lHip", "rHip"), ("lShoulder", "lHip"),
            ("rShoulder", "rHip"), ("lShoulder", "lElbow"), ("lElbow", "lWrist"), ("rShoulder", "rElbow"),
            ("rElbow", "rWrist"), ("lHip", "lKnee"), ("lKnee", "lAnkle"), ("rHip", "rKnee"), ("rKnee", "rAnkle")]
# name, colour (blue, green, red)
SHIPPED, OPENPOSE, OWN = ("shipped BlazePose", (0, 120, 255)), ("OpenPose", (255, 160, 0)), ("ours", (60, 220, 60))


def frame_at(path, share: float) -> dict:
    """The skeleton frame at this share of the file (files with missing frames: approximate time)."""
    with open(path, encoding="utf-8") as fh:
        frames = json.load(fh)["positions"]
    names = sorted(frames, key=float)
    return frames[names[int(share * (len(names) - 1))]] if names else {}


def draw(img, joints: dict, lines, color, flip: bool) -> None:
    h, w = img.shape[:2]

    def px(name):
        v = joints.get(name)
        if not v or v[0] is None or not np.isfinite(v[:2]).all():
            return None
        return int((1 - v[0] if flip else v[0]) * w), int(v[1] * h)

    for a, b in lines:
        p, q = px(a), px(b)
        if p and q:
            cv2.line(img, p, q, color, 3, cv2.LINE_AA)
    for name in {n for line in lines for n in line}:
        if px(name):
            cv2.circle(img, px(name), 5, color, -1, cv2.LINE_AA)


def main() -> None:
    folder = FIGURES / "skeleton_overlay"
    folder.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(PROCESSED / "manifest.csv").set_index("key")
    for key in FLAGGED + UNFLAGGED:
        r = man.loc[key]
        frames = read_video(r["path_video"])
        img = cv2.resize(frames[int(WHEN * (len(frames) - 1))], None, fx=SCALE, fy=SCALE,
                         interpolation=cv2.INTER_CUBIC)
        legend = [SHIPPED, OPENPOSE]
        draw(img, frame_at(r["path_openpose"], WHEN), OP_LINES, OPENPOSE[1], flip=False)
        draw(img, frame_at(r["path_blazepose"], WHEN), BP_LINES, SHIPPED[1], flip=True)
        if outputs(key)["meta"].is_file():
            draw(img, frame_at(outputs(key)["skeleton"], WHEN), BP_LINES, OWN[1], flip=False)
            legend.append(OWN)
        for i, (name, color) in enumerate(legend):
            cv2.putText(img, name, (20, 40 + 36 * i), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.putText(img, name, (20, 40 + 36 * i), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)
        out = folder / f"{'flagged' if key in FLAGGED else 'unflagged'}_{key}.png"
        cv2.imwrite(str(out), img)
        print(f"Saved {out.as_posix()}")


if __name__ == "__main__":
    main()
