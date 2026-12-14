"""
Phase 8 - Demo: watch one exercise and say whether it was done correctly.

Usage:
    python src/demo.py --exercise ELK --video my_video.mp4
    python src/demo.py --exercise CTK --camera 0            8 s to sit down; q stops
    python src/demo.py --video G1A-Anon-CTK-R4-....mp4       test on a dataset recording

  --skeleton-only   draw the skeleton on an empty background (no picture of the person)
  --model PATH      default: models/keraal_final.joblib; for a dataset recording, the model
                    trained WITHOUT that patient
  --fps N           if the video file states a wrong frame rate (dataset recordings: 15, automatic)

How to film: sit on a chair facing the camera, whole upper body and both stretched arms in view,
camera at chest height about 2-3 m away, alone in the picture. Do the exercise twice (CTK: two
openings; ELK and RTK: one side, then the other).

Steps, all the same as in training: 15 frames per second -> find the seat -> extract_blazepose
-> preprocess_skeletons.clean -> features.recording_features -> model and error rules -> feedback.
Everything runs on this computer. Writes demo_output/<name>_feedback.mp4 and .json.

This is a research demo trained on six patients. It does not replace a physician or therapist.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

import extract_blazepose as bp
from config import EXERCISES, FPS, MODELS, VIDEO_SIZE
from feedback import messages
from features import MIN_EXECUTION_S, recording_features
from preprocess_skeletons import JOINTS, clean
from mediapipe.tasks.python import vision

OUT = Path("demo_output")
W, H = VIDEO_SIZE["G1A"]                # the picture is brought to the size used in training
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]
NAMES = {"CTK": "Hiding face / opening arms", "ELK": "Flank stretch", "RTK": "Torso rotation"}
MAX_MISSING = 0.2                       # share of frames without a pose
MAX_HEIGHT = 480                        # pixels; larger pictures are made smaller while reading
MIN_SECONDS, MAX_SECONDS = 2 * MIN_EXECUTION_S, 120


class CannotJudge(Exception):
    """The recording cannot be assessed; the text says what to do."""


# ------------------------------------------------------------------ input
def load_video(path: Path, fps: float | None) -> list:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"Cannot open {path}")
    fps = fps or cap.get(cv2.CAP_PROP_FPS) or 30

    def stream():
        n = 0
        while True:
            ok, f = cap.read()
            if not ok or n / fps > MAX_SECONDS:
                break
            yield f, n / fps
            n += 1
        if ok:
            print(f"Only the first {MAX_SECONDS} s of the video are used.")

    frames = to_15_fps(stream())
    cap.release()
    return frames


def record_camera(index: int, seconds: float, countdown: float) -> list:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {index}")
    print(f"Sit down: recording starts in {countdown:.0f} s and stops after {seconds:.0f} s, "
          "or when q is pressed in the video window. Do the exercise twice.", flush=True)

    def stream():
        start = cv2.getTickCount()
        while True:
            ok, f = cap.read()
            t = (cv2.getTickCount() - start) / cv2.getTickFrequency() - countdown
            if not ok or t > seconds:
                break
            view = cv2.flip(f, 1)
            text = f"Starts in {-t:.0f} s" if t < 0 else f"Recording {t:.0f} s - q to stop"
            cv2.putText(view, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (40, 90, 230), 3, cv2.LINE_AA)
            cv2.imshow("Keraal demo", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            if t >= 0:
                yield f, t

    try:
        return to_15_fps(stream())
    finally:
        cap.release()
        cv2.destroyAllWindows()


def smaller(f: np.ndarray) -> np.ndarray:
    """At most MAX_HEIGHT high, so that a minute of HD video fits in memory."""
    h, w = f.shape[:2]
    return f if h <= MAX_HEIGHT else cv2.resize(f, (round(w * MAX_HEIGHT / h), MAX_HEIGHT), interpolation=cv2.INTER_AREA)


def to_15_fps(stream) -> list:
    """From (frame, seconds) pairs, the frame nearest to every 1/15 s. Keeps only those in memory."""
    out, last, first = [], None, None
    for f, t in stream:
        first = t if first is None else first
        t, f = t - first, smaller(f)
        while len(out) / FPS <= t:
            want = len(out) / FPS
            out.append(last[0] if last and want - last[1] < t - want else f)
        last = (f, t)
    if last and len(out) / FPS <= last[1] + 1e-6:
        out.append(last[0])
    if len(out) < MIN_SECONDS * FPS:
        raise CannotJudge(f"The video is shorter than {MIN_SECONDS} s. Do the whole exercise, twice.")
    return out


# ------------------------------------------------------------------ pose
def to_training_view(frames: list) -> list:
    """Cut to the 4:3 shape of the training videos around the person, then resize."""
    h, w = frames[0].shape[:2]
    if w / h > W / H + .01:
        x, _ = find_person(frames)
        side = int(h * W / H)
        x0 = int(np.clip(x * w - side / 2, 0, w - side))
        frames = [f[:, x0:x0 + side] for f in frames]
    elif w / h < W / H - .01:                           # upright video: add empty sides
        pad = int((h * W / H - w) / 2)
        frames = [cv2.copyMakeBorder(f, 0, 0, pad, pad, cv2.BORDER_REPLICATE) for f in frames]
    return [f if f.shape[:2] == (H, W) else cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) for f in frames]


def find_person(frames: list) -> list:
    """Shoulder centre [x, y] of the person seen most often at one place (the one sitting)."""
    h, w = frames[0].shape[:2]
    side = min(h, w)
    starts = sorted({0, (w - side) // 2, w - side})
    found = []
    with bp.landmarker(vision.RunningMode.IMAGE, 3, bp.SETTINGS["scout_confidence"]) as lm:
        for i in np.linspace(0, len(frames) - 1, bp.SETTINGS["scout_frames"]).astype(int):
            for x0 in starts:
                box = (x0, 0, side)
                for pose in lm.detect(bp.crop_image(frames[i], box)).pose_landmarks:
                    found.append(bp.to_full_image(pose, box, w, h)[[bp.L_SH, bp.R_SH], :2].mean(axis=0))
    if len(found) < 3:
        raise CannotJudge("Nobody was found in the video. Sit facing the camera with your upper body in view.")
    xy = np.array(found)
    near = np.linalg.norm(xy[:, None] - xy[None], axis=2) < .1
    return np.median(xy[near[near.sum(1).argmax()]], axis=0).tolist()


def get_pose(frames: list, seat: list) -> np.ndarray:
    """(T, 33, 4) with the extractor's own settings, like extract_blazepose.extract()."""
    pose = np.full((len(frames), len(JOINTS), 4), np.nan)
    for side, above, conf, backwards in bp.SETTINGS["attempts"]:
        new, _ = bp.track_both_ways(frames, seat, side, above, conf, bool(backwards))
        fill = np.isnan(pose[:, 0, 0])
        pose[fill] = new[fill]
        if (~np.isnan(pose[:, 0, 0])).mean() >= bp.SETTINGS["enough"]:
            break
    return pose


# ------------------------------------------------------------------ assessment
def assess(pose: np.ndarray, exercise: str, model: dict) -> dict:
    missing = float(np.isnan(pose[:, 0, 0]).mean())
    if missing > MAX_MISSING:
        raise CannotJudge(f"You were not visible in {missing:.0%} of the video. "
                          "Sit facing the camera with your upper body and arms in view.")
    s = clean(pose[..., :3], "G1A")
    f, single, split = recording_features(s, exercise)
    f["split_ok"] = int(split["ok"])
    m = model["exercises"][exercise]
    X = pd.DataFrame([f])
    score = float(m["model"].score(X[m["columns"]])[0])
    correct = score >= m["threshold"]
    excess, incomplete = m["rules"].excess(f), m["rules"].incomplete(f)
    return {"exercise": exercise, "result": "incomplete" if incomplete == "movement" else "correct" if correct else "incorrect",
            "feedback": messages(exercise, correct, incomplete, excess),
            "score": round(score, 3), "threshold": round(float(m["threshold"]), 3), "model": m["name"],
            "split_ok": bool(split["ok"]), "split_s": round(split["split"] / FPS, 1),
            "seconds": round(len(pose) / FPS, 1), "missing_frames": round(missing, 3),
            "measurements": {k: round(float(v), 2) for k, v in f.items()}, "signal": split["signal"]}


# ------------------------------------------------------------------ output video
def wrap(text: str, width: int) -> list[str]:
    lines = [""]
    for word in text.split():
        if len(lines[-1]) + len(word) + 1 > width:
            lines.append("")
        lines[-1] = f"{lines[-1]} {word}".strip()
    return lines


def write_video(path: Path, frames: list, pose: np.ndarray, r: dict, skeleton_only: bool) -> None:
    scale, panel = 2, 150
    size = (W * scale, H * scale + panel)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
    v = r["signal"]
    v = (v - v.min()) / (np.ptp(v) + 1e-9)
    color = {"correct": (96, 168, 0), "incorrect": (40, 90, 230), "incomplete": (40, 150, 230)}[r["result"]]
    text = (cv2.FONT_HERSHEY_SIMPLEX, .62, (40, 40, 40), 1, cv2.LINE_AA)
    x0, x1, y1 = W * scale - 320, W * scale - 20, H * scale + panel - 20
    curve = np.stack([np.linspace(x0, x1, len(v)), y1 - v * 90], axis=1).astype(int)
    for t, f in enumerate(frames):
        img = np.full((H * scale, W * scale, 3), 245, np.uint8) if skeleton_only else \
            cv2.resize(f, (W * scale, H * scale), interpolation=cv2.INTER_CUBIC)
        if not np.isnan(pose[t, 0, 0]):
            p = (pose[t, :, :2] * [W * scale, H * scale]).astype(int)
            for a, b in BONES:
                cv2.line(img, p[a], p[b], (148, 184, 0), 5, cv2.LINE_AA)
            for j in {j for b in BONES for j in b}:
                cv2.circle(img, p[j], 7, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(img, p[j], 5, (148, 184, 0), -1, cv2.LINE_AA)
            if skeleton_only:
                cv2.circle(img, p[0], int(.45 * np.linalg.norm(p[11] - p[12])), (148, 184, 0), 4, cv2.LINE_AA)
        board = np.full((panel, W * scale, 3), 255, np.uint8)
        img = np.vstack([img, board])
        y = H * scale + 34
        cv2.putText(img, f"{NAMES[r['exercise']]}: {r['result'].upper()}", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, .8, color, 2, cv2.LINE_AA)
        for line in [w for m in r["feedback"] for w in wrap(m, 50)][:4]:
            y += 27
            cv2.putText(img, line, (20, y), *text)
        cv2.polylines(img, [curve], False, (190, 190, 190), 2, cv2.LINE_AA)
        cv2.polylines(img, [curve[:t + 1]], False, (224, 125, 37), 2, cv2.LINE_AA)
        cv2.putText(img, "movement", (x0, H * scale + 24), cv2.FONT_HERSHEY_SIMPLEX, .45, (110, 110, 110), 1,
                    cv2.LINE_AA)
        out.write(img)
    out.release()


# ------------------------------------------------------------------ run
def dataset_recording(video: Path) -> tuple[str, str] | None:
    """(exercise, patient key) if the file name is that of a Keraal group 1A recording, wherever it is stored."""
    m = re.match(r"G1A-(?:Anon-)?(CTK|ELK|RTK)-(R[1-6])-", video.name)
    return (m[1], f"G1A-{m[2]}") if m else None


def main() -> None:
    if not bp.POSE_MODEL.is_file():
        sys.exit(f"The pose model is missing. Download {bp.POSE_MODEL_URL}\nand save it as {bp.POSE_MODEL.as_posix()}")
    ap = argparse.ArgumentParser(description="Assess one exercise from a video or the camera.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=Path)
    src.add_argument("--camera", type=int)
    ap.add_argument("--exercise", choices=EXERCISES)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--fps", type=float)
    ap.add_argument("--seconds", type=float, default=60, help="longest camera recording")
    ap.add_argument("--countdown", type=float, default=8, help="seconds to sit down before the camera records")
    ap.add_argument("--skeleton-only", action="store_true")
    args = ap.parse_args()

    if args.video and not args.video.is_file():
        sys.exit(f"No such video: {args.video}")
    known = dataset_recording(args.video) if args.video else None
    exercise = args.exercise or (known and known[0])
    if not exercise:
        sys.exit("Say which exercise it is: --exercise CTK, ELK or RTK")
    model_path = args.model or MODELS / (f"without_{known[1]}.joblib" if known else "keraal_final.joblib")
    if not model_path.is_file():
        sys.exit(f"{model_path.as_posix()} is missing. Run: python src/final_model.py")
    model = joblib.load(model_path)

    try:
        frames = record_camera(args.camera, args.seconds, args.countdown) if args.video is None else \
            load_video(args.video, args.fps or (FPS if known else None))
        if known:                                       # these videos have a skeleton drawn on them
            frames = [bp.remove_drawn_skeleton(f) for f in frames]
        print(f"{len(frames) / FPS:.1f} s of video. Finding the person and measuring the movement ...", flush=True)
        frames = to_training_view(frames)
        pose = get_pose(frames, find_person(frames))
        r = assess(pose, exercise, model)
    except CannotJudge as e:
        sys.exit(f"Cannot judge this recording: {e}")

    OUT.mkdir(exist_ok=True)
    name = args.video.stem if args.video else f"camera_{exercise}"
    out = OUT / f"{name}_feedback.mp4"
    write_video(out, frames, pose, r, args.skeleton_only)
    r.pop("signal")
    r["model_file"] = model_path.as_posix()
    out.with_suffix(".json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    print(f"\n{NAMES[exercise]}: {r['result'].upper()}")
    for m in r["feedback"]:
        print(f"  - {m}")
    print(f"  (score {r['score']:.2f}, limit {r['threshold']:.2f}, {r['model']}, {model_path.name})")
    print(f"Saved {out.as_posix()}")


if __name__ == "__main__":
    main()
