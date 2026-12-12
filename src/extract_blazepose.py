"""
Extract our own BlazePose skeletons from the videos, locked onto the patient.

Usage:
    python src/extract_blazepose.py              all videos; safe to stop and run again
    python src/extract_blazepose.py --status     only report what is done
    python src/extract_blazepose.py --only R4    only recordings whose key contains "R4"
    python src/extract_blazepose.py --force      redo the selected recordings

RESUMING: a video that is already done is skipped. Done means its meta file exists, was made
with the same settings (MediaPipe version, model file, seat, SETTINGS below), and its skeleton
and visibility files are there. Files are written under a temporary name and renamed, and the
meta file is written last, so stopping at any moment never leaves a half-written result that
looks finished: that one video is simply redone.

Two steps, both resumable:
  1. scout   find where people sit in a few frames of every video. A patient's usual seat is
             the median over that patient's recordings; the seat in one recording is the median
             of the people found near it (other people are visible in some videos).
  2. extract track one person in a square crop around the seat, on every video frame. If
             frames are missing, other crops (and playing the video backwards) fill them.

Output in data/extracted/ (never in data/raw):
  blazepose/<same name as shipped>.json  {"positions": {"1.0": {"Nose": [x, y, z], ...}, ...}}
                       one entry per VIDEO frame; an undetected frame is an empty entry {}.
                       x, y = fractions of the full image, in the orientation of the video
                       (the shipped files are mirrored left-right compared with the video)
  visibility/<key>.json   {"1.0": [33 values], ...}
  meta/<key>.json         settings, seat, share of frames found, warnings
  scout/<key>.json        people found by the scout
  extraction_log.csv      one row per finished recording
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks.python import BaseOptions, vision

from config import EXTRACTED, FPS, POSE_MODEL, POSE_MODEL_SHA256, POSE_MODEL_URL, PROCESSED
from preprocess_skeletons import JOINTS

# Changing anything here makes finished videos count as not done.
SETTINGS = {
    "version": 1,                  # raise this when the extraction code changes its results
    "scout_frames": 16,
    "confidence": 0.3,
    # (crop side as a fraction of image width, play backwards), tried in this order
    "attempts": [[0.60, 0], [0.50, 0], [0.75, 0], [0.55, 0], [0.68, 0], [0.60, 1], [0.50, 1]],
    "enough": 0.99,                # stop trying once this share of frames is found
    "max_dx": 0.12, "max_dy": 0.15,  # shoulder centre may be this far from the seat
    "seat_radius": 0.15,           # recording seat vs the patient's usual seat
}
MAX_JUMP = 0.06                    # shoulder-centre move between two frames that is suspicious
L_SH, R_SH = 11, 12


# ------------------------------------------------------------------ files
def write_json(path: Path, obj) -> None:
    """Write under a temporary name, then rename: a file either exists completely or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def read_json(path: Path):
    """File content, or None if it is missing or unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def outputs(key: str) -> dict:
    group, rest = key.split("-", 1)
    return {"skeleton": EXTRACTED / "blazepose" / f"{group}-BP-{rest}.json",
            "visibility": EXTRACTED / "visibility" / f"{key}.json",
            "meta": EXTRACTED / "meta" / f"{key}.json",
            "scout": EXTRACTED / "scout" / f"{key}.json"}


def signature(**extra) -> dict:
    return {"mediapipe": mp.__version__, "model_sha256": POSE_MODEL_SHA256, "settings": SETTINGS, **extra}


def scout_done(key: str) -> bool:
    s = read_json(outputs(key)["scout"])
    return s is not None and s.get("signature") == signature()


def is_done(key: str, seat: list) -> bool:
    f = outputs(key)
    meta = read_json(f["meta"])
    return (meta is not None and meta.get("signature") == signature(seat=seat)
            and f["skeleton"].is_file() and f["skeleton"].stat().st_size == meta["skeleton_bytes"]
            and f["visibility"].is_file())


# ------------------------------------------------------------------ video and pose
def read_video(path: str) -> list:
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if not frames or len(frames) != expected:
        raise RuntimeError(f"read {len(frames)} of {expected} frames from {path}")
    return frames


def landmarker(mode, num_poses: int):
    c = SETTINGS["confidence"]
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(POSE_MODEL)), running_mode=mode, num_poses=num_poses,
        min_pose_detection_confidence=c, min_pose_presence_confidence=c, min_tracking_confidence=c))


def crop_image(frame, box):
    """Cut out the box (x0, y0, side in pixels), doubled in size, as a MediaPipe image."""
    x0, y0, side = box
    part = cv2.resize(frame[y0:y0 + side, x0:x0 + side], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(part, cv2.COLOR_BGR2RGB))


def to_full_image(landmarks, box, w: int, h: int) -> np.ndarray:
    """(33, 4) x, y, z, visibility as fractions of the full image (z scales like x)."""
    x0, y0, side = box
    return np.array([[(p.x * side + x0) / w, (p.y * side + y0) / h, p.z * side / w, p.visibility]
                     for p in landmarks])


def crop_box(seat, side_share: float, w: int, h: int):
    side = min(int(side_share * w), h)
    x0 = int(np.clip(seat[0] * w - side / 2, 0, w - side))
    y0 = int(np.clip(seat[1] * h - side * 0.35, 0, h - side))
    return x0, y0, side


# ------------------------------------------------------------------ step 1: scout
def scout(key: str, video: str) -> None:
    frames = read_video(video)
    h, w = frames[0].shape[:2]
    people = []
    with landmarker(vision.RunningMode.IMAGE, 3) as lm:
        for i in np.linspace(0, len(frames) - 1, SETTINGS["scout_frames"]).astype(int):
            for x0 in (0, (w - h) // 2, w - h):  # left, middle and right square of the image
                box = (x0, 0, h)
                for pose in lm.detect(crop_image(frames[i], box)).pose_landmarks:
                    p = to_full_image(pose, box, w, h)
                    c = p[[L_SH, R_SH], :2].mean(axis=0)
                    people.append([int(i), round(float(c[0]), 4), round(float(c[1]), 4)])
    write_json(outputs(key)["scout"], {"signature": signature(), "people": people})


def find_seats(man: pd.DataFrame) -> dict:
    """key -> (seat [x, y], number of scout hits behind it)."""
    seats = {}
    for _, recs in man.groupby("patient"):
        found = {k: np.array(read_json(outputs(k)["scout"])["people"], dtype=float).reshape(-1, 3)[:, 1:]
                 for k in recs["key"]}
        usual = np.median(np.concatenate(list(found.values())), axis=0)
        for k, xy in found.items():
            near = xy[np.linalg.norm(xy - usual, axis=1) < SETTINGS["seat_radius"]]
            seat = np.median(near, axis=0) if len(near) >= 3 else usual
            seats[k] = ([round(float(v), 3) for v in seat], len(near))
    return seats


# ------------------------------------------------------------------ step 2: extract
def track(frames: list, seat, side_share: float, backwards: bool) -> np.ndarray:
    """(T, 33, 4); NaN where nobody is found or the person found is not in the patient's seat."""
    h, w = frames[0].shape[:2]
    box = crop_box(seat, side_share, w, h)
    out = np.full((len(frames), len(JOINTS), 4), np.nan)
    order = range(len(frames))[::-1] if backwards else range(len(frames))
    with landmarker(vision.RunningMode.VIDEO, 1) as lm:
        for n, t in enumerate(order):
            poses = lm.detect_for_video(crop_image(frames[t], box), int(n * 1000 / FPS)).pose_landmarks
            if poses:
                p = to_full_image(poses[0], box, w, h)
                d = np.abs(p[[L_SH, R_SH], :2].mean(axis=0) - seat)
                if d[0] <= SETTINGS["max_dx"] and d[1] <= SETTINGS["max_dy"]:
                    out[t] = p
    return out


def extract(key: str, video: str, seat: list, scout_hits: int) -> dict:
    start = time.time()
    frames = read_video(video)
    tries = []
    for side, backwards in SETTINGS["attempts"]:
        tries.append(track(frames, seat, side, bool(backwards)))
        got = [~np.isnan(a[:, 0, 0]) for a in tries]
        if np.any(got, axis=0).mean() >= SETTINGS["enough"]:
            break
    order = sorted(range(len(tries)), key=lambda i: -got[i].sum())  # most complete attempt first
    pose = tries[order[0]].copy()
    for i in order[1:]:
        fill = np.isnan(pose[:, 0, 0]) & got[i]
        pose[fill] = tries[i][fill]

    ok = ~np.isnan(pose[:, 0, 0])
    centre = pose[:, [L_SH, R_SH], :2].mean(axis=1)
    jumps = int(np.nansum(np.linalg.norm(np.diff(centre, axis=0), axis=1) > MAX_JUMP))
    warnings = []
    if scout_hits < 3:
        warnings.append("seat_from_other_recordings")
    if ok.mean() < 0.95:
        warnings.append("over_5pct_missing")
    if jumps > 0:
        warnings.append("position_jumps")

    f = outputs(key)
    names = [f"{t + 1}.0" for t in range(len(frames))]  # same frame names as the shipped files
    f["meta"].unlink(missing_ok=True)  # not done again until the new meta file is written
    write_json(f["skeleton"], {"positions": {
        n: {j: [round(float(v), 6) for v in pose[t, i, :3]] for i, j in enumerate(JOINTS)} if ok[t] else {}
        for t, n in enumerate(names)}})
    write_json(f["visibility"], {n: [round(float(v), 4) for v in pose[t, :, 3]] if ok[t] else []
                                 for t, n in enumerate(names)})
    meta = {"key": key, "n_frames": len(frames), "found_share": round(float(ok.mean()), 4),
            "best_attempt_share": round(float(got[order[0]].mean()), 4), "attempts": len(tries),
            "jumps": jumps, "scout_hits": scout_hits, "warnings": warnings,
            "seconds": round(time.time() - start, 1), "skeleton_bytes": f["skeleton"].stat().st_size,
            "signature": signature(seat=seat)}
    write_json(f["meta"], meta)
    return meta


# ------------------------------------------------------------------ run
def write_log(man: pd.DataFrame) -> None:
    rows = []
    for key in man["key"]:
        meta = read_json(outputs(key)["meta"])
        if meta:
            sx, sy = meta.pop("signature")["seat"]
            rows.append({**meta, "seat_x": sx, "seat_y": sy, "warnings": ";".join(meta["warnings"])})
    if rows:
        pd.DataFrame(rows).to_csv(EXTRACTED / "extraction_log.csv", index=False)


def run_step(name: str, todo: pd.DataFrame, total: int, work) -> list:
    """Run work(row) for every row; a failing video is reported and does not stop the others."""
    print(f"{name}: {total - len(todo)} of {total} already done (skipped), {len(todo)} to do", flush=True)
    failed, start = [], time.time()
    for n, r in enumerate(todo.itertuples(), start=1):
        try:
            note = work(r)
        except Exception as exc:  # noqa: BLE001
            failed.append(r.key)
            note = f"FAILED: {exc}"
        left = (time.time() - start) / n * (len(todo) - n) / 60
        print(f"  [{n}/{len(todo)}] {r.key}  {note or 'ok'}  (about {left:.0f} min left)", flush=True)
    return failed


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract BlazePose skeletons; finished videos are skipped.")
    ap.add_argument("--only", default="", help="only recordings whose key contains this text")
    ap.add_argument("--force", action="store_true", help="redo the selected recordings even if done")
    ap.add_argument("--status", action="store_true", help="report progress and stop")
    args = ap.parse_args()

    if not POSE_MODEL.is_file():
        sys.exit(f"Model file missing. Download {POSE_MODEL_URL} to {POSE_MODEL.as_posix()}")
    if hashlib.sha256(POSE_MODEL.read_bytes()).hexdigest() != POSE_MODEL_SHA256:
        sys.exit(f"{POSE_MODEL.as_posix()} is not the pinned model file (checksum differs)")

    man = pd.read_csv(PROCESSED / "manifest.csv")[["key", "id_part1", "path_video"]]
    man = man.rename(columns={"id_part1": "patient"})
    chosen = man[man["key"].str.contains(args.only, regex=False)]
    if chosen.empty:
        sys.exit(f"No recording key contains '{args.only}'")

    # The usual seat needs all recordings of a patient, so scout whole patients.
    need = man[man["patient"].isin(chosen["patient"])]
    todo = need[[not scout_done(k) for k in need["key"]]]
    if args.status and len(todo):
        print(f"scout: {len(need) - len(todo)} of {len(need)} done; extraction starts when it is finished")
        return
    if run_step("scout", todo, len(need), lambda r: scout(r.key, r.path_video)):
        sys.exit("Some videos could not be scouted; fix them and run again.")

    seats = find_seats(need)
    todo = chosen if args.force else chosen[[not is_done(k, seats[k][0]) for k in chosen["key"]]]
    if args.status:
        print(f"extract: {len(chosen) - len(todo)} of {len(chosen)} done")
        return

    def work(r):
        m = extract(r.key, r.path_video, *seats[r.key])
        return f"{m['found_share']:.0%} of {m['n_frames']} frames {' '.join(m['warnings'])}".strip()

    try:
        failed = run_step("extract", todo, len(chosen), work)
    finally:
        write_log(man)
    print(f"Finished: {len(chosen) - len(failed)} of {len(chosen)} done. "
          f"Wrote {(EXTRACTED / 'extraction_log.csv').as_posix()}")
    if failed:
        sys.exit(f"Failed ({len(failed)}), run again to retry: {', '.join(failed)}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run the same command again to continue where it left off.")
