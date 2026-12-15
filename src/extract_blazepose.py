"""
Extract our own BlazePose skeletons from the videos, locked onto the patient.

Usage:
    python src/extract_blazepose.py              all videos; safe to stop and run again
    python src/extract_blazepose.py --status     only report what is done
    python src/extract_blazepose.py --only R4    only recordings whose key contains "R4"
    python src/extract_blazepose.py --force      redo the selected recordings
    python src/extract_blazepose.py --workers 3  several videos at once (each about 1 GB of memory);
                                                 every video gives the same result as with one

RESUMING: a video that is already done is skipped. Done means its meta file exists, was made
with the same settings (MediaPipe version, model file, seat, SETTINGS below), and its skeleton
and visibility files are there. Files are written under a temporary name and renamed, and the
meta file is written last, so stopping at any moment never leaves a half-written result that
looks finished: that one video is simply redone.

Two steps, both resumable:
  1. scout   find where people sit in a few frames of every video. Other people are visible in
             some videos (e.g. group2A S2 and some group2B: someone at the image edge), so only
             people near where the Kinect sees the exercising person count (left-right position;
             the Kinect-to-image mapping is fitted per camera on all its recordings, robustly).
             A person's usual seat is the median over that person's recordings (group2B has no
             person names: each recording alone); the seat in one recording is the median of the
             people found near it.
  2. extract track one person in a square crop around the seat, on every video frame. If
             frames are missing, other crops (and playing the video backwards) fill them.
             Only the patient is ever tracked or saved.
             Every frame is measured twice, as it is and mirrored, and the two are averaged.
             Checked against Kinect on 18 recordings (one per patient and exercise): better
             wrists (mean r .87 -> .92 together with the thinner line removal), better RTK
             rotation (.57 -> .72) and less jitter. Larger crops or a third pass added nothing.

UPRIGHT: BlazePose sometimes fits a person upside down (hips above shoulders; group3 P3 in about
12,000 frames, group1A in 15). People here sit upright, so such poses are rejected, in the scout and
in tracking; other attempts then fill those frames (since version 5, 2026-12-16).

DRAWN SKELETON: the dataset's videos have an orange skeleton drawn on the patient. It is painted
over in memory before MediaPipe sees the frame, because other videos (the demo) do not have it.

LEFT/RIGHT: with blurred faces BlazePose cannot always tell front from back, and swaps all left
and right joints in some frames. Patients sit facing the camera, so their left side must be on
the right of the image; frames where it is not are swapped back (swapped_share in the meta file).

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
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks.python import BaseOptions, vision

from config import EXTRACT_GROUPS, EXTRACTED, FPS, POSE_MODEL, POSE_MODEL_SHA256, POSE_MODEL_URL, PROCESSED
from preprocess_skeletons import JOINTS

# Changing anything here makes finished videos count as not done.
SETTINGS = {
    "version": 5,                  # raise this when the extraction code changes its results
    "scout_frames": 16,
    "scout_confidence": 0.3,
    # [crop side (share of image width), share of the crop above the shoulders, confidence,
    #  play backwards], tried in this order until enough frames are found
    "attempts": [[0.60, 0.35, 0.5, 0], [0.60, 0.50, 0.3, 0], [0.75, 0.35, 0.5, 0], [0.50, 0.35, 0.3, 0],
                 [0.60, 0.35, 0.3, 1], [0.50, 0.50, 0.3, 1], [0.75, 0.50, 0.3, 1]],
    "mirror": True,                # average each attempt with a left-right mirrored one
    "line_dilate": 3, "inpaint_radius": 2,  # drawn-skeleton removal, pixels
    "enough": 0.99,                # stop trying once this share of frames is found
    "max_dx": 0.12, "max_dy": 0.15,  # shoulder centre may be this far from the seat
    "seat_radius": 0.15,           # recording seat vs the patient's usual seat
    "upright": True,               # reject poses with the hips above the shoulders
    "kinect_dx": 0.08,             # scout hits this far (image width) from the Kinect's person are others
}
MAX_JUMP = 0.06                    # shoulder-centre move between two frames that is suspicious
L_SH, R_SH, L_HIP, R_HIP = 11, 12, 23, 24


def _other_side(name: str) -> str:
    for a, b in (("Left", "Right"), ("Right", "Left"), ("left", "right"), ("right", "left")):
        if a in name:
            return name.replace(a, b)
    return name


SWAP_SIDES = [JOINTS.index(_other_side(j)) for j in JOINTS]  # pose[:, SWAP_SIDES] swaps left and right


def fix_sides(pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Undo left/right swaps for somebody facing the camera. pose is (T, 33, >=1) in the orientation
    of the video. Returns the corrected copy and which frames were swapped."""
    gap = (pose[:, L_SH, 0] - pose[:, R_SH, 0]) + (pose[:, L_HIP, 0] - pose[:, R_HIP, 0])
    swapped = gap < 0  # False for missing frames
    out = pose.copy()
    out[swapped] = pose[swapped][:, SWAP_SIDES]
    return out, swapped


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
def read_video(path: str, clean: bool = False) -> list:
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(remove_drawn_skeleton(frame) if clean else frame)
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if not frames or len(frames) != expected:
        raise RuntimeError(f"read {len(frames)} of {expected} frames from {path}")
    return frames


def is_upright(p: np.ndarray) -> bool:
    """Hips below the shoulders in the image (y grows downwards). p is (33, >=2) for one pose."""
    return bool(p[[L_HIP, R_HIP], 1].mean() > p[[L_SH, R_SH], 1].mean())


def remove_drawn_skeleton(frame: np.ndarray) -> np.ndarray:
    """Paint over the thin orange skeleton that is drawn into the dataset's videos (a copy; the
    video file is not changed). The demo's videos have no such lines, so the model must not see them."""
    b, g, r = (frame[..., i].astype(int) for i in range(3))
    orange = ((b < 95) & (g > 78) & (g < 145) & (r > 165) & (r - g > 70)).astype(np.uint8)
    thick = cv2.morphologyEx(orange, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))  # background, not lines
    lines = orange & ~cv2.dilate(thick, np.ones((5, 5), np.uint8)) & 1
    grow = np.ones((SETTINGS["line_dilate"],) * 2, np.uint8)
    return cv2.inpaint(frame, cv2.dilate(lines, grow), SETTINGS["inpaint_radius"], cv2.INPAINT_TELEA)


def landmarker(mode, num_poses: int, c: float):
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


def crop_box(seat, side_share: float, above: float, w: int, h: int):
    # side_share is a share of a 4:3 image's width, so a wider video (group3, 16:9) gets the same
    # crop compared with its height (people fill the same share of the height in every group)
    side = min(int(side_share * min(w, h * 4 / 3)), h)
    x0 = int(np.clip(seat[0] * w - side / 2, 0, w - side))
    y0 = int(np.clip(seat[1] * h - side * above, 0, h - side))
    return x0, y0, side


# ------------------------------------------------------------------ step 1: scout
def scout(key: str, video: str) -> None:
    frames = read_video(video, clean=True)
    h, w = frames[0].shape[:2]
    people = []
    with landmarker(vision.RunningMode.IMAGE, 3, SETTINGS["scout_confidence"]) as lm:
        for i in np.linspace(0, len(frames) - 1, SETTINGS["scout_frames"]).astype(int):
            for x0 in (0, (w - h) // 2, w - h):  # left, middle and right square of the image
                box = (x0, 0, h)
                for pose in lm.detect(crop_image(frames[i], box)).pose_landmarks:
                    p = to_full_image(pose, box, w, h)
                    if SETTINGS["upright"] and not is_upright(p):
                        continue
                    c = p[[L_SH, R_SH], :2].mean(axis=0)
                    people.append([int(i), round(float(c[0]), 4), round(float(c[1]), 4)])
    write_json(outputs(key)["scout"], {"signature": signature(), "people": people})


def kinect_position(path) -> float:
    """Left-right position of the Kinect's person: median shoulder-centre x / depth (NaN if unusable)."""
    try:
        k = np.loadtxt(path).reshape(-1, 25, 7)[:, :, :3]
    except (OSError, ValueError, TypeError):
        return np.nan
    c = (k[:, 4] + k[:, 8]) / 2  # Kinect v2 left and right shoulder
    c = c[c[:, 2] > 0.1]
    return float(np.median(c[:, 0] / c[:, 2])) if len(c) else np.nan


def kinect_to_image(man: pd.DataFrame, found: dict) -> dict:
    """key -> image x where the Kinect sees the exercising person (NaN if unknown). Fitted per
    camera (group and site) as a straight line from Kinect x / depth to the median scout x of each
    recording, refitted without recordings far off (other people), so the majority decides."""
    out = {}
    for _, cam in man.groupby("camera"):
        kx = cam["kinect_x"].to_numpy()
        sx = np.array([np.median(found[k][:, 0]) if len(found[k]) else np.nan for k in cam["key"]])
        use = np.isfinite(kx) & np.isfinite(sx)
        fit = None
        for _ in range(5):
            if use.sum() < 5 or np.ptp(kx[use]) < 1e-6:
                break
            fit = np.polyfit(kx[use], sx[use], 1)
            use = np.isfinite(kx) & np.isfinite(sx) & (np.abs(np.polyval(fit, kx) - sx) < 0.05)
        for k, x in zip(cam["key"], kx):
            out[k] = float(np.polyval(fit, x)) if fit is not None and np.isfinite(x) else np.nan
    return out


def find_seats(need: pd.DataFrame, man: pd.DataFrame) -> dict:
    """key -> (seat [x, y], number of scout hits behind it) for the recordings in need. The
    Kinect-to-image mapping is fitted on every scouted recording in man."""
    raw = {}
    for k in man["key"]:
        s = read_json(outputs(k)["scout"])
        if s is not None:
            raw[k] = np.array(s["people"], dtype=float).reshape(-1, 3)[:, 1:]
    where = kinect_to_image(man[man["key"].isin(raw)], raw)
    found = {}
    for k in need["key"]:  # keep the exercising person only
        x = where.get(k, np.nan)
        found[k] = raw[k][np.abs(raw[k][:, 0] - x) < SETTINGS["kinect_dx"]] if np.isfinite(x) else raw[k]
    seats = {}
    for _, recs in need.groupby("patient"):  # one person; a recording on its own if nobody is named
        hits = [found[k] for k in recs["key"] if len(found[k])]
        if not hits:  # nobody near the Kinect's person: fall back to everybody found
            print(f"  seat: nobody near the Kinect position in {', '.join(recs['key'])}; using all people found",
                  flush=True)
            found.update({k: raw[k] for k in recs["key"]})
            hits = [found[k] for k in recs["key"] if len(found[k])]
            if not hits:
                continue
        usual = np.median(np.concatenate(hits), axis=0)
        for k in recs["key"]:
            xy = found[k]
            near = xy[np.linalg.norm(xy - usual, axis=1) < SETTINGS["seat_radius"]]
            seat = np.median(near, axis=0) if len(near) >= 3 else usual
            seats[k] = ([round(float(v), 3) for v in seat], len(near))
    return seats


# ------------------------------------------------------------------ step 2: extract
def track(frames: list, seat, side_share: float, above: float, confidence: float, backwards: bool,
          mirror: bool = False) -> np.ndarray:
    """(T, 33, 4); NaN where nobody is found or the person found is not in the patient's seat.
    mirror: work on the left-right mirrored frames (mirrored one at a time, to save memory)."""
    h, w = frames[0].shape[:2]
    box = crop_box(seat, side_share, above, w, h)
    out = np.full((len(frames), len(JOINTS), 4), np.nan)
    order = range(len(frames))[::-1] if backwards else range(len(frames))
    with landmarker(vision.RunningMode.VIDEO, 1, confidence) as lm:
        for n, t in enumerate(order):
            frame = np.ascontiguousarray(frames[t][:, ::-1]) if mirror else frames[t]
            poses = lm.detect_for_video(crop_image(frame, box), int(n * 1000 / FPS)).pose_landmarks
            if poses:
                p = to_full_image(poses[0], box, w, h)
                d = np.abs(p[[L_SH, R_SH], :2].mean(axis=0) - seat)
                if d[0] <= SETTINGS["max_dx"] and d[1] <= SETTINGS["max_dy"] and (
                        not SETTINGS["upright"] or is_upright(p)):
                    out[t] = p
    return out


def track_both_ways(frames: list, seat, *how) -> tuple[np.ndarray, np.ndarray]:
    """track() on the frames and on their mirror image, averaged where both found the patient.

    Left and right are corrected in each pass first. Returns the pose and, per frame, whether
    sides were swapped in either pass.
    """
    if not SETTINGS["mirror"]:
        return fix_sides(track(frames, seat, *how))
    with ThreadPoolExecutor(2) as pool:                 # both passes at once; same result, less waiting
        one = pool.submit(track, frames, seat, *how)
        two = pool.submit(track, frames, [1 - seat[0], seat[1]], *how, mirror=True)
        (pose, swapped), flipped = fix_sides(one.result()), two.result()
    flipped = flipped[:, SWAP_SIDES]
    flipped[..., 0] = 1 - flipped[..., 0]
    flipped, swapped2 = fix_sides(flipped)
    a, b = np.isnan(pose), np.isnan(flipped)
    both = np.where(a, flipped, np.where(b, pose, (pose + flipped) / 2))
    return both, swapped | swapped2


def best_pose(frames: list, seat) -> tuple[np.ndarray, np.ndarray, list]:
    """All attempts combined: the most complete one, its gaps filled from the others. Used for the
    training data and by the demo. Returns pose, swapped frames and the share found per attempt."""
    tries, swaps = [], []
    for side, above, confidence, backwards in SETTINGS["attempts"]:
        pose, swapped = track_both_ways(frames, seat, side, above, confidence, bool(backwards))
        tries.append(pose)
        swaps.append(swapped)
        got = [~np.isnan(a[:, 0, 0]) for a in tries]
        if np.any(got, axis=0).mean() >= SETTINGS["enough"]:
            break
    order = sorted(range(len(tries)), key=lambda i: -got[i].sum())  # most complete attempt first
    pose, swapped = tries[order[0]].copy(), swaps[order[0]].copy()
    for i in order[1:]:
        fill = np.isnan(pose[:, 0, 0]) & got[i]
        pose[fill], swapped[fill] = tries[i][fill], swaps[i][fill]
    return pose, swapped, [float(got[i].mean()) for i in order]


def extract(key: str, video: str, seat: list, scout_hits: int) -> dict:
    start = time.time()
    frames = read_video(video, clean=True)
    pose, swapped, shares = best_pose(frames, seat)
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
            "best_attempt_share": round(shares[0], 4), "attempts": len(shares),
            "jumps": jumps, "swapped_share": round(float(swapped.sum() / max(ok.sum(), 1)), 4),
            "scout_hits": scout_hits, "warnings": warnings,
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


def scout_job(key: str, video: str) -> str:
    scout(key, video)
    return ""


def extract_job(key: str, video: str, seat: list, scout_hits: int) -> str:
    m = extract(key, video, seat, scout_hits)
    return f"{m['found_share']:.0%} of {m['n_frames']} frames {' '.join(m['warnings'])}".strip()


def run_step(name: str, jobs: list, total: int, work, workers: int = 1) -> list:
    """Run work(*args) for every (key, args) in jobs, in `workers` processes at once; a failing
    video is reported and does not stop the others. Returns the keys that failed."""
    print(f"{name}: {total - len(jobs)} of {total} already done (skipped), {len(jobs)} to do", flush=True)
    failed, start = [], time.time()

    def report(n, key, note):
        left = (time.time() - start) / n * (len(jobs) - n) / 60
        print(f"  [{n}/{len(jobs)}] {key}  {note or 'ok'}  (about {left:.0f} min left)", flush=True)

    if workers <= 1 or len(jobs) <= 1:
        for n, (key, args) in enumerate(jobs, start=1):
            try:
                note = work(*args)
            except Exception as exc:  # noqa: BLE001
                failed.append(key)
                note = f"FAILED: {exc}"
            report(n, key, note)
        return failed
    pool = ProcessPoolExecutor(workers)
    try:
        futures = {pool.submit(work, *args): key for key, args in jobs}
        for n, fut in enumerate(as_completed(futures), start=1):
            try:
                note = fut.result()
            except Exception as exc:  # noqa: BLE001
                failed.append(futures[fut])
                note = f"FAILED: {exc}"
            report(n, futures[fut], note)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return failed


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract BlazePose skeletons; finished videos are skipped.")
    ap.add_argument("--only", default="", help="only recordings whose key contains this text")
    ap.add_argument("--force", action="store_true", help="redo the selected recordings even if done")
    ap.add_argument("--status", action="store_true", help="report progress and stop")
    ap.add_argument("--workers", type=int, default=1, help="videos processed at once (default 1)")
    args = ap.parse_args()

    if not POSE_MODEL.is_file():
        sys.exit(f"Model file missing. Download {POSE_MODEL_URL} to {POSE_MODEL.as_posix()}")
    if hashlib.sha256(POSE_MODEL.read_bytes()).hexdigest() != POSE_MODEL_SHA256:
        sys.exit(f"{POSE_MODEL.as_posix()} is not the pinned model file (checksum differs)")

    man = pd.read_csv(PROCESSED / "manifest.csv")
    man = man[man["group"].isin(EXTRACT_GROUPS)]  # config.EXTRACT_GROUPS, in that order
    man = man.iloc[np.argsort(man["group"].map(EXTRACT_GROUPS.index).to_numpy(), kind="stable")]
    # the person: group + person id (G1A R1, G2A S1, G3 P1); without one (G2B), each recording alone
    named = man["person"].notna() & (man["person"].astype(str) != "")
    man = man.assign(patient=np.where(named, man["group"] + "-" + man["person"].astype(str), man["key"]))
    man = man.assign(camera=man["group"] + "-" + man["site"].fillna("").astype(str),
                     kinect_x=[kinect_position(p) for p in man["path_kinect"]])
    man = man[["key", "patient", "path_video", "camera", "kinect_x"]]
    chosen = man[man["key"].str.contains(args.only, regex=False)]
    if chosen.empty:
        sys.exit(f"No recording key contains '{args.only}'")

    # The usual seat needs all recordings of a patient, so scout whole patients.
    need = man[man["patient"].isin(chosen["patient"])]
    todo = need[[not scout_done(k) for k in need["key"]]]
    if args.status and len(todo):
        print(f"scout: {len(need) - len(todo)} of {len(need)} done; extraction starts when it is finished")
        return
    unreadable = run_step("scout", [(r.key, (r.key, r.path_video)) for r in todo.itertuples()], len(need),
                          scout_job, args.workers)
    if unreadable:  # e.g. videos that do not open; the rest go on, these are listed at the end
        print(f"Skipped, could not be read ({len(unreadable)}): {', '.join(unreadable)}", flush=True)
        need = need[~need["key"].isin(unreadable)]
        chosen = chosen[~chosen["key"].isin(unreadable)]

    seats = find_seats(need, man)
    lost = [k for k in chosen["key"] if k not in seats]
    if lost:
        print(f"Skipped, nobody found by the scout ({len(lost)}): {', '.join(lost)}", flush=True)
        chosen = chosen[~chosen["key"].isin(lost)]
        unreadable = unreadable + lost
    todo = chosen if args.force else chosen[[not is_done(k, seats[k][0]) for k in chosen["key"]]]
    if args.status:
        print(f"extract: {len(chosen) - len(todo)} of {len(chosen)} done")
        return

    try:
        failed = run_step("extract", [(r.key, (r.key, r.path_video, *seats[r.key])) for r in todo.itertuples()],
                          len(chosen), extract_job, args.workers)
    finally:
        write_log(man)
    print(f"Finished: {len(chosen) - len(failed)} of {len(chosen)} done. "
          f"Wrote {(EXTRACTED / 'extraction_log.csv').as_posix()}")
    if unreadable:
        print(f"Not extracted, video could not be read ({len(unreadable)}): {', '.join(unreadable)}")
    if failed:
        sys.exit(f"Failed ({len(failed)}), run again to retry: {', '.join(failed)}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run the same command again to continue where it left off.")
