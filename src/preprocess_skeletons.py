"""
Step 5 - Turn BlazePose files into model-ready arrays.

Usage:
    python src/preprocess_skeletons.py

Reads splits.csv (Step 4) and the skeleton files (config.SKELETON_SOURCE).
Never changes raw data. Writes into the same folder:

  skeletons_fixed.npz      X: (N, 100, 33, 3) float32, every recording resampled
                           to 100 time steps, plus keys, y, fold, group, exercise,
                           error_type, subject_key in the same order; included
                           recordings only
  skeletons_raw.npz        one normalised (T, 33, 3) array per recording at its
                           original length, stored under its key; every recording with a
                           usable skeleton, also the ones excluded for their label (the
                           disputed ones are scored separately)
  preprocess_summary.txt   coordinate ranges, frame-rate check, missing data
  sanity_wrist_height.png  mean wrist height over time, correct vs incorrect,
                           per exercise: a quick check that the signal is there

First, missing frames are filled by straight lines between their neighbours, and a short
median filter (MEDIAN_FRAMES) removes jumps of one or two frames.

Normalisation, in this order:
  1. x and z multiplied by the video's width/height ratio (BlazePose x, y are
     fractions of image width/height)
  2. y flipped so "up" is positive
  3. centred on the AVERAGE mid-hip position over the whole recording (one fixed
     point, so hip movement such as lifting off the chair is kept)
  4. scaled by the median torso length (mid-shoulder to mid-hip) as seen in the picture.
     Depth is left out on purpose: with it, one patient's shoulder width differed by 23% between
     recordings; without it, by 5%
  No rotation: torso rotation is what RTK measures, so it must stay in the data.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from config import EXERCISES, FPS, PROCESSED, VIDEO_SIZE

T_FIXED = 100
MEDIAN_FRAMES = 5       # 1/3 s

JOINTS = ["Nose", "Left_eye_inner", "Left_eye", "Left_eye_outer", "Right_eye_inner", "Right_eye",
          "Right_eye_outer", "Left_ear", "Right_ear", "Mouth_left", "Mouth_right", "Left_shoulder",
          "Right_shoulder", "Left_elbow", "Right_elbow", "Left_wrist", "Right_wrist", "Left_pinky",
          "Right_pinky", "Left_index", "Right_index", "Left_thumb", "Right_thumb", "Left_hip", "Right_hip",
          "Left_knee", "Right_knee", "Left_ankle", "Right_ankle", "Left_heel", "Right_heel",
          "Left_foot_index", "Right_foot_index"]
L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP = 11, 12, 15, 16, 23, 24


def _n(s: str) -> str:
    return re.sub(r"[^a-z]", "", str(s).lower())


JOINT_INDEX = {_n(j): i for i, j in enumerate(JOINTS)}


def _xyz(v):
    if isinstance(v, dict):
        for keys in (("x", "y", "z"), ("x_pos", "y_pos", "z_pos")):
            if all(k in v for k in keys):
                return [float(v[k]) for k in keys]
        v = list(v.values())
    if isinstance(v, (list, tuple)) and len(v) >= 3:
        return [float(c) for c in v[:3]]
    return [np.nan] * 3


def load_blazepose(path: str):
    """Return (array T x 33 x 3 with NaN for missing joints, frame keys, info dict)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and len(data) == 1:
        inner = next(iter(data.values()))
        if isinstance(inner, dict):
            data = inner
    if isinstance(data, dict):
        keys = list(data.keys())
        keys = sorted(keys, key=lambda k: float(k))
        frames = [data[k] for k in keys]
        frame_keys = np.array([float(k) for k in keys], dtype=np.float32)
    else:
        frames = list(data)
        frame_keys = np.arange(len(frames))
    arr = np.full((len(frames), 33, 3), np.nan, dtype=np.float32)
    unmatched = set()
    for t, f in enumerate(frames):
        if isinstance(f, dict):
            for pos, (name, v) in enumerate(f.items()):
                j = JOINT_INDEX.get(_n(name))
                if j is None:
                    unmatched.add(name)
                    j = pos if pos < 33 else None  # fall back to file order
                if j is not None:
                    arr[t, j] = _xyz(v)
        elif isinstance(f, (list, tuple)):
            for j, v in enumerate(f[:33]):
                arr[t, j] = _xyz(v)
    return arr, frame_keys, {"unmatched_names": sorted(unmatched)[:5]}


def fill_missing(arr: np.ndarray) -> tuple[np.ndarray, float]:
    """Linear interpolation over time for each joint coordinate; returns filled array and NaN share."""
    nan_share = float(np.isnan(arr).mean()) if arr.size else 1.0
    T = arr.shape[0]
    flat = arr.reshape(T, -1).copy()
    t = np.arange(T)
    for c in range(flat.shape[1]):
        col = flat[:, c]
        ok = ~np.isnan(col)
        if ok.all():
            continue
        flat[:, c] = np.interp(t, t[ok], col[ok]) if ok.any() else 0.0
    return flat.reshape(arr.shape), nan_share


def clean(arr: np.ndarray, group: str = "G1A") -> np.ndarray:
    """Raw (T, 33, 3) skeleton -> filled, jump-free and normalised. The demo uses this too."""
    filled = median_filter(fill_missing(arr)[0], size=(MEDIAN_FRAMES, 1, 1), mode="nearest")
    return normalise(filled, group)


def normalise(arr: np.ndarray, group: str) -> np.ndarray:
    w, h = VIDEO_SIZE[group]
    a = arr.copy()
    a[..., 0] *= w / h
    a[..., 2] *= w / h
    a[..., 1] *= -1
    mid_hip = (a[:, L_HIP] + a[:, R_HIP]) / 2
    mid_sh = (a[:, L_SH] + a[:, R_SH]) / 2
    a -= mid_hip.mean(axis=0)
    torso = np.median(np.linalg.norm((mid_sh - mid_hip)[:, :2], axis=1))
    return a / torso if torso > 1e-6 else a


def resample(arr: np.ndarray, T: int = T_FIXED) -> np.ndarray:
    src = np.linspace(0, 1, arr.shape[0])
    dst = np.linspace(0, 1, T)
    flat = arr.reshape(arr.shape[0], -1)
    out = np.stack([np.interp(dst, src, flat[:, c]) for c in range(flat.shape[1])], axis=1)
    return out.reshape(T, *arr.shape[1:]).astype(np.float32)


def count_lines(path) -> int:
    try:
        with open(path, "rb") as fh:
            return sum(1 for line in fh if line.strip())
    except (OSError, TypeError):
        return 0


def main(proc: Path) -> None:
    sp = pd.read_csv(proc / "splits.csv", dtype={"error_type": str}).fillna({"error_type": ""})
    sp = sp[~sp["exclude_reason"].fillna("").str.startswith("quality")].reset_index(drop=True)
    lab = pd.read_csv(proc / "labels.csv")[["key", "anno_end_s"]]
    sp = sp.merge(lab, on="key", how="left")

    fixed, raw, rows = [], {}, []
    for r in sp.itertuples():
        arr, fkeys, info = load_blazepose(r.path_skeleton)
        raw_range = (np.nanmin(arr[..., :2]), np.nanmax(arr[..., :2])) if np.isfinite(arr).any() else (np.nan, np.nan)
        nan_share = fill_missing(arr)[1]
        norm = clean(arr, r.group)
        raw[r.key] = norm.astype(np.float32)
        fixed.append(resample(norm))
        steps = np.diff(fkeys)
        rows.append({"key": r.key, "group": r.group, "n_frames": len(fkeys),
                     "first_key": int(fkeys[0]) if len(fkeys) else -1,
                     "last_key": int(fkeys[-1]) if len(fkeys) else -1,
                     "median_key_step": float(np.median(steps)) if len(steps) else np.nan,
                     "anno_end_s": r.anno_end_s, "kinect_rows": count_lines(r.path_kinect),
                     "nan_share": nan_share, "raw_min_xy": raw_range[0], "raw_max_xy": raw_range[1],
                     "unmatched": ";".join(info["unmatched_names"])})
    used = (sp["include"] == 1).values
    X = np.stack(fixed)[used]
    meta = pd.DataFrame(rows)
    n_all, sp = len(sp), sp[used].reset_index(drop=True)

    np.savez_compressed(proc / "skeletons_fixed.npz", X=X, keys=sp["key"].values, y=sp["y"].values,
                        fold=sp["fold"].values, group=sp["group"].values, exercise=sp["exercise"].values,
                        error_type=sp["error_type"].values, subject_key=sp["subject_key"].values)
    np.savez_compressed(proc / "skeletons_raw.npz", **raw)
    meta.to_csv(proc / "preprocess_meta.csv", index=False)

    # ------------------------------------------------ summary
    L = [f"Recordings processed: {n_all}, of which included: {len(X)}  ->  X shape {X.shape}", ""]
    L += ["=== 1. Raw BlazePose x/y value range per group (0..1 means fractions of the image) ==="]
    for g, d in meta.groupby("group"):
        L.append(f"  {g}: min {d.raw_min_xy.min():.3f}  max {d.raw_max_xy.max():.3f}")
    unmatched = meta.loc[meta["unmatched"] != "", "unmatched"].unique()
    L += [f"  joint names not matched to the 33 BlazePose names (file order used instead): "
          f"{list(unmatched[:5]) if len(unmatched) else 'none'}", ""]

    L += ["=== 2. Frame-rate check (median per group) ==="]
    L.append(f"  {'group':5} {'frames':>7} {'first key':>9} {'key step':>9} {'frames/anno_s':>14} "
             f"{'(last_key+1)/anno_s':>20} {'kinect_rows/anno_s':>19}")
    meta["fps_frames"] = meta["n_frames"] / meta["anno_end_s"]
    meta["fps_keys"] = (meta["last_key"] + 1) / meta["anno_end_s"]
    meta["fps_kinect"] = meta["kinect_rows"].replace(0, np.nan) / meta["anno_end_s"]
    for g, d in meta.groupby("group"):
        L.append(f"  {g:5} {d.n_frames.median():>7.0f} {d.first_key.median():>9.0f} {d.median_key_step.median():>9.1f} "
                 f"{d.fps_frames.median():>14.2f} {d.fps_keys.median():>20.2f} {d.fps_kinect.median():>19.2f}")
    low = (meta["fps_frames"] < 0.95 * FPS).sum()
    L += [f"  Expected: {FPS}. Kinect rows give it for every recording (min {meta['fps_kinect'].min():.2f}, "
          f"max {meta['fps_kinect'].max():.2f}).",
          f"  BlazePose files more than 5% below {FPS} (missing frames): {low} of {len(meta)}", ""]

    L += ["=== 3. Missing joint values (share of NaN before interpolation) ==="]
    for g, d in meta.groupby("group"):
        L.append(f"  {g}: median {d.nan_share.median():.3%}  max {d.nan_share.max():.3%}  "
                 f"recordings over 5%: {(d.nan_share > .05).sum()}")
    L += [""]

    summary = "\n".join(L)
    (proc / "preprocess_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)

    # ------------------------------------------------ sanity plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(EXERCISES), figsize=(13, 3.6), sharey=True)
        t = np.linspace(0, 100, T_FIXED)
        wrist = X[:, :, [L_WR, R_WR], 1].mean(axis=2)  # mean wrist height
        for ax, ex in zip(axes, EXERCISES):
            for yv, name, color in ((1, "correct", "#2a7"), (0, "incorrect", "#d44")):
                m = (sp["exercise"].values == ex) & (sp["y"].values == yv)
                if m.any():
                    mu, sd = wrist[m].mean(0), wrist[m].std(0)
                    ax.plot(t, mu, color=color, label=f"{name} (n={m.sum()})")
                    ax.fill_between(t, mu - sd, mu + sd, color=color, alpha=.15)
            ax.set_title(f"{ex}: patients (G1A)")
            ax.set_xlabel("% of recording")
            ax.legend(fontsize=8)
        axes[0].set_ylabel("wrist height (torso lengths above mean hip)")
        fig.tight_layout()
        fig.savefig(proc / "sanity_wrist_height.png", dpi=120)
        print(f"Saved {proc / 'sanity_wrist_height.png'}")
    except ImportError:
        print("matplotlib not installed: skipped the sanity plot")

    print(f"Wrote skeletons_fixed.npz, skeletons_raw.npz, preprocess_meta.csv, preprocess_summary.txt to {proc}")


if __name__ == "__main__":
    main(PROCESSED)
