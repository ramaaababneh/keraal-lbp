"""
Check our own BlazePose skeletons (extract_blazepose.py) against the videos, the shipped
BlazePose files and the Kinect.

Usage:
    python src/check_extraction.py

Reads data/extracted/, labels.csv, manifest.csv and the raw BlazePose / Kinect files.
Changes nothing else. Writes:
  results/extraction_check.csv          one row per recording
  results/extraction_check_summary.txt  the same as readable tables

Orientation: the shipped BlazePose files are mirrored compared with the video. Before comparing,
they are flipped (x -> 1 - x) and left/right joint names are swapped; then frames with left and
right mixed up are corrected in the same way as ours (bp_wrist_r_as_shipped = without that).

Kinect is the independent reference: another sensor, with every frame for every recording.
Columns starting with own_ are our skeletons, bp_ the shipped BlazePose; *_r are correlations
over time with Kinect, rot_*_mae is the mean absolute difference in degrees after removing each
signal's median. blank_frames are video frames without any picture (one flat colour): nobody can be
found there, so missing_visible counts only missing frames that do have a picture. The shipped files are only compared where they have all their frames.
"""
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from config import EXERCISES, FPS, PROCESSED, RESULTS, VIDEO_SIZE
from extract_blazepose import SWAP_SIDES, fix_sides, outputs, read_json, read_video
from preprocess_skeletons import fill_missing, load_blazepose

L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP = 11, 12, 15, 16, 23, 24
MAIN = [0, 11, 12, 13, 14, 15, 16, 23, 24]  # nose, shoulders, elbows, wrists, hips
# Kinect v2 joint order; 7 numbers per joint: x, y (up), z in metres, then a rotation
K_L_SH, K_R_SH, K_L_WR, K_R_WR, K_L_HIP, K_R_HIP = 4, 8, 6, 10, 12, 16
COMPLETE = 2        # a shipped file lacking at most this many frames counts as complete
SMOOTH = 9          # frames, median filter before comparing signals
BLANK = 3           # grey levels, a frame varying less than this is blank
JUMP = 0.25         # torso lengths between two frames (shoulder centre)


def scaled(arr: np.ndarray, group: str) -> np.ndarray:
    """Units of image height, y up."""
    w, h = VIDEO_SIZE[group]
    return arr * [w / h, -1, w / h]


def wrist_heights(s, lw, rw, ls, rs):
    """Both wrists relative to the shoulder centre, in shoulder-free units (only the shape is used)."""
    c = (s[:, ls, 1] + s[:, rs, 1]) / 2
    return s[:, lw, 1] - c, s[:, rw, 1] - c


def rotation(s, ls, rs, lh, rh, depth_sign=1):
    """Yaw of the shoulder line relative to the hip line, degrees (as in train_baselines)."""
    a, b = s[:, ls] - s[:, rs], s[:, lh] - s[:, rh]
    yaw = [np.unwrap(np.arctan2(depth_sign * v[:, 2], np.abs(v[:, 0]))) for v in (a, b)]
    return np.degrees(yaw[0] - yaw[1])


def corr(a, b) -> float:
    n = min(len(a), len(b))
    a, b = median_filter(a[:n], SMOOTH), median_filter(b[:n], SMOOTH)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-9 and b.std() > 1e-9 else np.nan


def mae(a, b) -> float:
    n = min(len(a), len(b))
    a, b = median_filter(a[:n], SMOOTH), median_filter(b[:n], SMOOTH)
    return float(np.abs((a - np.median(a)) - (b - np.median(b))).mean())


def compare(prefix: str, s: np.ndarray, k: np.ndarray) -> dict:
    """Wrist heights and torso rotation of skeleton s against Kinect k."""
    w = wrist_heights(s, L_WR, R_WR, L_SH, R_SH)
    kw = wrist_heights(k, K_L_WR, K_R_WR, K_L_SH, K_R_SH)
    same = [corr(w[0], kw[0]), corr(w[1], kw[1])]
    cross = [corr(w[0], kw[1]), corr(w[1], kw[0])]
    r, kr = rotation(s, L_SH, R_SH, L_HIP, R_HIP), rotation(k, K_L_SH, K_R_SH, K_L_HIP, K_R_HIP)
    return {f"{prefix}_wrist_r": np.nanmean(same), f"{prefix}_wrist_r_swapped": np.nanmean(cross),
            f"{prefix}_rot_r": corr(r, kr), f"{prefix}_rot_mae": mae(r, kr),
            f"{prefix}_rot_range": float(np.ptp(np.percentile(median_filter(r, SMOOTH), [5, 95])))}


def check(r) -> dict:
    meta = read_json(outputs(r.key)["meta"])
    own_raw, _, _ = load_blazepose(outputs(r.key)["skeleton"])
    found = ~np.isnan(own_raw[:, 0, 0])
    blank = np.array([f.std(axis=(0, 1)).max() < BLANK for f in read_video(r.path_video)])
    own, _ = fill_missing(own_raw)
    own = scaled(own, r.group)
    k = np.loadtxt(r.path_kinect).reshape(-1, 25, 7)[:, :, :3]
    torso = np.median(np.linalg.norm(((own[:, L_SH] + own[:, R_SH]) - (own[:, L_HIP] + own[:, R_HIP]))[:, :2] / 2,
                                     axis=1))
    centre = (own[:, L_SH, :2] + own[:, R_SH, :2]) / 2
    out = {"key": r.key, "exercise": r.exercise, "patient": r.subject_id, "include": r.include,
           "video_frames": meta["n_frames"], "own_frames": len(own), "kinect_frames": len(k),
           "annotated_frames": round(r.anno_end_s * FPS), "swapped_share": meta["swapped_share"],
           "missing_share": float((~found).mean()),
           "blank_frames": int(blank.sum()), "missing_visible": int((~found & ~blank).sum()),
           "jumps": int((np.linalg.norm(np.diff(centre, axis=0), axis=1) > JUMP * torso).sum()),
           "bp_missing_frames": r.bp_missing_frames, **compare("own", own, k)}
    if r.bp_missing_frames <= COMPLETE:
        b, _, _ = load_blazepose(r.path_blazepose)
        b, _ = fill_missing(b)
        b[..., 0] = 1 - b[..., 0]
        b = b[:, SWAP_SIDES]
        out["bp_wrist_r_as_shipped"] = compare("x", scaled(b, r.group), k)["x_wrist_r"]
        b, swapped = fix_sides(b)
        out["bp_swapped_share"] = float(swapped.mean())
        b = scaled(b, r.group)
        n = min(len(b), len(own))
        d = np.linalg.norm((b[:n, MAIN] - own[:n, MAIN])[..., :2], axis=2) / torso
        out["bp_distance"] = float(np.median(d))           # torso lengths, main joints
        out.update(compare("bp", b, k))
    return out


def main() -> None:
    lab = pd.read_csv(PROCESSED / "labels.csv")
    lab = lab.merge(pd.read_csv(PROCESSED / "splits.csv")[["key", "include"]], on="key")
    lab = lab.merge(pd.read_csv(PROCESSED / "manifest.csv")[["key", "path_video"]], on="key")
    todo = [k for k in lab["key"] if not outputs(k)["meta"].is_file()]
    if todo:
        print(f"WARNING: {len(todo)} recordings are not extracted yet and are left out")
    d = pd.DataFrame([check(r) for r in lab[~lab["key"].isin(todo)].itertuples()])
    d.round(4).to_csv(RESULTS / "extraction_check.csv", index=False)

    pd.set_option("display.width", 200)
    ok = (d["own_frames"] == d["video_frames"]) & ((d["video_frames"] - d["annotated_frames"]).abs() <= 1)
    L = [f"Recordings checked: {len(d)}", "",
         "=== 1. Frames ===",
         f"  frames = video frames = {FPS} x annotated seconds (within 1): {ok.sum()} of {len(d)}",
         f"  frames with nobody found: {(d.missing_share * d.own_frames).sum():.0f} of {d.own_frames.sum()}; "
         f"recordings missing over 5%: {(d.missing_share > .05).sum()}; worst {d.missing_share.max():.1%}",
         f"  blank video frames: {d.blank_frames.sum()} in {(d.blank_frames > 0).sum()} recordings; "
         f"missing although there is a picture: {d.missing_visible.sum()} frames, "
         f"at most {d.missing_visible.max()} in one recording",
         f"  recordings with position jumps: {(d.jumps > 0).sum()}; over 5 jumps: {(d.jumps > 5).sum()}", "",
         "=== 2. Wrist movement vs Kinect (median correlation; 1 = same movement) ===",
         d.pivot_table(index="exercise", columns="patient", values="own_wrist_r", aggfunc="median")
         .reindex(EXERCISES).round(2).to_string(),
         f"  recordings below 0.8: {(d.own_wrist_r < .8).sum()} of {len(d)}", ""]
    bad = d[d["bp_missing_frames"] > FPS * 2]
    L += ["=== 3. Recordings whose shipped file lacks over 2 s (including the broken ones) ===",
          f"  {len(bad)} recordings; ours: median wrist correlation {bad.own_wrist_r.median():.2f}, "
          f"below 0.8: {(bad.own_wrist_r < .8).sum()}, missing over 5%: {(bad.missing_share > .05).sum()}", ""]
    c = d[d["bp_distance"].notna()]
    far = c["bp_distance"] > 1
    L += ["=== 4. Ours vs shipped BlazePose, where the shipped file is complete ===",
          f"  {len(c)} recordings; the two are more than 1 torso length apart (different person) in {far.sum()}",
          f"  the other {(~far).sum()}: median joint distance {c[~far].bp_distance.median():.3f} torso lengths "
          f"(95th percentile {c[~far].bp_distance.quantile(.95):.3f})",
          "  wrist correlation with Kinect on those: "
          f"ours {c[~far].own_wrist_r.median():.3f}, shipped {c[~far].bp_wrist_r.median():.3f}", ""]
    t = d[d["exercise"] == "RTK"]
    L += ["=== 5. Torso rotation vs Kinect, RTK only ===",
          t.groupby("patient")[["own_rot_r", "own_rot_mae", "own_rot_range", "bp_rot_r", "bp_rot_mae"]]
          .median().round(2).to_string(),
          f"  all RTK: ours r {t.own_rot_r.median():.2f}, error {t.own_rot_mae.median():.1f} deg; "
          f"shipped r {t.bp_rot_r.median():.2f}, error {t.bp_rot_mae.median():.1f} deg"]
    text = "\n".join(L)
    (RESULTS / "extraction_check_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nWrote {(RESULTS / 'extraction_check.csv').as_posix()} and extraction_check_summary.txt")


if __name__ == "__main__":
    main()
