"""
Check our own BlazePose skeletons (extract_blazepose.py) against the videos, the shipped
BlazePose files and the Kinect.

Usage:
    python src/check_extraction.py          group1A (the test patients), as in Phase 4
    python src/check_extraction.py --new    the other extracted groups (group3, group2A, group2B)

Reads data/extracted/, labels.csv, manifest.csv and the raw BlazePose / Kinect files.
Changes nothing else. Writes:
  results/extraction_check.csv          one row per recording
  results/extraction_check_summary.txt  the same as readable tables
  with --new: results/extraction_check_new.csv and extraction_check_new_summary.txt

New groups: group3 and group2B have no annotation times, so frames are compared with the video
and the Kinect only. Whether their shipped BlazePose files are mirrored is not known, so both
orientations are compared and the closer one is kept (bp_mirrored). group3 also tests left and
right: in Error1 recordings with one arm (B1 = left, B2 = right) that arm must be the lower one.

Orientation: the shipped BlazePose files are mirrored compared with the video. Before comparing,
they are flipped (x -> 1 - x) and left/right joint names are swapped; then frames with left and
right mixed up are corrected in the same way as ours (bp_wrist_r_as_shipped = without that).

Kinect is the independent reference: another sensor, with every frame for every recording.
Columns starting with own_ are our skeletons, bp_ the shipped BlazePose; *_r are correlations
over time with Kinect, rot_*_mae is the mean absolute difference in degrees after removing each
signal's median. blank_frames are video frames without any picture (one flat colour): nobody can be
found there, so missing_visible counts only missing frames that do have a picture. The shipped files are only compared where they have all their frames.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from config import EXERCISES, EXTRACT_GROUPS, FPS, PROCESSED, RESULTS, TEST_GROUPS, VIDEO_SIZE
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


def low_arm(s, lw, rw, ls, rs) -> float:
    """How much lower the left wrist gets than the right at its highest (90th percentile), in the
    skeleton's own units; > 0: the left arm is the lower one."""
    left, right = wrist_heights(s, lw, rw, ls, rs)
    return float(np.nanpercentile(median_filter(right, SMOOTH), 90) - np.nanpercentile(median_filter(left, SMOOTH), 90))


def check_new(r) -> dict:
    """check() for the groups that are only used for training: no annotations needed."""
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
    person = r.subject_id if isinstance(r.subject_id, str) and r.subject_id else "-"
    out = {"key": r.key, "group": r.group, "exercise": r.exercise, "person": person,
           "variant": r.variant if isinstance(r.variant, str) else "", "error_type": r.error_type,
           "video_frames": meta["n_frames"], "own_frames": len(own), "kinect_frames": len(k),
           "annotated_frames": round(r.anno_end_s * FPS) if pd.notna(r.anno_end_s) else np.nan,
           "swapped_share": meta["swapped_share"], "missing_share": float((~found).mean()),
           "blank_frames": int(blank.sum()), "missing_visible": int((~found & ~blank).sum()),
           "jumps": int((np.linalg.norm(np.diff(centre, axis=0), axis=1) > JUMP * torso).sum()),
           "warnings": ";".join(meta["warnings"]), **compare("own", own, k),
           "own_low_arm": low_arm(own, L_WR, R_WR, L_SH, R_SH),
           "kinect_low_arm": low_arm(k, K_L_WR, K_R_WR, K_L_SH, K_R_SH)}
    if isinstance(r.path_blazepose, str) and r.path_blazepose:
        b, _, _ = load_blazepose(r.path_blazepose)
        out["bp_frames"] = len(b)
        if abs(len(b) - meta["n_frames"]) <= COMPLETE and np.isfinite(b[:, 0, 0]).any():
            b, _ = fill_missing(b)
            best = None
            for mirrored in (True, False):
                c = b.copy()
                if mirrored:
                    c[..., 0] = 1 - c[..., 0]
                    c = c[:, SWAP_SIDES]
                c = scaled(fix_sides(c)[0], r.group)
                n = min(len(c), len(own))
                d = float(np.median(np.linalg.norm((c[:n, MAIN] - own[:n, MAIN])[..., :2], axis=2) / torso))
                if best is None or d < best[0]:
                    best = (d, mirrored, c)
            out["bp_distance"], out["bp_mirrored"] = best[0], best[1]
            out.update(compare("bp", best[2], k))
    return out


def main_new() -> None:
    lab = pd.read_csv(PROCESSED / "labels.csv", dtype={"subject_id": str, "variant": str})
    split = pd.read_csv(PROCESSED / "splits_all.csv", dtype={"variant": str})[["key", "role", "error_type"]]
    lab = lab.merge(split, on="key").merge(pd.read_csv(PROCESSED / "manifest.csv")[["key", "path_video"]], on="key")
    lab = lab[lab["group"].isin(EXTRACT_GROUPS) & ~lab["group"].isin(TEST_GROUPS)]
    todo = [k for k in lab["key"] if not outputs(k)["meta"].is_file()]
    if todo:
        print(f"Not extracted ({len(todo)}), left out: {', '.join(todo)}")
    d = pd.DataFrame([check_new(r) for r in lab[~lab["key"].isin(todo)].itertuples()])
    d.round(4).to_csv(RESULTS / "extraction_check_new.csv", index=False)

    pd.set_option("display.width", 200)
    g = d.groupby("group")
    ann = d[d["annotated_frames"].notna()]
    L = [f"Recordings checked: {len(d)} ({', '.join(f'{k} {v}' for k, v in g.size().items())}); "
         f"not extracted: {len(todo)}", "",
         "=== 1. Frames ===",
         "  own frames = video frames: " + ", ".join(
             f"{k} {(x.own_frames == x.video_frames).sum()}/{len(x)}" for k, x in g),
         "  Kinect rows = video frames (within 1): " + ", ".join(
             f"{k} {((x.kinect_frames - x.video_frames).abs() <= 1).sum()}/{len(x)}" for k, x in g),
         f"  = {FPS} x annotated seconds (within 1), where annotated: "
         f"{((ann.video_frames - ann.annotated_frames).abs() <= 1).sum()}/{len(ann)}",
         "",
         "=== 2. Person found ===",
         g.apply(lambda x: pd.Series({
             "frames": int(x.own_frames.sum()),
             "missing %": round(100 * (x.missing_share * x.own_frames).sum() / x.own_frames.sum(), 2),
             "rec >5% missing": int((x.missing_share > .05).sum()),
             "worst %": round(100 * x.missing_share.max(), 1),
             "blank frames": int(x.blank_frames.sum()),
             "missing w/ picture": int(x.missing_visible.sum()),
             "rec with jumps": int((x.jumps > 0).sum()),
             "rec >5 jumps": int((x.jumps > 5).sum()),
             "L/R swapped %": round(100 * x.swapped_share.median(), 1)}), include_groups=False).to_string(), "",
         "=== 3. Wrist movement vs Kinect (median correlation; 1 = same movement) ===",
         d.pivot_table(index="exercise", columns="group", values="own_wrist_r", aggfunc="median")
         .reindex(EXERCISES).round(2).to_string(),
         "  recordings below 0.8: " + ", ".join(f"{k} {(x.own_wrist_r < .8).sum()}/{len(x)}" for k, x in g),
         "  wrists match Kinect's OTHER side better (left/right mixed up): "
         + ", ".join(f"{k} {(x.own_wrist_r_swapped > x.own_wrist_r).sum()}" for k, x in g), ""]
    c = d[d.get("bp_distance", pd.Series(dtype=float)).notna()] if "bp_distance" in d else d.iloc[:0]
    if len(c):
        far = c["bp_distance"] > 1
        L += ["=== 4. Ours vs shipped BlazePose, where the shipped file has every frame ===",
              "  complete shipped files: " + ", ".join(f"{k} {len(x)}" for k, x in c.groupby("group")),
              "  shipped file mirrored compared with the video: "
              + ", ".join(f"{k} {int(x.bp_mirrored.sum())}/{len(x)}" for k, x in c.groupby("group")),
              f"  more than 1 torso length apart (different person): {far.sum()}"
              + (f" ({', '.join(c[far].key)})" if 0 < far.sum() <= 10 else ""),
              f"  the others: median joint distance {c[~far].bp_distance.median():.3f} torso lengths; "
              f"wrist correlation with Kinect ours {c[~far].own_wrist_r.median():.3f}, "
              f"shipped {c[~far].bp_wrist_r.median():.3f}", ""]
    t = d[d["exercise"] == "RTK"]
    L += ["=== 5. Torso rotation vs Kinect, RTK only ===",
          t.groupby("group")[["own_rot_r", "own_rot_mae", "own_rot_range"]].median().round(2).to_string(), ""]
    a = d[(d["group"] == "G3") & d["variant"].isin(["B1", "B2"]) & (d["error_type"] == "Error1")
          & d["exercise"].isin(["CTK", "RTK"])]
    if len(a):
        want = np.where(a["variant"] == "B1", 1, -1)
        L += ["=== 6. Left and right, group3: Error1 (arm not raised) with one arm, B1 = left, B2 = right ===",
              "  the named arm is the lower one in our skeletons: " + ", ".join(
                  f"{e} {(np.sign(x.own_low_arm) == np.where(x.variant == 'B1', 1, -1)).sum()}/{len(x)}"
                  for e, x in a.groupby("exercise")),
              f"  in the Kinect: {(np.sign(a.kinect_low_arm) == want).sum()}/{len(a)}; "
              f"ours and Kinect agree: {(np.sign(a.own_low_arm) == np.sign(a.kinect_low_arm)).sum()}/{len(a)}"]
    text = "\n".join(L)
    (RESULTS / "extraction_check_new_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nWrote {(RESULTS / 'extraction_check_new.csv').as_posix()} and extraction_check_new_summary.txt")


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
    ap = argparse.ArgumentParser(description="Check our own skeletons against video, Kinect and shipped files.")
    ap.add_argument("--new", action="store_true", help="the extracted groups other than group1A")
    if ap.parse_args().new:
        main_new()
    else:
        main()
