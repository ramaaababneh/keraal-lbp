"""
Check that the shipped BlazePose skeleton follows the same person as OpenPose.

Usage:
    python src/check_skeletons.py

Reads splits.csv, manifest.csv and the raw BlazePose / OpenPose files. Excludes nothing.
Writes results/skeleton_check.csv, one row per recording:

  bp_missing_frames   frames missing from the BlazePose file
  offset_median       distance between the BlazePose shoulder centre and the patient's usual
                      OpenPose shoulder centre, in OpenPose shoulder widths (median over frames)
  share_off           share of BlazePose frames where that distance is above OFF_LIMIT
  other_position      1 if more than half of the BlazePose frames are off

The distance is measured to the MEDIAN OpenPose position (the patient is seated), so it does
not need matching frame numbers, which the files with missing frames do not have.
The shipped OpenPose files are mirrored left-right relative to BlazePose, so x is flipped first.
"""
import json

import numpy as np
import pandas as pd

from config import PROCESSED, RESULTS, VIDEO_SIZE

OFF_LIMIT = 1.0  # shoulder widths


def points(path: str, names: list[str], aspect: float) -> np.ndarray:
    """(T, len(names), 2) image positions in units of image height; NaN where missing."""
    with open(path, encoding="utf-8") as fh:
        frames = json.load(fh)["positions"]
    xy = [[(frames[k].get(n) or [np.nan, np.nan])[:2] for n in names] for k in sorted(frames, key=float)]
    return np.array(xy, dtype=float).reshape(-1, len(names), 2) * [aspect, 1]


def main() -> None:
    sp = pd.read_csv(PROCESSED / "splits.csv")
    sp = sp.merge(pd.read_csv(PROCESSED / "manifest.csv")[["key", "path_openpose"]], on="key")
    rows = []
    for r in sp.itertuples():
        w, h = VIDEO_SIZE[r.group]
        bp = points(r.path_blazepose, ["Left_shoulder", "Right_shoulder"], w / h)
        op = points(r.path_openpose, ["lShoulder", "rShoulder"], w / h)
        op[..., 0] = w / h - op[..., 0]  # undo the mirroring
        width = np.nanmedian(np.linalg.norm(op[:, 0] - op[:, 1], axis=1))
        dist = np.linalg.norm(bp.mean(axis=1) - np.nanmedian(op.mean(axis=1), axis=0), axis=1) / width
        dist = dist[~np.isnan(dist)]
        off = float((dist > OFF_LIMIT).mean()) if len(dist) else np.nan
        rows.append({"key": r.key, "exercise": r.exercise, "subject_key": r.subject_key, "include": r.include,
                     "y": r.y, "bp_n_frames": r.bp_n_frames, "bp_missing_frames": r.bp_missing_frames,
                     "offset_median": round(float(np.median(dist)), 2) if len(dist) else np.nan,
                     "share_off": round(off, 3), "other_position": int(off > 0.5)})
    d = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    d.to_csv(RESULTS / "skeleton_check.csv", index=False)

    inc = d[d["include"] == 1]
    print(f"BlazePose away from the OpenPose person in most frames: {d['other_position'].sum()} of {len(d)} "
          f"recordings, {inc['other_position'].sum()} of {len(inc)} included")
    bad = inc[inc["other_position"] == 1]
    print(pd.crosstab([bad["exercise"], bad["y"].map({1: "correct", 0: "incorrect"})], bad["subject_key"],
                      margins=True).to_string())
    print(f"Wrote {(RESULTS / 'skeleton_check.csv').as_posix()}")


if __name__ == "__main__":
    main()
