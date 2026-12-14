"""
Phase 2 - Split each recording into its two executions and measure each one.

Usage:
    python src/features.py

Reads splits.csv and skeletons_raw.npz (Step 5). Writes into the results folder:

  execution_splits.csv     split point per recording, whether the split worked, side first
  execution_features.csv   measurements of each single execution (two rows per recording)
  features.csv             recording-level features used by the models
  figures/split_*.png      split points for 3 recordings per exercise

Every recording holds two executions: CTK two arm openings; ELK and RTK one side, then the
other. The split uses one smoothed signal per exercise, taken from image positions only
(BlazePose depth is noisy):
  CTK  distance between the wrists        -> lowest point between the two openings
  ELK  left minus right wrist height      -> point where the raised arm changes
  RTK  nose offset from the shoulders + difference in visible arm length
                                          -> point where the rotation changes direction
ELK and RTK executions are then described by "active" side (arm raised / direction turned)
instead of left and right, so both executions are measured the same way.

How far somebody turns (RTK) cannot be read from BlazePose depth: the angle follows the timing
of the movement well, but its size does not match Kinect between recordings (r = 0.1). What does
match is how the picture changes when the torso turns: the shoulder line gets narrower and the
arms look shorter (r with the Kinect range -0.6 to -0.7, and 0.6 when predicted for unseen
patients). These two were chosen by their agreement with Kinect, not by the labels.

Where the split fails, the whole recording is measured twice, once per side (ELK, RTK), or
once (CTK), which gives side-symmetric features with the same columns.

Labels are per recording, so the two executions are combined into:
  <name>__worse   the execution further from a correct movement
  <name>__mean    mean of the two
  <name>__diff    difference between the two (asymmetry)
Demo and training both call recording_features().
"""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, median_filter

from config import EXERCISES, FIGURES, FPS, PROCESSED, RESULTS

NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 0, 11, 12, 13, 14, 15, 16, 23, 24

# ------------------------------------------------------------------ split settings
MIN_EXECUTION_S = 3             # shorter parts are not an execution
SEARCH = {"CTK": (.25, .75), "ELK": (.2, .8), "RTK": (.2, .8)}  # where the split may lie
# see split_point(); RTK checked against Kinect: 91% of the splits above the limit are within 3 s
MIN_QUALITY = {"CTK": .4, "ELK": .3, "RTK": .2}

# ------------------------------------------------------------------ measurements
# name -> which direction is better for a correct movement: +1 higher, -1 lower, 0 neither
# (for 0 only mean and difference are used). Taken from the written error definitions.
BETTER = {
    "CTK": {"open_arm_angle": 1, "open_wrist_height": 1, "open_elbow_height": 1,   # Error1 arms raised
            "open_width": 1, "open_elbow_width": 1,                                # Error2 arms opened
            "open_elbow_angle": 0, "open_elbow_off90": -1,                         # Error3 elbows at 90
            "closed_width": 0, "closed_elbow_height": 1, "closed_elbow_angle": 0},
    "ELK": {"other_arm_angle": -1, "other_wrist_to_hip": -1,                       # Error1 other arm down
            "lean": 1, "lean_max": 1, "head_shift": 1, "shoulder_tilt": 1,         # Error2 leans sideways
            "active_arm_angle": 1, "active_wrist_height": 1, "active_elbow_angle": 1,
            "active_reach": 1},
    "RTK": {"low_arm_angle": 1, "low_wrist_height": 1, "wrist_off_horizontal": -1,  # Error1 arms up
            "shoulder_width_min": -1, "arm_length_min": -1,                         # Error2 rotates
            "rotation": 1, "rotation_max": 1, "head_turn": 1, "arm_shortening": 1,
            "low_elbow_angle": 1, "trunk_lean": -1},
}
COMMON = {"range": 1, "duration_s": 0, "hold_s": 0, "speed": 0, "speed_max": 0,
          "hip_lift": -1, "hip_tilt": -1}                                          # Error3 buttocks
# Only what the written error definitions ask for. Leaves out duration, speed and posture habits,
# which mostly tell patients apart. Used by the "clinical" models and the feedback rules.
CLINICAL = {
    "CTK": ["open_arm_angle", "open_elbow_height", "open_wrist_height",
            "open_width", "open_elbow_width", "open_elbow_off90"],
    "ELK": ["other_arm_angle", "lean", "lean_max", "hip_tilt"],
    "RTK": ["low_wrist_height", "shoulder_width_min", "arm_length_min", "hip_tilt"],
}


def clinical_columns(exercise: str) -> dict:
    """Recording-level clinical column -> direction that is better (+1 or -1)."""
    better = COMMON | BETTER[exercise]
    return {f"{n}__{c}": better[n] for n in CLINICAL[exercise] for c in ("worse", "mean")}


def angle(a, b, c):
    """Angle at b in degrees; arrays of shape (T, 2) or (T, 3)."""
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def smooth(v: np.ndarray) -> np.ndarray:
    return gaussian_filter1d(median_filter(v, 9, mode="nearest"), 5, mode="nearest")


def _z(v: np.ndarray) -> np.ndarray:
    return (v - np.median(v)) / (v.std() + 1e-9)


def visible_arm(s, shoulder, wrist):
    return np.linalg.norm(s[:, shoulder, :2] - s[:, wrist, :2], axis=1)


def movement_signal(s: np.ndarray, exercise: str) -> np.ndarray:
    """The one signal that defines the exercise; ELK and RTK change sign with the side."""
    if exercise == "CTK":
        return smooth(np.linalg.norm(s[:, L_WR, :2] - s[:, R_WR, :2], axis=1))
    if exercise == "ELK":
        return smooth(s[:, L_WR, 1] - s[:, R_WR, 1])
    nose = smooth(s[:, NOSE, 0] - (s[:, L_SH, 0] + s[:, R_SH, 0]) / 2)
    arms = smooth(visible_arm(s, R_SH, R_WR) - visible_arm(s, L_SH, L_WR))
    return _z(nose) + _z(arms)


# ------------------------------------------------------------------ split
def split_point(v: np.ndarray, exercise: str) -> tuple[int, float]:
    """Best split frame and its quality.

    CTK: depth of the valley between the two openings, as a share of the signal's range.
    ELK, RTK: share of the signal's variance explained by "one side before, the other after".
    """
    n = len(v)
    lo, hi = SEARCH[exercise]
    i = np.arange(max(1, int(lo * n)), min(n - 1, int(hi * n)))
    if exercise == "CTK":
        before, after = np.maximum.accumulate(v), np.maximum.accumulate(v[::-1])[::-1]
        depth = np.minimum(before[i], after[i]) - v[i]
        j = depth.argmax()
        return int(i[j]), float(depth[j] / (np.ptp(v) + 1e-9))
    c = np.cumsum(v)
    m1, m2 = c[i - 1] / i, (c[-1] - c[i - 1]) / (n - i)
    gain = i * (n - i) * (m1 - m2) ** 2 / n
    j = gain.argmax()
    return int(i[j]), float(gain[j] / (((v - v.mean()) ** 2).sum() + 1e-9))


def split_executions(s: np.ndarray, exercise: str) -> dict:
    """Two executions as (start, end, active side); side is "L", "R" or "" for CTK."""
    v = movement_signal(s, exercise)
    n = len(v)
    if n < 2 * MIN_EXECUTION_S * FPS:
        ok, t, q = False, n // 2, 0.0
    else:
        t, q = split_point(v, exercise)
        ok = q >= MIN_QUALITY[exercise] and min(t, n - t) >= MIN_EXECUTION_S * FPS
    if not ok:
        sides = ("", "") if exercise == "CTK" else ("L", "R")
        parts = [(0, n, sides[0]), (0, n, sides[1])]
    elif exercise == "CTK":
        parts = [(0, t, ""), (t, n, "")]
    else:
        first = "L" if v[:t].mean() > v[t:].mean() else "R"
        parts = [(0, t, first), (t, n, "R" if first == "L" else "L")]
    return {"ok": ok, "split": t, "quality": q, "parts": parts, "signal": v}


# ------------------------------------------------------------------ measurements
def execution_features(s: np.ndarray, signal: np.ndarray, part: tuple, exercise: str,
                       neutral: dict) -> dict:
    """Measure one execution. Distances are in torso lengths, angles in degrees."""
    a, b, side = part
    e, v = s[a:b], signal[a:b]
    if side == "R":                                     # measure as if the left side were active
        v = -v
    act = (L_SH, L_EL, L_WR, L_HIP) if side != "R" else (R_SH, R_EL, R_WR, R_HIP)
    oth = (R_SH, R_EL, R_WR, R_HIP) if side != "R" else (L_SH, L_EL, L_WR, L_HIP)
    sign = 1 if side != "R" else -1                     # the patient's left is at larger x
    p, p3 = e[..., :2], e
    mid_sh, mid_hip = (p[:, L_SH] + p[:, R_SH]) / 2, (p[:, L_HIP] + p[:, R_HIP]) / 2
    top = v >= np.percentile(v, 75)                     # frames at the end position
    low = v <= np.percentile(v, 25)
    at = lambda x, m=top: float(np.median(x[m]))        # noqa: E731
    arm = lambda g: angle(p[:, g[3]], p[:, g[0]], p[:, g[1]])     # noqa: E731
    elbow = lambda g: angle(p[:, g[0]], p[:, g[1]], p[:, g[2]])   # noqa: E731
    height = lambda g, j: p[:, g[j], 1] - p[:, g[0], 1]           # above the shoulder  # noqa: E731
    trunk = mid_sh - mid_hip
    lean = np.degrees(np.arctan2(trunk[:, 0], trunk[:, 1])) - neutral["lean"]

    step = np.linalg.norm(np.diff(gaussian_filter1d(p[:, [L_WR, R_WR]], 2, axis=0), axis=0), axis=2).mean(1) * FPS
    f = {"range": float(np.percentile(v, 95) - np.percentile(v, 5)), "duration_s": (b - a) / FPS,
         "hold_s": float((v >= np.percentile(v, 5) + .8 * (np.percentile(v, 95) - np.percentile(v, 5))).sum() / FPS),
         "speed": float(step.mean()), "speed_max": float(np.percentile(step, 95)),
         "hip_lift": float(np.percentile(mid_hip[:, 1], 95) - neutral["hip_y"]),
         "hip_tilt": float(np.percentile(np.abs(p[:, L_HIP, 1] - p[:, R_HIP, 1] - neutral["hip_tilt"]), 95))}

    if exercise == "CTK":
        both = lambda fn: np.minimum(fn(act), fn(oth))  # the weaker arm  # noqa: E731
        mean = lambda fn: (fn(act) + fn(oth)) / 2       # noqa: E731
        width = np.abs(p[:, L_EL, 0] - p[:, R_EL, 0])
        ang = mean(elbow)
        f |= {"open_arm_angle": at(both(arm)), "open_wrist_height": at(both(lambda g: height(g, 2))),
              "open_elbow_height": at(both(lambda g: height(g, 1))), "open_width": at(v),
              "open_elbow_width": at(width), "open_elbow_angle": at(ang),
              "open_elbow_off90": at(np.maximum(np.abs(elbow(act) - 90), np.abs(elbow(oth) - 90))),
              "closed_width": at(v, low), "closed_elbow_height": at(both(lambda g: height(g, 1)), low),
              "closed_elbow_angle": at(ang, low)}
    elif exercise == "ELK":
        tilt = np.degrees(np.arctan2(p[:, act[0], 1] - p[:, oth[0], 1],
                                     np.abs(p[:, act[0], 0] - p[:, oth[0], 0]) + 1e-6))
        # the left arm is raised to lean to the right, so the lean away from the active arm counts
        away = -sign * lean
        f |= {"other_arm_angle": at(arm(oth)),
              "other_wrist_to_hip": at(np.linalg.norm(p[:, oth[2]] - p[:, oth[3]], axis=1)),
              "lean": at(away), "lean_max": float(np.percentile(away, 95)),
              "head_shift": at(-sign * (p[:, NOSE, 0] - mid_hip[:, 0] - neutral["nose_hip"])),
              "shoulder_tilt": at(tilt), "active_arm_angle": at(arm(act)),
              "active_wrist_height": at(height(act, 2)), "active_elbow_angle": at(elbow(act)),
              "active_reach": at(-sign * (p[:, act[2], 0] - mid_hip[:, 0]))}
    else:
        yaw = sign * (shoulder_yaw(p3) - neutral["yaw"])
        low2 = lambda fn: np.minimum(fn(act), fn(oth))  # noqa: E731
        f |= {"low_arm_angle": at(low2(arm)), "low_wrist_height": at(low2(lambda g: height(g, 2))),
              "wrist_off_horizontal": at(np.maximum(np.abs(height(act, 2)), np.abs(height(oth, 2)))),
              "shoulder_width_min": float(np.percentile(smooth(p[:, L_SH, 0] - p[:, R_SH, 0]), 5)
                                          / neutral["shoulder_width"]),
              "arm_length_min": float(np.percentile(np.minimum(smooth(visible_arm(p3, act[0], act[2])),
                                                               smooth(visible_arm(p3, oth[0], oth[2]))), 5)),
              "rotation": at(yaw), "rotation_max": float(np.percentile(yaw, 95)),
              "head_turn": at(sign * (p[:, NOSE, 0] - mid_sh[:, 0] - neutral["nose"])),
              "arm_shortening": at(visible_arm(p3, oth[0], oth[2]) - visible_arm(p3, act[0], act[2])),
              "low_elbow_angle": at(low2(elbow)), "trunk_lean": at(np.abs(lean))}
    return f


def shoulder_yaw(s: np.ndarray) -> np.ndarray:
    """Torso rotation from the shoulder line alone (hip depth is too noisy), degrees."""
    v = s[:, L_SH] - s[:, R_SH]
    return smooth(np.degrees(np.arctan2(v[:, 2], np.abs(v[:, 0]))))


def neutral_pose(s: np.ndarray, split: int) -> dict:
    """Posture between executions: first and last second and the second around the split."""
    n, h = len(s), FPS // 2
    m = np.r_[0:min(FPS, n), max(0, n - FPS):n, max(0, split - h):min(n, split + h)]
    p = s[..., :2]
    mid_sh, mid_hip = (p[:, L_SH] + p[:, R_SH]) / 2, (p[:, L_HIP] + p[:, R_HIP]) / 2
    trunk = mid_sh - mid_hip
    med = lambda x: float(np.median(x[m]))  # noqa: E731
    return {"lean": med(np.degrees(np.arctan2(trunk[:, 0], trunk[:, 1]))), "yaw": med(shoulder_yaw(s)),
            "nose": med(p[:, NOSE, 0] - mid_sh[:, 0]), "nose_hip": med(p[:, NOSE, 0] - mid_hip[:, 0]),
            "shoulder_width": float(np.percentile(smooth(p[:, L_SH, 0] - p[:, R_SH, 0]), 95)) + 1e-9,
            "hip_y": med(mid_hip[:, 1]), "hip_tilt": med(p[:, L_HIP, 1] - p[:, R_HIP, 1])}


def recording_features(s: np.ndarray, exercise: str) -> tuple[dict, list[dict], dict]:
    """Features of one normalised (T, 33, 3) recording at FPS: (combined, per execution, split)."""
    sp = split_executions(s, exercise)
    neutral = neutral_pose(s, sp["split"])
    ex = [execution_features(s, sp["signal"], part, exercise, neutral) for part in sp["parts"]]
    better = COMMON | BETTER[exercise]
    f = {}
    for name, d in better.items():
        x = np.array([ex[0][name], ex[1][name]])
        if d:
            f[f"{name}__worse"] = x.min() if d > 0 else x.max()
        f[f"{name}__mean"] = x.mean()
        f[f"{name}__diff"] = np.ptp(x)
    return f, ex, sp


SIGNALS = ["active_arm_angle", "other_arm_angle", "active_elbow_angle", "other_elbow_angle",
           "active_wrist_height", "other_wrist_height", "wrist_distance", "lean", "rotation", "nose", "shoulder_width"]


def execution_signals(s: np.ndarray, part: tuple, neutral: dict) -> np.ndarray:
    """(T, len(SIGNALS)) for the sequence model: one execution, active side first, no learned
    scaling. Angles / 30 degrees, lengths in torso lengths / 0.3."""
    a, b, side = part
    p = s[..., :2]
    sign = 1 if side != "R" else -1
    act = (L_SH, L_EL, L_WR, L_HIP) if side != "R" else (R_SH, R_EL, R_WR, R_HIP)
    oth = (R_SH, R_EL, R_WR, R_HIP) if side != "R" else (L_SH, L_EL, L_WR, L_HIP)
    mid_sh, mid_hip = (p[:, L_SH] + p[:, R_SH]) / 2, (p[:, L_HIP] + p[:, R_HIP]) / 2
    trunk = mid_sh - mid_hip
    lean = np.degrees(np.arctan2(trunk[:, 0], trunk[:, 1])) - neutral["lean"]
    out = [angle(p[:, g[3]], p[:, g[0]], p[:, g[1]]) / 30 for g in (act, oth)]
    out += [angle(p[:, g[0]], p[:, g[1]], p[:, g[2]]) / 30 for g in (act, oth)]
    out += [(p[:, g[2], 1] - p[:, g[0], 1]) / .3 for g in (act, oth)]
    out += [np.linalg.norm(p[:, L_WR] - p[:, R_WR], axis=1) / .3, -sign * lean / 30,
            sign * (shoulder_yaw(s) - neutral["yaw"]) / 30,
            sign * (p[:, NOSE, 0] - mid_sh[:, 0] - neutral["nose"]) / .3,
            (p[:, L_SH, 0] - p[:, R_SH, 0]) / neutral["shoulder_width"] / .3]
    return np.stack(out, axis=1)[a:b]


# ------------------------------------------------------------------ run
def plot_splits(sp: pd.DataFrame, raw, info: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    label = {"CTK": "distance between wrists\n(torso lengths)", "ELK": "left minus right wrist\nheight (torso lengths)",
             "RTK": "rotation signal\n(no unit)"}
    for ex in EXERCISES:
        d = sp[sp["exercise"] == ex]
        order = ["R1", "R4", "R5"]                      # one Brest, two Roscoff patients
        keys = [d[d["subject_key"].str.contains(p)]["key"].iloc[0] for p in order]
        fig, axes = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
        for ax, k in zip(axes, keys):
            r = info[k]
            t = np.arange(len(r["signal"])) / FPS
            ax.plot(t, r["signal"], color="#257de0", lw=2)
            ax.axvline(r["split"] / FPS, color="#0b0b0b", lw=1.4, ls="--")
            ax.text(r["split"] / FPS + .3, ax.get_ylim()[1], "split" if r["ok"] else "split rejected",
                    va="top", fontsize=8, color="#0b0b0b")
            ax.set_title(k, fontsize=9, loc="left", color="#0b0b0b")
            ax.set_ylabel(label[ex], fontsize=8, color="#52514e")
            ax.grid(color="#e1e0d9", lw=.7)
            ax.tick_params(labelsize=8, colors="#52514e", length=0)
            ax.spines[:].set_visible(False)
        axes[-1].set_xlabel("seconds", fontsize=9, color="#52514e")
        fig.suptitle(f"{ex}: where each recording is split into its two executions", fontsize=11, color="#0b0b0b")
        fig.tight_layout()
        fig.savefig(FIGURES / f"split_{ex}.png", dpi=110)
        plt.close(fig)


def main() -> None:
    sp = pd.read_csv(PROCESSED / "splits.csv")
    raw = np.load(PROCESSED / "skeletons_raw.npz")
    sp = sp[sp["key"].isin(raw.files)].reset_index(drop=True)
    meta_cols = ["key", "exercise", "subject_key", "fold", "include", "y"]
    splits, single, combined, info = [], [], [], {}
    for r in sp.itertuples():
        s = raw[r.key]
        f, ex, inf = recording_features(s, r.exercise)
        info[r.key] = inf
        meta = {c: getattr(r, c) for c in meta_cols}
        splits.append(meta | {"split_ok": int(inf["ok"]), "split_frame": inf["split"],
                              "split_s": round(inf["split"] / FPS, 2), "length_s": round(len(s) / FPS, 2),
                              "quality": round(inf["quality"], 3), "first_side": inf["parts"][0][2]})
        single += [meta | {"execution": i + 1, "side": inf["parts"][i][2]} | e for i, e in enumerate(ex)]
        combined.append(meta | {"split_ok": int(inf["ok"])} | f)
    FIGURES.mkdir(parents=True, exist_ok=True)
    S = pd.DataFrame(splits)
    S.to_csv(RESULTS / "execution_splits.csv", index=False)
    pd.DataFrame(single).to_csv(RESULTS / "execution_features.csv", index=False)
    pd.DataFrame(combined).to_csv(RESULTS / "features.csv", index=False)
    plot_splits(sp, raw, info)

    print("Split into two executions (all recordings / included ones):")
    for ex, d in S.groupby("exercise"):
        i = d[d["include"] == 1]
        print(f"  {ex}: {d['split_ok'].sum()} of {len(d)} / {i['split_ok'].sum()} of {len(i)}; "
              f"first side {d['first_side'].value_counts().to_dict() if ex != 'CTK' else '-'}")
    bad = S[S["split_ok"] == 0]
    print("Not split (side-symmetric features used): " + (", ".join(bad["key"]) if len(bad) else "none"))


if __name__ == "__main__":
    main()
