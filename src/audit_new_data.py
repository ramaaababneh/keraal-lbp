"""
Phase 9 - Audit of all Keraal groups (read only).

Usage:
    python src/audit_new_data.py              measure every recording, then summarise
    python src/audit_new_data.py --summary    labels and summary again from results/audit_v2/measurements.csv

Never changes data/raw. Writes results/audit_v2/:
  measurements.csv the slow part (videos and skeleton files), one row per recording
  recordings.csv   one row per recording: files present, video facts, frame counts of every
                   modality, drawn-skeleton share, blank frames, execution split on the shipped
                   BlazePose, body measurements from the Kinect, labels
  summary.txt      the tables quoted in docs/audit_v2.md

Body measurements: median bone lengths of the Kinect skeleton (metres, 3D). They are used to ask
whether group1B (unlabelled patients, no person ID) contains the six group1A patients.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from build_manifest import parse_anvil, recording_key
from config import FPS, RAW, RESULTS

OUT = RESULTS / "audit_v2"
ALL_GROUPS = {"G1A": "group1A", "G1B": "group1B", "G2A": "group2A", "G2B": "group2B", "G3": "group3"}
MODALITIES = {"blazepose": "BP", "kinect": "Kinect", "openpose": "OP", "vicon": "Vicon", "videos": "Anon"}
# Kinect joints (readme): 0 SpineBase, 2 Neck, 3 Head, 4/8 shoulder L/R, 5/9 elbow, 6/10 wrist,
# 12/16 hip, 13/17 knee, 20 SpineShoulder
BONES = {"shoulder_width": [(4, 8)], "upper_arm": [(4, 5), (8, 9)], "forearm": [(5, 6), (9, 10)],
         "spine": [(0, 20)], "neck_head": [(20, 3)], "hip_width": [(12, 16)], "thigh": [(12, 13), (16, 17)]}
SAMPLE_FULL_COUNT = 10    # every n-th video is also counted frame by frame


# ------------------------------------------------------------------ inventory
def inventory() -> pd.DataFrame:
    rec = {}
    for g, folder in ALL_GROUPS.items():
        for mod, token in MODALITIES.items():
            d = RAW / folder / mod
            if not d.is_dir():
                continue
            for f in sorted(d.iterdir()):                      # direct children: skips kinect/results
                if f.is_file() and not f.name.startswith("."):
                    k = recording_key(f.stem, token)
                    rec.setdefault(k, {"key": k, "group": g})[f"path_{mod}"] = f.as_posix()
        for a in ("A", "B"):
            d = RAW / folder / f"annotator{a}"
            for f in sorted(d.glob("*.anvil")) if d.is_dir() else []:
                if not f.name.startswith("."):
                    rec.setdefault(f.stem, {"key": f.stem, "group": g})[f"path_anno_{a}"] = f.as_posix()
    df = pd.DataFrame(rec.values()).sort_values("key").reset_index(drop=True)
    parts = df["key"].str.split("-")
    df["exercise"] = parts.str[1]
    is3 = df["group"] == "G3"
    # G1A/G2A: G-EX-subject-site-number; G1B/G2B: G-EX-site-number; G3: G-EX-PxTy-Unknown-label-rep
    df["subject"] = np.where(df["group"].isin(["G1A", "G2A"]), parts.str[2],
                             np.where(is3, parts.str[2].str.extract(r"(P\d+)")[0], ""))
    df["site"] = np.where(is3, "", parts.str[-2])
    df["trial"] = np.where(is3, parts.str[2].str.extract(r"(T\d+)")[0], "")
    df["g3_label"] = np.where(is3, parts.str[4], "")
    return df


# ------------------------------------------------------------------ one recording
def blazepose_facts(path: str, w: int, h: int, exercise: str) -> dict:
    from features import split_executions
    from preprocess_skeletons import fill_missing, load_blazepose
    arr, keys, _ = load_blazepose(path)
    out = {"bp_frames": len(keys), "bp_last_key": float(keys[-1]) if len(keys) else np.nan}
    if len(keys) < 2 * 3 * FPS:
        return out
    a = fill_missing(arr)[0]
    a[..., 0] *= w / h
    a[..., 1] *= -1
    mid_hip, mid_sh = a[:, [23, 24]].mean(1), a[:, [11, 12]].mean(1)
    a = (a - mid_hip.mean(0)) / max(np.median(np.linalg.norm((mid_sh - mid_hip)[:, :2], axis=1)), 1e-6)
    sp = split_executions(a, exercise)
    return out | {"split_ok": int(sp["ok"]), "split_quality": round(sp["quality"], 3),
                  "split_at": round(sp["split"] / max(len(keys), 1), 3)}


def kinect_facts(path: str) -> dict:
    try:
        k = pd.read_csv(path, sep=r"\s+", header=None).to_numpy(float)
    except Exception as exc:  # noqa: BLE001
        return {"kinect_error": exc.__class__.__name__}
    out = {"kinect_rows": len(k), "kinect_cols": k.shape[1]}
    if k.shape[1] != 175 or len(k) == 0:
        return out
    p = k.reshape(len(k), 25, 7)[..., :3]
    good = np.abs(p).sum(axis=(1, 2)) > 0
    out["kinect_zero_rows"] = int((~good).sum())
    p = p[good]
    if len(p):
        for name, pairs in BONES.items():
            out[f"body_{name}"] = round(float(np.mean([np.median(np.linalg.norm(p[:, i] - p[:, j], axis=1))
                                                       for i, j in pairs])), 4)
        out["kinect_depth_m"] = round(float(np.median(p[:, 0, 2])), 3)
    return out


def count_positions(path: str) -> dict:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        pos = d["positions"] if isinstance(d, dict) and "positions" in d else d
        keys = sorted(float(x) for x in pos)
        return {"op_frames": len(keys), "op_last_key": keys[-1] if keys else np.nan}
    except Exception as exc:  # noqa: BLE001
        return {"op_error": exc.__class__.__name__}


def video_facts(path: str, full_count: bool) -> dict:
    import cv2
    from extract_blazepose import remove_drawn_skeleton
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return {"video_error": "cannot open"}
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    out = {"video_frames": n, "video_fps_label": round(cap.get(cv2.CAP_PROP_FPS), 2),
           "video_w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "video_h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
           "video_codec": "".join(chr((fourcc >> 8 * i) & 255) for i in range(4)).strip("\x00 ")}
    drawn, blank = [], 0
    for share in (.25, .5, .75):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * share))
        ok, frame = cap.read()
        if not ok:
            continue
        if frame.std() < 3:                                    # flat grey frame
            blank += 1
            continue
        drawn.append(float((remove_drawn_skeleton(frame) != frame).any(axis=2).mean()))
    out["drawn_share"] = round(float(np.median(drawn)), 5) if drawn else np.nan
    out["blank_of_3"] = blank
    if full_count:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        m = 0
        while cap.grab():
            m += 1
        out["video_frames_counted"] = m
    cap.release()
    return out


def measure(row: dict) -> dict:
    out = {"key": row["key"]}
    w, h = 480, 360
    try:
        if isinstance(row.get("path_videos"), str):
            out |= video_facts(row["path_videos"], row["full_count"])
            w, h = out.get("video_w") or w, out.get("video_h") or h
        if isinstance(row.get("path_blazepose"), str):
            out |= blazepose_facts(row["path_blazepose"], w, h, row["exercise"])
        if isinstance(row.get("path_kinect"), str):
            out |= kinect_facts(row["path_kinect"])
        if isinstance(row.get("path_openpose"), str):
            out |= count_positions(row["path_openpose"])
        if isinstance(row.get("path_vicon"), str):
            with open(row["path_vicon"], "rb") as fh:
                out["vicon_rows"] = sum(1 for line in fh if line.strip())
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{exc.__class__.__name__}: {exc}"
    return out


# ------------------------------------------------------------------ labels
def annotation_labels(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in df.itertuples():
        out = {"key": r.key}
        for a in ("A", "B"):
            p = getattr(r, f"path_anno_{a}", None)
            if isinstance(p, str):
                els = parse_anvil(Path(p))
                ev = [e["value"] for e in els if e["track"].strip().lower() == "global evaluation"
                      and e["attribute"].strip().lower() == "evaluation"]
                ty = [e["value"] for e in els if e["track"].strip().lower() == "global error"
                      and e["attribute"].strip().lower() == "type"]
                ends, bad = [], 0
                for e in els:
                    for t in ("start", "end"):
                        try:
                            v = float(e[t]) if e.get(t) else None
                        except ValueError:
                            bad += 1                           # e.g. 'tart:' instead of a number
                            continue
                        if t == "end" and v is not None and e["track"].strip().lower() == "global evaluation":
                            ends.append(v)
                out[f"eval_{a}"] = "|".join(dict.fromkeys(ev))
                out[f"bad_times_{a}"] = bad
                out[f"type_{a}"] = "|".join(dict.fromkeys(ty))
                out[f"anno_end_{a}"] = max(ends) if ends else np.nan
        rows.append(out)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ summary
def body_check(df: pd.DataFrame, L: list) -> None:
    cols = [c for c in df if c.startswith("body_")]
    b = df.dropna(subset=cols).copy()
    a = b[b.group == "G1A"]
    mu, sd = a[cols].mean(), a[cols].std()
    z = (b[cols] - mu) / sd
    pat = a.groupby("subject")[cols].median()
    zc = (pat - mu) / sd
    # leave-one-recording-out: is each G1A recording nearest to its own patient?
    hits, own_d = 0, []
    for i, r in a.iterrows():
        others = a.drop(index=i)
        cen = (others.groupby("subject")[cols].median() - mu) / sd
        d = np.linalg.norm(cen.values - z.loc[i].values, axis=1)
        hits += cen.index[d.argmin()] == r.subject
        own_d.append(d[list(cen.index).index(r.subject)])
    limit = float(np.percentile(own_d, 95))
    L += [f"  G1A check: a recording is nearest to its own patient in {hits} of {len(a)} "
          f"({hits / len(a):.0%}); 95% of G1A recordings lie within distance {limit:.2f} of their patient.",
          f"  Patients (site): " + ", ".join(f"{s} ({a[a.subject == s].site.iloc[0]})" for s in pat.index)]
    site_of = a.groupby("subject")["site"].first()
    b["nearest"], b["nearest_d"] = "", np.nan
    for i in b.index:
        d = np.linalg.norm(zc.values - z.loc[i].values, axis=1)
        b.loc[i, "nearest"], b.loc[i, "nearest_d"] = zc.index[d.argmin()], d.min()
    b["same_site"] = b["nearest"].map(site_of) == b["site"]
    L.append(f"  {'group':5} {'site':8} {'n':>5} {'within limit':>13} {'of those, nearest patient (same site)':>40}")
    for (g, s), d in b[b.group != "G1A"].groupby(["group", "site"]):
        m = d[(d.nearest_d <= limit)]
        near = m[m.same_site]["nearest"].value_counts()
        L.append(f"  {g:5} {s or '-':8} {len(d):>5} {len(m):>8} ({len(m) / len(d):4.0%})   "
                 + ", ".join(f"{k}={v}" for k, v in near.items()))
    b[["key", "group", "site", "nearest", "nearest_d", "same_site"]].to_csv(OUT / "body_nearest.csv", index=False)


def copies(df: pd.DataFrame, L: list) -> None:
    """Is any G1A recording also stored in another group? Same exercise and Kinect length first,
    then the Kinect and OpenPose file contents."""
    import hashlib
    digest = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest() if isinstance(p, str) else ""  # noqa: E731
    a = df[df.group == "G1A"].dropna(subset=["kinect_rows"])
    o = df[(df.group != "G1A")].dropna(subset=["kinect_rows"])
    cand = a.merge(o, on=["exercise", "kinect_rows"], suffixes=("", "_o"))
    same_k = same_op = 0
    pairs = []
    for r in cand.itertuples():
        k = digest(r.path_kinect) == digest(r.path_kinect_o)
        op = digest(r.path_openpose) == digest(r.path_openpose_o)
        same_k += k
        same_op += op
        if k or op:
            pairs.append(f"{r.key} = {r.key_o}")
    L.append(f"  candidate pairs (same exercise and Kinect length): {len(cand)}; identical Kinect file: {same_k}; "
             f"identical OpenPose file: {same_op}")
    L += [f"    {p}" for p in pairs[:20]]
    # nearly the same Kinect file (same recording, other export): first 30 frames within 1 cm
    first = {}
    for r in df.dropna(subset=["kinect_rows"]).itertuples():
        try:
            first[r.key] = pd.read_csv(r.path_kinect, sep=r"\s+", header=None, nrows=30).to_numpy(float)
        except Exception:  # noqa: BLE001
            pass
    near = []
    for r in a.itertuples():
        x = first.get(r.key)
        for q in o[o.exercise == r.exercise].itertuples():
            y = first.get(q.key)
            if x is not None and y is not None and x.shape == y.shape and np.abs(x - y).max() < .01:
                near.append(f"{r.key} ~ {q.key}")
    L.append(f"  first 30 Kinect frames within 1 cm of a G1A recording: {len(near)}")
    L += [f"    {p}" for p in near[:20]]


def summarise(df: pd.DataFrame) -> str:
    L = [f"Recordings found: {len(df)}", ""]
    L += ["=== 1. Files per group (recordings with each file) ==="]
    cols = [c for c in df if c.startswith("path_")]
    t = df.groupby("group")[cols].count()
    t.insert(0, "recordings", df.groupby("group").size())
    L += [t.to_string(), ""]
    L += ["=== 2. Recordings per group x exercise ===", pd.crosstab(df.group, df.exercise).to_string(), ""]
    L += ["=== 3. People ==="]
    for g, d in df.groupby("group"):
        who = d["subject"].replace("", np.nan).dropna().value_counts().sort_index()
        L.append(f"  {g}: " + (", ".join(f"{k}={v}" for k, v in who.items()) if len(who) else
                               "no person ID; sites " + ", ".join(f"{k}={v}" for k, v in d.site.value_counts().items())))
    L += [""]

    L += ["=== 4. Videos ==="]
    v = df.dropna(subset=["video_frames"])
    L.append(f"  {'group':5} {'n':>5} {'size':>10} {'codec':>6} {'fps label':>10} {'frames min/median/max':>23}"
             f" {'seconds at 15 fps (median)':>27}")
    for g, d in v.groupby("group"):
        size = ", ".join(f"{w}x{h}" for (w, h) in d.groupby(["video_w", "video_h"]).size().index)
        L.append(f"  {g:5} {len(d):>5} {size:>10} {','.join(d.video_codec.unique()):>6} "
                 f"{','.join(str(x) for x in d.video_fps_label.unique()[:3]):>10} "
                 f"{int(d.video_frames.min()):>7}/{int(d.video_frames.median())}/{int(d.video_frames.max())}"
                 f" {d.video_frames.median() / FPS:>20.1f}")
    if "video_frames_counted" in df:
        c = df.dropna(subset=["video_frames_counted"])
        bad = c[c.video_frames_counted != c.video_frames]
        L.append(f"  Frames counted one by one in {len(c)} videos: header count wrong in {len(bad)}"
                 + (": " + ", ".join(f"{r.key} {int(r.video_frames)}->{int(r.video_frames_counted)}"
                                     for r in bad.head(5).itertuples()) if len(bad) else ""))
    L += [""]

    L += ["=== 5. Frame counts of the other files compared with the video (median ratio; share within 1 frame) ==="]
    for g, d in v.groupby("group"):
        parts = []
        for col, name in (("kinect_rows", "Kinect"), ("op_frames", "OpenPose"), ("bp_frames", "BlazePose"),
                          ("vicon_rows", "Vicon")):
            if col in d and d[col].notna().any():
                r = d[col] / d.video_frames
                same = (abs(d[col] - d.video_frames) <= 1).mean()
                parts.append(f"{name} {r.median():.2f} ({same:.0%})")
        L.append(f"  {g}: " + "; ".join(parts))
    # annotated length = later end of the two annotators' global evaluation, as in build_labels.py
    lab = df[df.group.isin(["G1A", "G2A"])].assign(anno_end=df[["anno_end_A", "anno_end_B"]].max(axis=1))
    lab = lab.dropna(subset=["anno_end", "video_frames"])
    for g, d in lab.groupby("group"):
        fps = d.video_frames / d.anno_end
        L.append(f"  {g}: video frames / annotated seconds = {fps.median():.2f} (min {fps.min():.2f}, max {fps.max():.2f})")
        L.append(f"    within 5% of 15 fps: {(abs(fps - FPS) <= .05 * FPS).sum()} of {len(d)}")
    short =df[(df.get("bp_frames", 0) < 4 * FPS) & df.path_blazepose.notna()]
    L.append(f"  Shipped BlazePose files under 4 s: " + ", ".join(f"{g}={n}" for g, n in short.group.value_counts().items()))
    dropped = v.dropna(subset=["bp_frames"])
    dropped = dropped[dropped.bp_frames < dropped.video_frames - 2 * FPS]
    L.append(f"  Shipped BlazePose missing over 2 s of video: " + ", ".join(
        f"{g}={n} of {(v.group == g).sum()}" for g, n in dropped.group.value_counts().sort_index().items()))
    L.append("  Videos that cannot be used as they are:")
    bad = df[df.path_videos.notna() & (df.video_error.notna() | ~(df.video_frames > 0))]
    for g, d in bad.groupby("group"):
        L.append(f"    {g} ({len(d)}): " + ", ".join(
            f"{r.key.split('-', 1)[1]} ({'cannot open' if isinstance(r.video_error, str) else f'header {r.video_w:.0f}x{r.video_h:.0f}, frames {r.video_frames:.0f}'})"
            for r in d.itertuples()))
    for c in [c for c in df if c.endswith("error") and c != "video_error"]:
        if df[c].notna().any():
            L.append(f"  {c}: {df[c].notna().sum()} -> " + ", ".join(df.loc[df[c].notna(), "key"].head(5)))
    L.append(f"  Annotation times that are not numbers: " + ", ".join(
        f"{r.key} ({int(r.bad_times_A or 0) + int(r.bad_times_B or 0)})"
        for r in df[(df.get("bad_times_A", 0).fillna(0) + df.get("bad_times_B", 0).fillna(0)) > 0].itertuples()))
    L += [""]

    L += ["=== 6. Drawn orange skeleton (share of picture repainted; G1A has it) and blank frames ==="]
    g1a = v[v.group == "G1A"].drawn_share
    lim = float(g1a.quantile(.05))
    for g, d in v.groupby("group"):
        L.append(f"  {g}: median {d.drawn_share.median():.4f}; above G1A 5th percentile ({lim:.4f}): "
                 f"{(d.drawn_share >= lim).mean():.0%}; sampled frames blank: {int(d.blank_of_3.sum())} of {3 * len(d)}")
    L += [""]

    L += ["=== 7. Two executions? Split of the shipped BlazePose (same rule as features.py) ==="]
    s = df.dropna(subset=["split_ok"])
    L.append(pd.crosstab(s.group, s.exercise, values=s.split_ok, aggfunc="mean").round(2).to_string())
    L.append("  median split position (share of the recording):")
    L.append(pd.crosstab(s.group, s.exercise, values=s.split_at, aggfunc="median").round(2).to_string())
    L += [""]

    L += ["=== 8. Labels ==="]
    for g in ("G1A", "G2A"):
        d = df[df.group == g]
        if "eval_A" not in d:
            continue
        cons = d[(d.eval_A == d.eval_B) & d.eval_A.isin(["Correct", "Incorrect"])]
        L.append(f"  {g}: both annotators present {(d.eval_A.notna() & d.eval_B.notna()).sum()} of {len(d)}; "
                 f"agree {(d.eval_A == d.eval_B).sum()}; usable consensus (Correct/Incorrect) {len(cons)}")
        L.append("    " + pd.crosstab(cons.exercise, cons.eval_A).to_string().replace("\n", "\n    "))
        L.append("    evaluations A: " + ", ".join(f"{k}={n}" for k, n in d.eval_A.value_counts().items())
                 + " | B: " + ", ".join(f"{k}={n}" for k, n in d.eval_B.value_counts().items()))
        inc = cons[cons.eval_A == "Incorrect"]
        L.append("    error type (A) among consensus incorrect: " +
                 ", ".join(f"{e}/{t}={n}" for (e, t), n in inc.groupby(["exercise", "type_A"]).size().items()))
        if g == "G2A":
            L.append("    consensus per person: " + ", ".join(
                f"{p}={n}" for p, n in cons.subject.value_counts().sort_index().items()))
    d = df[df.group == "G3"]
    L.append("  G3 labels from the file name (trial -> labels):")
    L.append("    " + pd.crosstab([d.exercise, d.trial], d.g3_label).to_string().replace("\n", "\n    "))
    L += [""]

    L += ["=== 9. Same people? (a) exact copies of G1A recordings in other groups ==="]
    copies(df, L)
    L += ["", "=== 9. Same people? (b) Kinect body measurements (bone lengths, metres) ==="]
    body_check(df, L)
    L += ["  Median body measures per group (metres):"]
    bc = [c for c in df if c.startswith("body_")]
    L.append("    " + df.groupby("group")[bc].median().round(3).to_string().replace("\n", "\n    "))
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.summary:
        df = inventory()
        df["full_count"] = [i % SAMPLE_FULL_COUNT == 0 for i in range(len(df))]
        rows, done = [], 0
        with ProcessPoolExecutor(args.workers) as ex:
            for out in ex.map(measure, df.to_dict("records"), chunksize=8):
                rows.append(out)
                done += 1
                if done % 200 == 0:
                    print(f"  {done} of {len(df)}", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "measurements.csv", index=False)
    df = inventory().merge(pd.read_csv(OUT / "measurements.csv"), on="key", how="left")
    df = df.merge(annotation_labels(df), on="key", how="left")
    df.to_csv(OUT / "recordings.csv", index=False)
    df = pd.read_csv(OUT / "recordings.csv", dtype={"subject": str, "site": str, "trial": str, "g3_label": str},
                     keep_default_na=True)
    for c in ("subject", "site", "trial", "g3_label"):
        df[c] = df[c].fillna("")
    text = summarise(df)
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
