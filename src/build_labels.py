"""
Step 3 - Clean labels, annotator agreement, subject IDs and data-quality checks.

Usage:
    python build_labels.py "data/processed"

Reads manifest.csv and annotations_long.csv (from Step 2) and the BlazePose
files they point to. Never changes raw data. Writes into the same folder:

  labels.csv            one row per labelled recording (G1A, G2A, G3):
                        subject, both annotators' labels, agreement flags,
                        G3 label code, BlazePose quality figures
  temporal_errors.csv   one row per time-stamped error (G1A, G2A)
  labels_summary.txt    label counts, annotator agreement (Cohen's kappa),
                        subjects, G3 codes, data-quality flags

Label names come from the official template annotate_videos/keraalSpec.xml:
  track "Global evaluation" : evaluation = Correct | Incorrect | Incomplete | Motionless
  track "Global error"      : type = none|Error1|Error2|Error3|Other,
                              Evaluation = SmallError|LargeError,
                              bodyPart = LeftArm|RightArm|BothArms|Spine
  track "Temporal error"    : same attributes, one element per error with start/end (s)
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 30

EXERCISES = {  # code -> (English name, meaning of Error1/2/3) from LabellisationDesVideos_fr.pdf
    "CTK": ("Hiding face (breathing)", {
        "Error1": "Arm(s) not raised enough",
        "Error2": "Arms not opened wide enough during inhalation",
        "Error3": "Elbows not bent enough (to 90 degrees)"}),
    "ELK": ("Flank stretch (lateral stretch)", {
        "Error1": "Non-raised arm not placed along the body",
        "Error2": "Does not lean sideways to stretch the flank",
        "Error3": "Lifts buttocks off the chair and leans too far"}),
    "RTK": ("Torso rotation", {
        "Error1": "Arm(s) not raised enough to horizontal",
        "Error2": "Does not rotate the torso enough",
        "Error3": "Lifts buttocks off the chair and leans sideways during rotation"}),
}


# ---------------------------------------------------------------- helpers
def norm(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def first_value(df: pd.DataFrame, track: str, attribute: str):
    """Value of one attribute on a global track; '|'-joined if several differ."""
    vals = df[(df["track_n"] == track) & (df["attr_n"] == attribute)]["value"]
    vals = [v for v in vals if v not in ("", "nan")]
    uniq = list(dict.fromkeys(vals))
    return "|".join(uniq) if uniq else ""


def cohen_kappa(a, b) -> float:
    a, b = list(a), list(b)
    if not a:
        return float("nan")
    cats = sorted(set(a) | set(b))
    po = np.mean([x == y for x, y in zip(a, b)])
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[c] / len(a)) * (cb[c] / len(b)) for c in cats)
    return float("nan") if pe >= 1 else (po - pe) / (1 - pe)


def blazepose_quality(path: str) -> dict:
    out = {"bp_n_frames": 0, "bp_frames_33_joints": 0, "bp_max_frame_gap": "",
           "bp_top_level": "", "bp_file_kb": ""}
    if not path or not Path(path).is_file():
        out["bp_top_level"] = "MISSING"
        return out
    p = Path(path)
    out["bp_file_kb"] = round(p.stat().st_size / 1024, 1)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        out["bp_top_level"] = f"LOAD_ERROR {exc.__class__.__name__}"
        return out
    # unwrap a single wrapper key such as {"positions": {frame: {...}}}
    if isinstance(data, dict) and len(data) == 1:
        only = next(iter(data.values()))
        if isinstance(only, dict) and len(only) > 1:
            out["bp_top_level"] = f"wrapped in '{next(iter(data))}'"
            data = only
    if not out["bp_top_level"]:
        out["bp_top_level"] = f"{type(data).__name__} len={len(data) if hasattr(data, '__len__') else '?'}"
    frames = list(data.values()) if isinstance(data, dict) else list(data) if isinstance(data, list) else []
    out["bp_n_frames"] = len(frames)
    out["bp_frames_33_joints"] = sum(1 for f in frames if hasattr(f, "__len__") and len(f) == 33)
    if isinstance(data, dict):
        nums = []
        for k in data:
            try:
                nums.append(float(k))
            except (TypeError, ValueError):
                continue

        nums = sorted(nums)
        if len(nums) > 1:
            out["bp_max_frame_gap"] = float(max(np.diff(nums)))
    return out


# ---------------------------------------------------------------- main
def main(proc: Path) -> None:
    man = pd.read_csv(proc / "manifest.csv", dtype=str).fillna("")
    ann = pd.read_csv(proc / "annotations_long.csv", dtype=str).fillna("")
    ann["track_n"] = ann["track"].map(norm)
    ann["attr_n"] = ann["attribute"].map(norm)

    lab = man[man["group"].isin(["G1A", "G2A", "G3"])].copy()

    # --- subject IDs (readme: GroupId-Modality-ExerciseName-SubjectId-RecordingId)
    def subject(row):
        if row["group"] in ("G1A", "G2A"):
            sid = row["id_part1"]
            # prefix with group: S1 in G1A (patient) and S1 in G2A (healthy) are different people
            return pd.Series({"subject_id": sid, "subject_key": f"{row['group']}-{sid}", "trial": ""})
        m = re.match(r"P(\d+)T(\d+)", row["id_part1"])  # G3: ParticipantIdTrialId
        if m:
            return pd.Series({"subject_id": f"P{m.group(1)}", "subject_key": f"G3-P{m.group(1)}",
                              "trial": m.group(2)})
        return pd.Series({"subject_id": "", "subject_key": "", "trial": ""})

    lab = pd.concat([lab, lab.apply(subject, axis=1)], axis=1)
    lab["exercise_name"] = lab["exercise"].map(lambda e: EXERCISES.get(e, ("?", {}))[0])

    # --- G3 label code: second-to-last part of the name (e.g. C, E1B1); last part = recording id
    def g3_code(row):
        if row["group"] != "G3":
            return pd.Series({"g3_code": "", "g3_error_type": "", "g3_b_code": ""})
        parts = row["key"].split("-")
        code = parts[-2] if len(parts) >= 2 else ""
        m = re.fullmatch(r"E(\d+)B(\d+)", code)
        return pd.Series({"g3_code": code,
                          "g3_error_type": f"Error{m.group(1)}" if m else ("none" if code == "C" else "?"),
                          "g3_b_code": m.group(2) if m else ""})

    lab = pd.concat([lab, lab.apply(g3_code, axis=1)], axis=1)

    # --- global labels per annotator
    for a in ("A", "B"):
        sub = ann[ann["annotator"] == a]
        grouped = {k: g for k, g in sub.groupby("key")}
        cols = {"eval": ("global evaluation", "evaluation"), "type": ("global error", "type"),
                "severity": ("global error", "evaluation"), "bodypart": ("global error", "bodypart")}
        for col, (track, attr) in cols.items():
            lab[f"{col}_{a}"] = lab["key"].map(
                lambda k: first_value(grouped[k], track, attr) if k in grouped else "")
        lab[f"n_temporal_{a}"] = lab["key"].map(
            lambda k: int(grouped[k][grouped[k]["track_n"] == "temporal error"]["el_index"].nunique())
            if k in grouped else 0)

    # correct/incorrect: annotators for G1A/G2A, file name for G3
    for a in ("A", "B"):
        lab[f"is_correct_{a}"] = np.where(lab["group"] == "G3", "",
                                          (lab[f"eval_{a}"] == "Correct").map({True: "1", False: "0"}))
    lab["g3_is_correct"] = np.where(lab["group"] == "G3", (lab["g3_code"] == "C").map({True: "1", False: "0"}), "")
    for col in ("eval", "type", "severity", "bodypart"):
        lab[f"{col}_agree"] = np.where(lab["group"] == "G3", "",
                                       (lab[f"{col}_A"] == lab[f"{col}_B"]).map({True: "1", False: "0"}))

    # meaning of the error type in plain English (handy for the demo's feedback text)
    def meaning(row, col):
        return EXERCISES.get(row["exercise"], ("", {}))[1].get(row[col], "")
    lab["type_A_meaning"] = lab.apply(lambda r: meaning(r, "type_A"), axis=1)
    lab["g3_error_meaning"] = lab.apply(lambda r: meaning(r, "g3_error_type"), axis=1)

    # --- BlazePose quality
    q = lab["path_blazepose"].map(blazepose_quality).apply(pd.Series)
    lab = pd.concat([lab, q], axis=1)
    lab["bp_duration_s"] = (lab["bp_n_frames"] / FPS).round(2)

    # annotated video length (end of the global element) vs skeleton length
    glob = ann[ann["track_n"] == "global evaluation"].copy()
    glob["end_f"] = pd.to_numeric(glob["end"], errors="coerce")
    lab["anno_end_s"] = lab["key"].map(glob.groupby("key")["end_f"].max()).round(2)

    # --- temporal errors table
    te = ann[ann["track_n"] == "temporal error"]
    trows = []
    for (key, a, idx), g in te.groupby(["key", "annotator", "el_index"]):
        attrs = {r["attr_n"]: r["value"] for _, r in g.iterrows()}
        start, end = pd.to_numeric(g["start"].iloc[0], errors="coerce"), pd.to_numeric(g["end"].iloc[0], errors="coerce")
        trows.append({"key": key, "annotator": a, "el_index": idx, "start_s": start, "end_s": end,
                      "start_frame": int(round(start * FPS)) if pd.notna(start) else "",
                      "end_frame": int(round(end * FPS)) if pd.notna(end) else "",
                      "type": attrs.get("type", ""), "severity": attrs.get("evaluation", ""),
                      "bodypart": attrs.get("bodypart", "")})
    temporal = pd.DataFrame(trows)

    # --- quality flags
    med = lab.groupby("group")["bp_n_frames"].transform("median")
    flags = []
    for _, r in lab.iterrows():
        f = []
        if r["bp_n_frames"] == 0:
            f.append("zero_frames")
        elif r["bp_n_frames"] < 2 * FPS:
            f.append("under_2s")
        if r["bp_n_frames"] > 3 * med[_]:
            f.append("over_3x_group_median")
        if r["bp_n_frames"] and r["bp_frames_33_joints"] < 0.9 * r["bp_n_frames"]:
            f.append("joints_missing_over_10pct")
        if r["bp_max_frame_gap"] not in ("", None) and r["bp_max_frame_gap"] > 5:
            f.append("frame_gap_over_5")
        if pd.notna(r["anno_end_s"]) and r["bp_n_frames"] and abs(r["anno_end_s"] - r["bp_duration_s"]) > 2:
            f.append("anno_vs_skeleton_length_diff_over_2s")
        if r["group"] != "G3" and (not r["eval_A"] or not r["eval_B"]):
            f.append("missing_global_eval")
        if "|" in (r["eval_A"] + r["eval_B"]):
            f.append("several_global_evals")
        flags.append(";".join(f))
    lab["qc_flags"] = flags

    keep = ["key", "group", "exercise", "exercise_name", "subject_id", "subject_key", "trial",
            "eval_A", "eval_B", "eval_agree", "is_correct_A", "is_correct_B",
            "type_A", "type_B", "type_agree", "type_A_meaning",
            "severity_A", "severity_B", "severity_agree", "bodypart_A", "bodypart_B", "bodypart_agree",
            "n_temporal_A", "n_temporal_B",
            "g3_code", "g3_is_correct", "g3_error_type", "g3_b_code", "g3_error_meaning",
            "bp_n_frames", "bp_frames_33_joints", "bp_max_frame_gap", "bp_duration_s", "anno_end_s",
            "bp_top_level", "bp_file_kb", "qc_flags", "path_blazepose", "path_kinect"]
    lab[keep].to_csv(proc / "labels.csv", index=False)
    temporal.to_csv(proc / "temporal_errors.csv", index=False)

    # ---------------------------------------------------------------- summary
    L = []
    ann_lab = lab[lab["group"].isin(["G1A", "G2A"])]
    g3 = lab[lab["group"] == "G3"]

    L += ["=== 1. Global evaluation per group x exercise (annotator A | B) ==="]
    for a in ("A", "B"):
        t = pd.crosstab([ann_lab["group"], ann_lab["exercise"]], ann_lab[f"eval_{a}"])
        L += [f"-- annotator {a}", t.to_string(), ""]

    L += ["=== 2. Annotator agreement (A vs B) ==="]
    L.append(f"{'group':6}{'label':38}{'n':>5}{'agree%':>9}{'kappa':>8}")
    for g, d in [("G1A", ann_lab[ann_lab.group == "G1A"]), ("G2A", ann_lab[ann_lab.group == "G2A"]),
                 ("both", ann_lab)]:
        both_inc = d[(d.eval_A == "Incorrect") & (d.eval_B == "Incorrect")]
        tests = [("global evaluation (4 classes)", d.eval_A, d.eval_B),
                 ("correct vs not (binary)", d.is_correct_A, d.is_correct_B),
                 ("error type (both said Incorrect)", both_inc.type_A, both_inc.type_B),
                 ("severity (both said Incorrect)", both_inc.severity_A, both_inc.severity_B),
                 ("body part (both said Incorrect)", both_inc.bodypart_A, both_inc.bodypart_B)]
        for name, x, y in tests:
            n = len(x)
            agree = 100 * np.mean(list(x == y)) if n else float("nan")
            L.append(f"{g:6}{name:38}{n:>5}{agree:>8.1f}%{cohen_kappa(x, y):>8.2f}")
    L += ["  (kappa: <0.4 weak, 0.4-0.6 moderate, 0.6-0.8 substantial, >0.8 almost perfect)", ""]

    L += ["=== 3. Disagreements on global evaluation (A -> B) ==="]
    dis = ann_lab[ann_lab.eval_A != ann_lab.eval_B]
    L += [f"  {k[0]} -> {k[1]}: {n}" for k, n in Counter(zip(dis.eval_A, dis.eval_B)).most_common()] or ["  none"]
    L += [""]

    L += ["=== 4. Error types / body parts among Incorrect (annotator A) ==="]
    inc = ann_lab[ann_lab.eval_A == "Incorrect"]
    if len(inc):
        L += [pd.crosstab(inc["exercise"], inc["type_A"]).to_string(), "",
              pd.crosstab(inc["exercise"], inc["bodypart_A"]).to_string(), "",
              pd.crosstab(inc["exercise"], inc["severity_A"]).to_string()]
    L += ["", f"Temporal error rows: {len(temporal)} "
              f"(A={int((temporal.annotator == 'A').sum()) if len(temporal) else 0}, "
              f"B={int((temporal.annotator == 'B').sum()) if len(temporal) else 0})", ""]

    L += ["=== 5. G3 label codes per exercise (from file names) ==="]
    if len(g3):
        L += [pd.crosstab(g3["exercise"], g3["g3_code"]).to_string(),
              "  Assumption to confirm: C = correct, E<n> = Error<n>; meaning of B<n> is not documented.", ""]

    L += ["=== 6. Subjects (recordings per subject) ==="]
    for g in ("G1A", "G2A", "G3"):
        d = lab[lab.group == g]
        c = d["subject_key"].value_counts().sort_index()
        L.append(f"  {g}: {len(c)} subjects -> " + ", ".join(f"{k.split('-', 1)[1]}={v}" for k, v in c.items()))
    unknown = lab[lab["subject_key"] == ""]
    L += [f"  recordings with no subject ID: {len(unknown)}", ""]

    L += ["=== 7. Data-quality flags ==="]
    fc = Counter(f for s in lab["qc_flags"] for f in s.split(";") if f)
    L += [f"  {f}: {n}" for f, n in fc.most_common()] or ["  none"]
    zero = lab[lab["bp_n_frames"] == 0]
    if len(zero):
        L += ["", "  Zero-frame BlazePose files (key | file size KB | JSON top level | annotated length s):"]
        L += [f"    {r.key} | {r.bp_file_kb} | {r.bp_top_level} | {r.anno_end_s}" for r in zero.itertuples()]
    L += ["", "  Overall BlazePose JSON structure seen: " +
          ", ".join(f"{k}={v}" for k, v in Counter(lab['bp_top_level'].str.split(' len').str[0]).most_common())]

    summary = "\n".join(L)
    (proc / "labels_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nWrote labels.csv ({len(lab)} rows), temporal_errors.csv ({len(temporal)} rows), "
          f"labels_summary.txt to {proc}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit('Usage: python build_labels.py "data/processed"')
    main(Path(sys.argv[1]))
