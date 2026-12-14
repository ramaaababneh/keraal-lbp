"""
Step 4 - Final labels, exclusions and subject-wise train/test folds.

Usage:
    python src/build_splits.py

Reads labels.csv and temporal_errors.csv (Step 3). Writes into the same folder:

  splits.csv           one row per labelled recording: final labels under each
                       label policy, include flag + exclusion reason, fold number
  splits_summary.txt   class counts, per-patient check that every test fold has
                       both classes, exclusions, and a timing-alignment check

Every model in the team should read its data and folds from splits.csv only.
The label policy is config.LABEL_POLICY; exclusions are the two lists below.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from config import FPS, LABEL_POLICY, MAX_LENGTH_DIFF_S, PROCESSED, SEED

# recordings with these Step 3 quality flags are excluded ("length_mismatch" is reported, not excluded)
DROP_FLAGS = ["zero_frames", "broken_skeleton", "missing_over_20pct"]
# global evaluations that are not part of the correct/incorrect task
NON_TASK_EVALS = ["Incomplete", "Motionless"]
TASK = {"Correct": 1, "Incorrect": 0}


def binary(ev: str):
    return TASK.get(ev, np.nan)


def main(proc: Path) -> None:
    lab = pd.read_csv(proc / "labels.csv", dtype={"subject_id": str})
    te_path = proc / "temporal_errors.csv"
    te = pd.read_csv(te_path) if te_path.exists() and te_path.stat().st_size > 1 else pd.DataFrame()
    for c in ("eval_A", "eval_B", "type_A", "bodypart_A", "severity_A", "qc_flags"):
        lab[c] = lab[c].fillna("").astype(str)

    # ---------------- correct / incorrect under each policy
    a = lab["eval_A"].map(binary)
    b = lab["eval_B"].map(binary)
    lab["y_A"] = a
    lab["y_consensus"] = np.where(a == b, a, np.nan)
    both_task = a.notna() & b.notna()
    lab["y_strict"] = np.where(both_task, np.minimum(a, b), np.nan)
    lab["y"] = lab[f"y_{LABEL_POLICY}"]

    # ---------------- error type / body part (annotator A: kappa 0.80 / 0.74; B rarely did temporal labels)
    lab["error_type"] = np.where(lab["y"] == 0, lab["type_A"], "")
    lab["body_part"] = np.where(lab["y"] == 0, lab["bodypart_A"].replace({"LeftArm|RightArm": "BothArms"}), "")
    lab["severity"] = np.where(lab["y"] == 0, lab["severity_A"], "")  # kept for reference; kappa 0.45 -> not a target

    # ---------------- exclusions (first reason wins)
    def reason(r):
        flags = set(str(r["qc_flags"]).split(";")) - {""}
        bad = flags & set(DROP_FLAGS)
        if bad:
            return "quality:" + "+".join(sorted(bad))
        if r["eval_A"] in NON_TASK_EVALS or (LABEL_POLICY != "A" and r["eval_B"] in NON_TASK_EVALS):
            return "incomplete_or_motionless"
        if pd.isna(r["y"]):
            return "annotator_disagreement"
        return ""

    lab["exclude_reason"] = lab.apply(reason, axis=1)
    lab["include"] = (lab["exclude_reason"] == "").astype(int)

    # ---------------- folds: leave-one-patient-out
    patients = sorted(lab["subject_key"].unique())
    fold_of = {p: i + 1 for i, p in enumerate(patients)}
    lab["fold"] = lab["subject_key"].map(fold_of)

    out_cols = ["key", "group", "exercise", "exercise_name", "subject_key", "fold", "include",
                "exclude_reason", "y", "y_consensus", "y_A", "y_strict", "error_type", "body_part", "severity",
                "eval_A", "eval_B", "sk_n_frames", "sk_missing_frames", "bp_missing_frames",
                "path_skeleton", "path_blazepose", "path_kinect"]
    lab[out_cols].to_csv(proc / "splits.csv", index=False)

    # ---------------- summary
    L = [f"Label policy: {LABEL_POLICY} | dropped flags: {DROP_FLAGS} | "
         f"leave-one-patient-out ({len(patients)} folds: {', '.join(patients)})", ""]

    L += ["=== 1. Correct(1) / Incorrect(0) counts under each policy, before quality exclusions ==="]
    for col in ("y_consensus", "y_A", "y_strict"):
        t = pd.crosstab([lab["group"], lab["exercise"]], lab[col].map({1: "correct", 0: "incorrect"}))
        L += [f"-- {col}", t.to_string(), ""]

    inc = lab[lab["include"] == 1]
    L += ["=== 2. Final dataset used (include=1) ===",
          pd.crosstab([inc["group"], inc["exercise"]], inc["y"].map({1: "correct", 0: "incorrect"}),
                      margins=True).to_string(), ""]

    L += ["=== 3. Excluded recordings by reason ==="]
    ex = lab[lab["include"] == 0]
    L += [pd.crosstab(ex["exclude_reason"], ex["group"]).to_string() if len(ex) else "  none", ""]

    L += ["=== 4. Per test patient: correct / incorrect per exercise (a fold needs both to measure accuracy) ==="]
    t = pd.crosstab([inc["subject_key"], inc["exercise"]], inc["y"].map({1: "correct", 0: "incorrect"}))
    L += [t.to_string()]
    if "incorrect" in t and "correct" in t:
        one_class = t[(t["incorrect"] == 0) | (t["correct"] == 0)]
        L += ["", f"  patient-exercise cells with only one class: {len(one_class)} of {len(t)}"]
    L += [""]

    L += ["=== 5. Error type and body part among included incorrect recordings ==="]
    bad = inc[inc["y"] == 0]
    L += [pd.crosstab([bad["group"], bad["exercise"]], bad["error_type"]).to_string(), "",
          pd.crosstab([bad["group"], bad["exercise"]], bad["body_part"].replace("", "(none)")).to_string(), ""]

    L += ["=== 6. Timing check: annotation time vs skeleton length (needed before temporal localisation) ==="]
    t6 = lab[lab["sk_n_frames"] > 0].copy()
    t6["ratio"] = t6["anno_end_s"] / t6["sk_duration_s"]
    t6["diff_s"] = t6["anno_end_s"] - t6["sk_duration_s"]
    for g, d in t6.groupby("group"):
        q = d["ratio"].quantile([0, .25, .5, .75, 1]).round(3).tolist()
        dq = d["diff_s"].quantile([0, .5, 1]).round(2).tolist()
        L.append(f"  {g}: anno_end / skeleton_duration  min/q1/median/q3/max = {q}")
        L.append(f"  {g}: anno_end - skeleton_duration (s) min/median/max = {dq}")
    L.append(f"  Examples (key | skeleton frames | skeleton s at {FPS}fps | annotated end s):")
    for r in t6.sample(min(6, len(t6)), random_state=SEED).itertuples():
        L.append(f"    {r.key} | {r.sk_n_frames} | {r.sk_duration_s} | {r.anno_end_s}")
    if len(te):
        beyond = te[te["end_frame"] > te["sk_n_frames"]]
        L.append(f"  temporal errors ending after the last skeleton frame: {len(beyond)} of {len(te)}")
        L += [f"    {r.key} | ends at frame {r.end_frame} | skeleton has {r.sk_n_frames}" for r in beyond.itertuples()]
    L += [""]

    L += [f"=== 7. Skeletons with over {MAX_LENGTH_DIFF_S} s of frames missing (flag length_mismatch) ===",
          "  Only the shipped files do this: frames were dropped there and the rest renumbered."]
    gap = lab[lab["qc_flags"].str.contains("length_mismatch")]
    ginc = gap[gap["include"] == 1]
    L += [f"  all recordings: {len(gap)} of {len(lab)};  included recordings: {len(ginc)} of {len(inc)}", "",
          pd.crosstab([ginc["exercise"], ginc["y"].map({1: "correct", 0: "incorrect"})], ginc["subject_key"],
                      margins=True).to_string(), ""]

    summary = "\n".join(L)
    (proc / "splits_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nWrote splits.csv ({len(lab)} rows, {int(lab['include'].sum())} included) and splits_summary.txt")


if __name__ == "__main__":
    main(PROCESSED)

