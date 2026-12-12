"""
Step 4 - Final labels, exclusions and subject-wise train/test folds.

Usage:
    python build_splits.py "data/processed"

Reads labels.csv and temporal_errors.csv (Step 3). Writes into the same folder:

  splits.csv           one row per labelled recording: final labels under each
                       label policy, include flag + exclusion reason, fold number
  splits_summary.txt   class counts, per-patient check that every test fold has
                       both classes, exclusions, and a timing-alignment check

Every model in the team should read its data and folds from splits.csv only.
Change the decisions in CONFIG below, re-run, and everyone gets the same split.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ CONFIG
CONFIG = {
    # which label is the "truth" for correct (1) / incorrect (0):
    #   consensus : only recordings where A and B agree (disagreements excluded)
    #   A         : annotator A alone
    #   strict    : incorrect if EITHER annotator says Incorrect
    "label_policy": "consensus",
    # recordings with these Step 3 quality flags are excluded
    "drop_flags": ["under_2s", "joints_missing_over_10pct"],
    # global evaluations that are not part of the correct/incorrect task
    "non_task_evals": ["Incomplete", "Motionless"],
    # patients (G1A) are the test set, one patient per fold (leave-one-subject-out);
    # G2A (healthy) and G3 (simulated errors) are always used for training only
    "test_group": "G1A",
}
FPS = 30
TASK = {"Correct": 1, "Incorrect": 0}


def binary(ev: str):
    return TASK.get(ev, np.nan)


def main(proc: Path) -> None:
    lab = pd.read_csv(proc / "labels.csv", dtype={"subject_id": str, "g3_code": str, "trial": str})
    te_path = proc / "temporal_errors.csv"
    te = pd.read_csv(te_path) if te_path.exists() and te_path.stat().st_size > 1 else pd.DataFrame()
    for c in ("eval_A", "eval_B", "type_A", "bodypart_A", "severity_A", "qc_flags", "g3_code"):
        lab[c] = lab[c].fillna("").astype(str)

    ann = lab["group"].isin(["G1A", "G2A"])
    g3 = lab["group"] == "G3"

    # ---------------- correct / incorrect under each policy
    a = lab["eval_A"].map(binary)
    b = lab["eval_B"].map(binary)
    lab["y_A"] = np.where(ann, a, np.nan)
    lab["y_consensus"] = np.where(ann & (a == b), a, np.nan)
    both_task = a.notna() & b.notna()
    lab["y_strict"] = np.where(ann & both_task, np.minimum(a, b), np.nan)
    for col in ("y_A", "y_consensus", "y_strict"):
        lab[col] = np.where(g3, (lab["g3_code"] == "C").astype(float), lab[col])
    lab["y"] = lab[f"y_{CONFIG['label_policy']}"]

    # ---------------- error type / body part (annotator A: kappa 0.80 / 0.74; B rarely did temporal labels)
    lab["error_type"] = np.where(lab["y"] == 0, lab["type_A"], "")
    lab.loc[g3 & (lab["y"] == 0), "error_type"] = (
        "Error" + lab.loc[g3 & (lab["y"] == 0), "g3_code"].str.extract(r"E(\d)")[0])
    lab["body_part"] = np.where(lab["y"] == 0, lab["bodypart_A"].replace({"LeftArm|RightArm": "BothArms"}), "")
    lab.loc[g3, "body_part"] = ""  # G3 'B<n>' code is undocumented -> no body-part label
    lab["severity"] = np.where(lab["y"] == 0, lab["severity_A"], "")  # kept for reference; kappa 0.45 -> not a target

    # ---------------- exclusions (first reason wins)
    def reason(r):
        flags = set(str(r["qc_flags"]).split(";")) - {""}
        bad = flags & set(CONFIG["drop_flags"])
        if bad:
            return "quality:" + "+".join(sorted(bad))
        if r["group"] in ("G1A", "G2A"):
            if r["eval_A"] in CONFIG["non_task_evals"] or (
                    CONFIG["label_policy"] != "A" and r["eval_B"] in CONFIG["non_task_evals"]):
                return "incomplete_or_motionless"
            if pd.isna(r["y"]):
                return "annotator_disagreement"
        return ""

    lab["exclude_reason"] = lab.apply(reason, axis=1)
    lab["include"] = (lab["exclude_reason"] == "").astype(int)

    # ---------------- folds: leave-one-patient-out
    patients = sorted(lab.loc[lab["group"] == CONFIG["test_group"], "subject_key"].dropna().unique())
    fold_of = {p: i + 1 for i, p in enumerate(patients)}
    lab["fold"] = lab["subject_key"].map(fold_of).fillna(0).astype(int)  # 0 = always training
    lab["role"] = np.where(lab["fold"] > 0, "test_candidate", "train_only")

    out_cols = ["key", "group", "exercise", "exercise_name", "subject_key", "role", "fold", "include",
                "exclude_reason", "y", "y_consensus", "y_A", "y_strict", "error_type", "body_part", "severity",
                "eval_A", "eval_B", "g3_code", "bp_n_frames", "path_blazepose", "path_kinect"]
    lab[out_cols].to_csv(proc / "splits.csv", index=False)

    # ---------------- summary
    L = [f"Label policy: {CONFIG['label_policy']} | dropped flags: {CONFIG['drop_flags']} | "
         f"test group: {CONFIG['test_group']} ({len(patients)} folds: {', '.join(patients)})", ""]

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
    pt = inc[inc["role"] == "test_candidate"]
    t = pd.crosstab([pt["subject_key"], pt["exercise"]], pt["y"].map({1: "correct", 0: "incorrect"}))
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
    t6 = lab[ann & (lab["bp_n_frames"] > 0)].copy()
    t6["ratio"] = t6["anno_end_s"] / t6["bp_duration_s"]
    t6["diff_s"] = t6["anno_end_s"] - t6["bp_duration_s"]
    for g, d in t6.groupby("group"):
        q = d["ratio"].quantile([0, .25, .5, .75, 1]).round(3).tolist()
        dq = d["diff_s"].quantile([0, .5, 1]).round(2).tolist()
        L.append(f"  {g}: anno_end / skeleton_duration  min/q1/median/q3/max = {q}")
        L.append(f"  {g}: anno_end - skeleton_duration (s) min/median/max = {dq}")
    L.append("  Examples (key | skeleton frames | skeleton s at 30fps | annotated end s):")
    for r in t6.sample(min(6, len(t6)), random_state=0).itertuples():
        L.append(f"    {r.key} | {r.bp_n_frames} | {r.bp_duration_s} | {r.anno_end_s}")
    if len(te):
        te2 = te.merge(lab[["key", "bp_n_frames"]], on="key", how="left")
        beyond = te2[te2["end_frame"] > te2["bp_n_frames"]]
        L.append(f"  temporal errors ending after the last skeleton frame: {len(beyond)} of {len(te2)}")
    L += [""]

    summary = "\n".join(L)
    (proc / "splits_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nWrote splits.csv ({len(lab)} rows, {int(lab['include'].sum())} included) and splits_summary.txt")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit('Usage: python build_splits.py "data/processed"')
    main(Path(sys.argv[1]))

