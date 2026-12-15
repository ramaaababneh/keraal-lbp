"""
Step 4 - Final labels, exclusions and subject-wise train/test folds.

Usage:
    python src/build_splits.py

Reads labels.csv and temporal_errors.csv (Step 3). Writes into the same folder:

  splits.csv           one row per recording of config.TEST_GROUPS (group1A): final labels
                       under each label policy, include flag + exclusion reason, fold number.
                       All feature models, the evaluation and the demo read this file.
  splits_all.csv       the same for every group, plus role (test / train / pretrain) and
                       label_source. Folds exist only for test patients; other groups have
                       fold 0 and are never tested.
  splits_summary.txt   class counts, per-patient check that every test fold has
                       both classes, exclusions, and a timing-alignment check

Every model in the team should read its data and folds from splits.csv only.
The label policy is config.LABEL_POLICY; exclusions are the two lists below.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from config import FPS, LABEL_POLICY, MAX_LENGTH_DIFF_S, PROCESSED, ROLE, SEED, TEST_GROUPS

# recordings with these Step 3 quality flags are excluded ("length_mismatch" is reported, not excluded)
DROP_FLAGS = ["not_extracted", "zero_frames", "broken_skeleton", "missing_over_20pct"]
# global evaluations that are not part of the correct/incorrect task
NON_TASK_EVALS = ["Incomplete", "Motionless"]
TASK = {"Correct": 1, "Incorrect": 0}


def binary(ev: str):
    return TASK.get(ev, np.nan)


OUT_COLS = ["key", "group", "exercise", "exercise_name", "subject_key", "fold", "include",
            "exclude_reason", "y", "y_consensus", "y_A", "y_strict", "error_type", "body_part", "severity",
            "eval_A", "eval_B", "sk_n_frames", "sk_missing_frames", "bp_missing_frames",
            "path_skeleton", "path_blazepose", "path_kinect"]
EXTRA_COLS = ["role", "label_source", "variant", "site"]


def main(proc: Path) -> None:
    every = pd.read_csv(proc / "labels.csv", dtype={"subject_id": str, "subject_key": str,
                                                    "variant": str, "site": str,
                                                    "sk_missing_frames": "Int64", "bp_missing_frames": "Int64"})
    te_path = proc / "temporal_errors.csv"
    te = pd.read_csv(te_path) if te_path.exists() and te_path.stat().st_size > 1 else pd.DataFrame()
    for c in ("eval_A", "eval_B", "type_A", "bodypart_A", "severity_A", "qc_flags",
              "subject_key", "variant", "site"):
        every[c] = every[c].fillna("").astype(str)
    every["label_source"] = every["label_source"].fillna("none")
    every["role"] = every["group"].map(ROLE)

    # ---------------- correct / incorrect under each policy
    a = every["eval_A"].map(binary)
    b = every["eval_B"].map(binary)
    every["y_A"] = a
    every["y_consensus"] = np.where(a == b, a, np.nan)
    both_task = a.notna() & b.notna()
    every["y_strict"] = np.where(both_task, np.minimum(a, b), np.nan)
    every["y"] = every[f"y_{LABEL_POLICY}"]

    # ---------------- error type / body part (annotator A: kappa 0.80 / 0.74; B rarely did temporal labels)
    every["error_type"] = np.where(every["y"] == 0, every["type_A"], "")
    every["body_part"] = np.where(every["y"] == 0, every["bodypart_A"].replace({"LeftArm|RightArm": "BothArms"}), "")
    every["severity"] = np.where(every["y"] == 0, every["severity_A"], "")  # kept for reference; kappa 0.45 -> not a target

    # ---------------- exclusions (first reason wins)
    def reason(r):
        flags = set(str(r["qc_flags"]).split(";")) - {""}
        bad = flags & set(DROP_FLAGS)
        if bad:
            return "quality:" + "+".join(sorted(bad))
        if r["label_source"] == "none":
            return "unlabelled"
        if r["eval_A"] in NON_TASK_EVALS or (LABEL_POLICY != "A" and r["eval_B"] in NON_TASK_EVALS):
            return "incomplete_or_motionless"
        if pd.isna(r["y"]):
            return "annotator_disagreement"
        return ""

    every["exclude_reason"] = every.apply(reason, axis=1)
    every["include"] = (every["exclude_reason"] == "").astype(int)

    # ---------------- folds: leave-one-patient-out over the test patients only; 0 = never tested
    test = every["group"].isin(TEST_GROUPS)
    patients = sorted(every.loc[test, "subject_key"].unique())
    fold_of = {p: i + 1 for i, p in enumerate(patients)}
    every["fold"] = np.where(test, every["subject_key"].map(fold_of), 0).astype(int)

    every[OUT_COLS + EXTRA_COLS].to_csv(proc / "splits_all.csv", index=False)
    lab = every[test].reset_index(drop=True)
    lab[OUT_COLS].to_csv(proc / "splits.csv", index=False)
    if len(te):
        te = te[te["key"].isin(lab["key"])]

    # ---------------- summary (sections 1-7: test patients, as used by the models; 8: every group)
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

    L += ["=== 8. Every group: role, labels and why recordings are left out (splits_all.csv) ==="]
    t = every.assign(y=every["y"].map({1: "correct", 0: "incorrect"}).fillna("-"))
    L += [pd.crosstab([t["role"], t["group"], t["exercise"]], t["y"], margins=True).to_string(), "",
          pd.crosstab(t["exclude_reason"].replace("", "(included)"), t["group"]).to_string(), ""]

    summary = "\n".join(L)
    (proc / "splits_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nWrote splits.csv ({len(lab)} rows, {int(lab['include'].sum())} included), "
          f"splits_all.csv ({len(every)} rows) and splits_summary.txt")


if __name__ == "__main__":
    main(PROCESSED)

