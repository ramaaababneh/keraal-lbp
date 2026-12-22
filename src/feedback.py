"""
Phase 5 - Say what was wrong, in plain English.

Usage:
    python src/feedback.py

Reads splits.csv, labels.csv and results/features.csv. Writes into the results folder:

  feedback_predictions.csv   rule checks for every recording, limits from the other patients
  feedback_summary.md        how often the checks are right

Three parts, all learned from training patients only:
  1. Movement?  Hardly any movement, or far too short a recording, gives "repeat the full
                movement". In ELK and RTK, so does one side that was cut short: the shorter
                side takes a smaller share of the longer one than in EDGE percent of the
                complete training recordings. CTK has no recording both physicians call
                incomplete, so this check could not be tested there and is left out.
                The idea came from looking at the incomplete recordings of all patients; the
                limit uses the same EDGE as the rules below and was not tuned.
  2. Rule per error, one measurement each, taken from the written error definitions (RULES).
                With enough examples of the error (MIN_EXAMPLES, from 2 patients) the limit is
                the best one between correct and error recordings. Otherwise it is the edge of
                the correct recordings (EDGE), so the rule means "unlike the correct ones".
  3. CTK error type, the only exercise with two common errors: arms too low (the Error1 rule
                fires) is Error1, any other incorrect recording is Error3 (elbows not at 90
                degrees). A trained Error1/Error3 classifier on all clinical measurements was
                tried first and was worse than guessing on unseen patients (0.35).
Error types come from physician A.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from config import EXERCISES, PROCESSED, RESULTS
from evaluate import best_threshold, scores, table

MIN_EXAMPLES, EDGE = 5, 5  # recordings; percent of the correct training recordings
# exercise -> error -> (measurement, direction that is better, message)
RULES = {
    "CTK": {"Error1": ("open_arm_angle__worse", 1, "Raise your arms higher when you open them."),
            "Error2": ("open_width__worse", 1, "Open your arms wider."),
            "Error3": ("open_elbow_off90__worse", -1, "Keep your elbows bent at a right angle (90 degrees).")},
    "ELK": {"Error1": ("other_arm_angle__worse", -1, "Keep the lower arm down, along your body."),
            "Error2": ("lean_max__worse", 1, "Lean further to the side."),
            "Error3": ("hip_tilt__worse", -1, "Keep both buttocks on the chair.")},
    "RTK": {"Error1": ("low_wrist_height__worse", 1, "Lift your arms up to shoulder height."),
            "Error2": ("shoulder_width_min__worse", -1, "Turn your upper body further to each side."),
            "Error3": ("hip_tilt__worse", -1, "Keep both buttocks on the chair.")},
}
# said when the recording is judged incorrect but no rule stands out: the usual error
USUAL = "Error2"                       # RTK
MOVEMENT = {"CTK": "range__worse", "ELK": "range__worse", "RTK": "speed__mean"}
HARDLY = 0.4                            # share of the smallest usual movement or duration
GOOD = "Well done, the movement looks correct."
INCOMPLETE = {"movement": "The movement looks incomplete. Please repeat the full movement, twice.",
              "side": "One side was much shorter than the other. Please do the full movement on both sides."}


def side_ratio(f):
    """Length of the shorter execution as a share of the longer one (1 if the split failed)."""
    return (f["duration_s__mean"] - f["duration_s__diff"] / 2) / (f["duration_s__mean"] + f["duration_s__diff"] / 2)


class Rules:
    """Limits for one exercise, learned from training recordings."""

    def __init__(self, exercise: str):
        self.exercise = exercise

    def fit(self, X: pd.DataFrame, y: np.ndarray, error: np.ndarray, patients: np.ndarray):
        """y: 1 correct, 0 incorrect; error: "Error1".. for incorrect recordings."""
        self.limits = {}
        for name, (col, better, _) in RULES[self.exercise].items():
            v = better * X[col].values
            good, bad = y == 1, (y == 0) & (error == name)
            self.learned = bad.sum() >= MIN_EXAMPLES and len(np.unique(patients[bad])) >= 2
            limit = (best_threshold(y[good | bad], v[good | bad]) if self.learned
                     else np.percentile(v[good], EDGE))
            spread = np.subtract(*np.percentile(v[good], [75, 25])) + 1e-9
            self.limits[name] = (float(limit), float(spread), bool(self.learned))
        return self.fit_movement(X)

    def fit_movement(self, X: pd.DataFrame):
        """Every rated recording is a complete movement, correct or not."""
        self.least_movement = HARDLY * float(np.percentile(X[MOVEMENT[self.exercise]], EDGE))
        self.least_seconds = HARDLY * float(np.percentile(X["duration_s__mean"], EDGE))
        self.least_ratio = 0. if self.exercise == "CTK" else float(np.percentile(side_ratio(X), EDGE))
        return self

    def excess(self, f) -> dict:
        """How far each measurement is past its limit, in spreads of correct movements (> 0 = error)."""
        out = {}
        for name, (col, better, _) in RULES[self.exercise].items():
            limit, spread, _ = self.limits[name]
            out[name] = float((limit - better * f[col]) / spread)
        return out

    def incomplete(self, f) -> str:
        """Why the movement counts as incomplete (a key of INCOMPLETE), or "" if it is complete."""
        if f[MOVEMENT[self.exercise]] < self.least_movement or f["duration_s__mean"] < self.least_seconds:
            return "movement"
        return "side" if side_ratio(f) < self.least_ratio else ""


def ctk_error(excess: dict) -> str:
    return "Error1" if excess["Error1"] > 0 else "Error3"


def messages(exercise: str, correct: bool, incomplete: str, excess: dict) -> list[str]:
    """What the patient is told: at most two pieces of advice, most important first, and a note if
    one side was cut short. That check has false alarms, so it adds to the verdict, not replaces it."""
    if incomplete == "movement":
        return [INCOMPLETE["movement"]]
    note = [INCOMPLETE["side"]] if incomplete == "side" else []
    if correct:
        return [GOOD] + note
    if exercise == "ELK":
        errors = ["Error2"]                              # 40 of the 41 ELK errors
    elif exercise == "CTK":
        errors = [ctk_error(excess)]
    else:
        errors = sorted((e for e in excess if excess[e] > 0), key=lambda e: -excess[e])[:2] or [USUAL]
    return [RULES[exercise][e][2] for e in errors] + note


def load() -> pd.DataFrame:
    sp = pd.read_csv(PROCESSED / "splits.csv", dtype={"error_type": str}).fillna({"error_type": ""})
    typ = pd.read_csv(PROCESSED / "labels.csv", dtype=str)[["key", "type_A"]].fillna("")
    cols = ["key", "subject_key", "exercise", "fold", "include", "y", "eval_A", "eval_B", "exclude_reason"]
    F = pd.read_csv(RESULTS / "features.csv").drop(columns=["exercise", "subject_key", "fold", "include", "y"])
    return sp[cols].merge(typ, on="key").merge(F, on="key")


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    D = load()
    rows = []
    for ex in EXERCISES:
        d = D[D["exercise"] == ex].reset_index(drop=True)
        inc, pat = (d["include"] == 1).values, d["subject_key"].values
        typ = d["type_A"].values
        for p in np.unique(pat):
            tr = inc & (pat != p)
            rules = Rules(ex).fit(d[tr], d["y"].values[tr].astype(int), typ[tr], pat[tr])
            for i in np.flatnonzero(pat == p):
                f = d.loc[i]
                r = {k: f[k] for k in ("key", "exercise", "subject_key", "include", "y", "eval_A", "eval_B",
                                       "type_A", "exclude_reason")}
                r["incomplete"] = int(bool(rules.incomplete(f)))
                excess = rules.excess(f)
                r |= {f"excess_{e}": round(v, 3) for e, v in excess.items()}
                if ex == "CTK":
                    r["ctk_error"] = ctk_error(excess)
                rows.append(r)
    P = pd.DataFrame(rows)
    P.to_csv(RESULTS / "feedback_predictions.csv", index=False)

    L = ["# Error feedback, tested on unseen patients", "",
         "Limits are learned from the other five patients. Error types come from physician A; recordings "
         "both physicians rated the same way are used.", "", "## Rule checks", "",
         "Hit: the rule fires on recordings with that error. False alarm: it fires on correct recordings. "
         "Precision, recall and F1 (evaluate.scores(), positive = has this error) compare the recordings with "
         "that error against the correct ones: recall = hit; precision = of the recordings the rule fires on, "
         "the share that have the error.", ""]
    out, inc = [], P[P["include"] == 1]
    for ex in EXERCISES:
        g = inc[inc["exercise"] == ex]
        for e, (col, _, msg) in RULES[ex].items():
            bad, good = g[(g["y"] == 0) & (g["type_A"] == e)], g[g["y"] == 1]
            hit = f"{(bad[f'excess_{e}'] > 0).mean():.0%} of {len(bad)}" if len(bad) else "no examples"
            both = pd.concat([bad, good])
            s = scores(both["y"].astype(int), -both[f"excess_{e}"].fillna(0), (~(both[f"excess_{e}"] > 0)).astype(int))
            prf = [f"{s[k]:.2f}" if len(bad) else "-" for k in ("precision_incorrect", "recall_incorrect",
                                                               "f1_incorrect")]
            out.append([ex, e, col, msg, hit, f"{(good[f'excess_{e}'] > 0).mean():.0%} of {len(good)}"] + prf)
    L += table(["exercise", "error", "measurement", "message", "hit", "false alarm", "precision", "recall", "F1"],
               out)

    g = inc[(inc["exercise"] == "CTK") & (inc["y"] == 0) & inc["type_A"].isin(["Error1", "Error3"])]
    ba = balanced_accuracy_score(g["type_A"], g["ctk_error"])
    L += ["## CTK: arms too low (Error1) or elbows not at 90 degrees (Error3)", "",
          f"Balanced accuracy {ba:.2f} on {len(g)} incorrect recordings (guessing: 0.50).", ""]
    ct = pd.crosstab(g["type_A"], g["ctk_error"]).reindex(columns=["Error1", "Error3"], fill_value=0)
    L += table(["physician says", "rule says Error1", "rule says Error3"],
               [[i, r["Error1"], r["Error3"]] for i, r in ct.iterrows()])
    pt = g.assign(ok=g["type_A"] == g["ctk_error"]).groupby("subject_key")["ok"].agg(["sum", "size"])
    L += ["Right per patient: " + ", ".join(f"{p} {r['sum']}/{r['size']}" for p, r in pt.iterrows()) + ".", ""]
    s = scores((g["type_A"] == "Error3").astype(int), np.zeros(len(g)), (g["ctk_error"] == "Error3").astype(int))
    L += table(["error", "precision", "recall", "F1"],
               [["Error1 (arms too low)", f"{s['precision_incorrect']:.2f}", f"{s['recall_incorrect']:.2f}",
                 f"{s['f1_incorrect']:.2f}"],
                ["Error3 (elbows not at 90 degrees)", f"{s['precision_correct']:.2f}", f"{s['recall_correct']:.2f}",
                 f"{s['f1_correct']:.2f}"]])

    L += ["## Incomplete movements", "", "Recordings where the patient is told that the movement was incomplete or one side was cut short, "
          "by what the physicians said. A side cut short is a note next to the verdict.", ""]
    P["kind"] = np.where(P["eval_A"].isin(["Incomplete", "Motionless"]) & P["eval_B"].isin(["Incomplete", "Motionless"]),
                         "both say incomplete", np.where(P["exclude_reason"].eq("incomplete_or_motionless"),
                                                         "one says incomplete", "complete"))
    kinds = ["complete", "one says incomplete", "both say incomplete"]
    L += table(["exercise"] + kinds, [[ex] + [f"{x['incomplete'].sum()} of {len(x)}" for x in
                                              (P[(P["exercise"] == ex) & (P["kind"] == k)] for k in kinds)]
                                      for ex in EXERCISES])
    text = "\n".join(L)
    (RESULTS / "feedback_summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
