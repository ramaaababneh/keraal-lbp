"""
Precision, recall, F1 and the counts behind them, for every model tested on unseen group1A patients.

Usage:
    python src/model_metrics.py

Trains nothing: it reads the test predictions that the other scripts saved (label rule config.LABEL_POLICY)
and writes into results/:

  model_metrics.csv   one row per model and exercise, plus MACRO (mean of the three exercises)
  model_metrics.md    the same as readable tables

Read from (a file that is missing is skipped):
  extra_predictions.csv       the six model types, trained on patients only and with the healthy groups,
                              "selected+extra" = the system in use, "selected" = patients only (0.79)
  evaluation_predictions.csv  majority (always the more common answer) and dtw_1nn
  cnn_predictions.csv         the CNN of Phase 12
  sequence_predictions.csv    the small CNN of Phase 6

"Positive" = incorrect: the system's job is to catch incorrect exercises.
  recall    of the incorrect recordings, the share the model calls incorrect ("caught")
  precision of the recordings the model calls incorrect, the share that really are
  F1        one number combining the two
The same three for "correct", F1 macro (mean of both F1) and balanced accuracy (mean of both recalls,
0.50 = guessing; the headline figure of the project) are given too. Balanced accuracy and F1 macro must
equal those in extra_results.csv and evaluation_results.csv: the script checks this.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score

from config import EXERCISES, LABEL_POLICY, RESULTS

SOURCES = [  # file, models to keep (None = all), new names
    ("extra_predictions.csv", None, {}),
    ("evaluation_predictions.csv", ["majority", "dtw_1nn"], {}),
    ("cnn_predictions.csv", ["cnn"], {"cnn": "cnn_phase12"}),
    ("sequence_predictions.csv", None, {"cnn": "cnn_small_phase6"}),
]
# model -> (plain name, trained on)
NAMES = {
    "selected+extra": ("THE SYSTEM IN USE (chosen per exercise by the training patients)", "patients or patients + healthy"),
    "selected": ("the system before 2026-12-18 (chosen by the training patients)", "patients"),
    "clinical_rule": ("clinical rule: one measurement and one limit", None),
    "clinical_logreg": ("logistic regression on the clinical measurements", None),
    "logreg": ("logistic regression on all measurements", None),
    "svm": ("SVM on all measurements", None),
    "random_forest": ("random forest, 300 trees", None),
    "boosting": ("gradient boosting", None),
    "dtw_1nn": ("DTW: nearest whole movement (comparison only)", "patients"),
    "cnn_phase12": ("CNN, Phase 12 (deep learning)", "chosen by the training patients"),
    "cnn_small_phase6": ("small CNN, Phase 6 (deep learning)", "patients"),
    "majority": ("always the more common answer (baseline)", "patients"),
}
TRAINED_ON = {"patients": "patients", "extra": "patients + healthy"}


def describe(model: str) -> tuple[str, str]:
    base, _, version = model.partition(" ")
    name, on = NAMES.get(base, (base, None))
    return name, on or TRAINED_ON.get(version, version)


def load() -> pd.DataFrame:
    parts = []
    for file, keep, rename in SOURCES:
        path = RESULTS / file
        if not path.exists():
            print(f"  skipped (missing): {path.as_posix()}")
            continue
        P = pd.read_csv(path)
        P = P[(P["policy"] == LABEL_POLICY) & (P["role"] == "test")]
        if keep is not None:
            P = P[P["model"].isin(keep)]
        parts.append(P.assign(model=P["model"].replace(rename))[["model", "exercise", "y_true", "y_pred"]])
    return pd.concat(parts, ignore_index=True)


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y, p = y.astype(int), p.astype(int)
    kw = {"zero_division": 0}
    return {
        "n": len(y), "n_incorrect": int((y == 0).sum()), "n_correct": int((y == 1).sum()),
        "caught": int(((y == 0) & (p == 0)).sum()),          # incorrect, called incorrect
        "missed": int(((y == 0) & (p == 1)).sum()),          # incorrect, called correct
        "false_alarms": int(((y == 1) & (p == 0)).sum()),    # correct, called incorrect
        "correct_passed": int(((y == 1) & (p == 1)).sum()),  # correct, called correct
        "bal_acc": balanced_accuracy_score(y, p), "accuracy": accuracy_score(y, p),
        "precision_incorrect": precision_score(y, p, pos_label=0, **kw),
        "recall_incorrect": recall_score(y, p, pos_label=0, **kw),
        "f1_incorrect": f1_score(y, p, pos_label=0, **kw),
        "precision_correct": precision_score(y, p, pos_label=1, **kw),
        "recall_correct": recall_score(y, p, pos_label=1, **kw),
        "f1_correct": f1_score(y, p, pos_label=1, **kw),
        "f1_macro": f1_score(y, p, average="macro", **kw),
    }


def table(head: list, rows: list) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + \
           ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def check(R: pd.DataFrame) -> None:
    """Balanced accuracy and F1 macro must repeat the figures the other scripts saved."""
    for file in ("extra_results.csv", "evaluation_results.csv", "cnn_results.csv", "sequence_results.csv"):
        path = RESULTS / file
        if not path.exists():
            continue
        S = pd.read_csv(path)
        S = S[(S["policy"] == LABEL_POLICY) & S["exercise"].isin(EXERCISES)]
        rename = {"cnn_results.csv": {"cnn": "cnn_phase12"}, "sequence_results.csv": {"cnn": "cnn_small_phase6"}}
        S = S.assign(model=S["model"].replace(rename.get(file, {})))
        m = S.merge(R, on=["model", "exercise"], suffixes=("_saved", ""))
        for col in ("bal_acc", "f1_macro"):
            if f"{col}_saved" in m:
                diff = (m[f"{col}_saved"] - m[col]).abs().max()
                if diff > 5.01e-5:  # the saved files are rounded to 4 decimals
                    raise SystemExit(f"{col} differs from {file} by {diff}: stop and look")
        print(f"  {file}: balanced accuracy and F1 macro repeated ({len(m)} rows)")


def main() -> None:
    P = load()
    rows = [{"model": m, "exercise": ex, **metrics(q["y_true"].values, q["y_pred"].values)}
            for (m, ex), q in P.groupby(["model", "exercise"])]
    R = pd.DataFrame(rows)
    check(R)
    num = [c for c in R.columns if c not in ("model", "exercise")]
    macro = R.groupby("model")[num].agg(lambda v: v.sum() if v.name.startswith(("n", "caught", "missed", "false",
                                                                                   "correct_")) else v.mean())
    R = pd.concat([R, macro.reset_index().assign(exercise="MACRO")], ignore_index=True)
    R.insert(1, "name", R["model"].map(lambda m: describe(m)[0]))
    R.insert(2, "trained_on", R["model"].map(lambda m: describe(m)[1]))
    R.round(4).to_csv(RESULTS / "model_metrics.csv", index=False)

    order = R[R["exercise"] == "MACRO"].sort_values("bal_acc", ascending=False)["model"].tolist()
    order = ["selected+extra"] + [m for m in order if m != "selected+extra"]
    f = lambda v: f"{v:.2f}"  # noqa: E731
    L = ["# Precision, recall and F1 of every model", "",
         f"Unseen group1A patients (leave-one-patient-out), label rule `{LABEL_POLICY}`. Computed by "
         "`src/model_metrics.py` from the saved test predictions; nothing is trained again.", "",
         "- **Positive = incorrect**: the system's job is to catch incorrect exercises.",
         "- **Recall** = of the incorrect recordings, the share caught. **Precision** = of the recordings called "
         "incorrect, the share that really are. **F1** combines the two.",
         "- **Balanced accuracy** = mean of the share of incorrect caught and the share of correct passed "
         "(0.50 = guessing). It is the headline figure because the exercises are unbalanced "
         "(RTK: 7 incorrect of 45).",
         "- **Average** = mean of the three exercises (each exercise counts the same).",
         "- The system in use is the first row. Some single models score higher on these patients; they are not "
         "chosen for that reason, because that would be choosing on the test patients. The model and its settings "
         "were chosen in every fold by the five training patients only.", "",
         "## Average of the three exercises", ""]
    M = R[R["exercise"] == "MACRO"].set_index("model")
    L += table(["model", "trained on", "balanced accuracy", "precision", "recall", "F1", "F1 macro"],
               [[M.at[m, "name"], M.at[m, "trained_on"], f(M.at[m, "bal_acc"]), f(M.at[m, "precision_incorrect"]),
                 f(M.at[m, "recall_incorrect"]), f(M.at[m, "f1_incorrect"]), f(M.at[m, "f1_macro"])] for m in order])
    for ex in EXERCISES:
        E = R[R["exercise"] == ex].set_index("model")
        n = E.iloc[0]
        L += [f"## {ex}: {n['n_incorrect']} incorrect, {n['n_correct']} correct", ""]
        L += table(["model", "trained on", "balanced accuracy", "precision", "recall", "F1",
                    "incorrect caught", "incorrect missed", "correct called incorrect"],
                   [[E.at[m, "name"], E.at[m, "trained_on"], f(E.at[m, "bal_acc"]), f(E.at[m, "precision_incorrect"]),
                     f(E.at[m, "recall_incorrect"]), f(E.at[m, "f1_incorrect"]),
                     f"{E.at[m, 'caught']} of {E.at[m, 'n_incorrect']}", E.at[m, "missed"], E.at[m, "false_alarms"]]
                    for m in order if m in E.index])
    (RESULTS / "model_metrics.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
