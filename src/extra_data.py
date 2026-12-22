"""
Phase 13 - Do the healthy groups (group3, group2A) help the present models?

Usage:
    python src/extra_data.py            (run evaluate.py first)
    python src/extra_data.py --report   only rewrite the summary

Writes into results/: extra_features.csv, extra_predictions.csv, extra_results.csv, extra_summary.md

The same measurements (features.recording_features) are made for group3 and group2A. Every model type
of evaluate.py (not dtw_1nn) is trained in two versions: on the training patients only, and with the
extra people added. Correct and incorrect weigh the same inside every group and exercise, so the
group says nothing about the label, and group3 as a whole weighs at most as much as the patients.
Testing is unchanged: leave one group1A patient out; the inner loop scores only group1A patients.

  selected        the present procedure, patients only; must repeat evaluate.py's "selected"
  selected+extra  the inner loop chooses among both versions of every model type: the result
"""
import argparse
import warnings
from functools import partial

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import EXERCISES, EXTRA_GROUPS, LABEL_POLICY, PROCESSED, RESULTS
from evaluate import (META, POLICIES, ClinicalRule, Sklearn, boosting, forest, logreg, metrics_table, summarise, svm,
                      table)
from features import clinical_columns, recording_features
from preprocess_skeletons import clean, load_blazepose



# ------------------------------------------------------------------ weighted versions of the models
def weighted_threshold(y, score, w) -> float:
    """best_threshold() of evaluate.py with weights."""
    u = np.unique(score)
    if len(u) < 2:
        return .5
    cuts = (u[1:] + u[:-1]) / 2
    w1, w0 = w * (y == 1), w * (y == 0)
    ba = np.array([(w1[score >= c].sum() / w1.sum() + w0[score < c].sum() / w0.sum()) / 2 for c in cuts])
    best = np.flatnonzero(ba >= ba.max() - 1e-12)
    return float(cuts[best[len(best) // 2]])


class WeightedRule(ClinicalRule):
    def fit(self, X, y, w):
        auc = {c: roc_auc_score(y, d * X[c], sample_weight=w) for c, d in self.better.items()}
        self.column = max(auc, key=auc.get)
        self.sign = self.better[self.column]
        v = self.sign * X[self.column].values
        self.limit, self.scale = weighted_threshold(np.asarray(y), v, w), v.std() + 1e-9
        return self


class WeightedSklearn(Sklearn):
    def fit(self, X, y, w):
        """The models already weigh classes equally overall (class_weight="balanced"), so that part is
        taken out of w; with patients only this gives exactly the models of evaluate.py."""
        y = np.asarray(y)
        w = w / (len(y) / (2 * np.bincount(y, minlength=2)[y]))
        m = self.model
        key = f"{m.steps[-1][0]}__sample_weight" if hasattr(m, "steps") else "sample_weight"
        m.fit(X, y, **{key: w})
        return self


def candidates(exercise: str) -> dict:
    grid = lambda make, values: [partial(WeightedSklearn, partial(make, v)) for v in values]  # noqa: E731
    return {"clinical_rule": ("clinical", [partial(WeightedRule, clinical_columns(exercise))]),
            "clinical_logreg": ("clinical", grid(logreg, [.1, .01, 1])),
            "logreg": ("all", grid(logreg, [.1, .01, 1])),
            "svm": ("all", grid(svm, [1, .3, 3])),
            "random_forest": ("all", grid(forest, [2, 5])),
            "boosting": ("all", grid(boosting, [5, 10]))}


def weights(d: pd.DataFrame, y=None) -> np.ndarray:
    """Classes equal inside every group; a group weighs as much as its size, at most as much as group1A.
    y: the labels being learned (default d["y"], the consensus label)."""
    d = d.reset_index(drop=True).assign(y=d["y"].values if y is None else np.asarray(y))
    w = np.zeros(len(d))
    n_main = (d["group"] == "G1A").sum()
    for g, part in d.groupby("group"):
        size = len(part) if g == "G1A" else min(len(part), n_main or len(part))
        for _, c in part.groupby("y"):
            w[c.index] = size / 2 / len(c)
    return w * len(d) / w.sum()


# ------------------------------------------------------------------ data
def extra_features() -> pd.DataFrame:
    path = RESULTS / "extra_features.csv"
    if path.exists():
        return pd.read_csv(path)
    d = pd.read_csv(PROCESSED / "splits_all.csv", low_memory=False)
    d = d[d["group"].isin(EXTRA_GROUPS) & (d["include"] == 1)]
    rows = []
    for r in d.itertuples():
        f, _, sp = recording_features(clean(load_blazepose(r.path_skeleton)[0], r.group), r.exercise)
        rows.append({"key": r.key, "group": r.group, "exercise": r.exercise, "subject_key": r.subject_key,
                     "y": r.y, "split_ok": int(sp["ok"])} | f)
    F = pd.DataFrame(rows)
    F.to_csv(path, index=False)
    return F


def disputed_extra() -> pd.DataFrame:
    """group2A recordings with a label under rule A or strict but none under consensus (the physicians
    disagree): only the comparison of label rules uses them; extra_features.csv stays as it is."""
    S = pd.read_csv(PROCESSED / "splits_all.csv", low_memory=False)
    d = S[S["group"].isin(EXTRA_GROUPS) & S["y_consensus"].isna() & (S["y_A"].notna() | S["y_strict"].notna())]
    rows = []
    for r in d.itertuples():
        f, _, sp = recording_features(clean(load_blazepose(r.path_skeleton)[0], r.group), r.exercise)
        rows.append({"key": r.key, "group": r.group, "exercise": r.exercise, "subject_key": r.subject_key,
                     "y": np.nan, "split_ok": int(sp["ok"])} | f)
    return pd.DataFrame(rows)


def load(all_rules: bool = False) -> dict:
    """all_rules: also give the extra people their label under rule A and strict (comparison of label rules)."""
    sp = pd.read_csv(PROCESSED / "splits.csv")
    F = pd.read_csv(RESULTS / "features.csv").set_index("key")
    sp = sp[sp["key"].isin(F.index)].copy()
    sp["task"] = ~sp[["eval_A", "eval_B"]].isin(["Incomplete", "Motionless"]).any(axis=1)
    G = sp.join(F.drop(columns=[c for c in META if c in F and c != "key"]), on="key")
    G["group"] = "G1A"
    E = extra_features()
    E = E.copy()
    if all_rules:
        E = pd.concat([E, disputed_extra()], ignore_index=True)
        S = pd.read_csv(PROCESSED / "splits_all.csv", low_memory=False).set_index("key")
        for c in ("y_A", "y_strict", "eval_A", "eval_B"):
            E[c] = E["key"].map(S[c])
    E["task"], E["y_consensus"] = True, E["y"]
    all_ = pd.concat([G, E], ignore_index=True)
    feats = [c for c in F.columns if c not in META]
    data = {}
    for ex in EXERCISES:
        d = all_[all_["exercise"] == ex].reset_index(drop=True)
        X = d[feats].dropna(axis=1, how="all")
        X = X.fillna(X[d["group"] == "G1A"].median())      # safety only: no measurement is missing (checked 2026-12-18)
        data[ex] = (d, {"all": X, "clinical": X[list(clinical_columns(ex))]}, candidates(ex))
    return data


# ------------------------------------------------------------------ test
def fold(d, sets, models, leave_out: str = "", policy: str = LABEL_POLICY) -> dict:
    """Every candidate trained without the patient `leave_out` ("" = all six patients):
    "<model> <patients|extra>" -> (fitted model, threshold, inner AUC, columns). final_model.py uses this too."""
    y_all = d[POLICIES[policy]].values
    main = (d["group"] == "G1A").values
    patients = np.where(main, d["subject_key"].values, "")
    usable = d["task"].values & ~np.isnan(y_all) & ~(main & (patients == leave_out))
    out = {}
    for version, allowed in (("patients", main), ("extra", np.ones(len(d), bool))):
        train = usable & allowed
        for name, (cols, settings) in models.items():
            make, thr, auc = fit(settings, sets[cols], y_all, d, train, main, patients)
            m = make().fit(sets[cols][train], y_all[train].astype(int), weights(d[train], y_all[train]))
            out[f"{name} {version}"] = (m, .5 if name == "clinical_rule" else thr, auc, cols)
    return out


def pick(out: dict, versions=("patients", "extra")) -> str:
    """Best inner AUC among the allowed versions; the simplest model if none could be scored."""
    scored = {k: v[2] for k, v in out.items() if k.split()[1] in versions and not np.isnan(v[2])}
    return max(scored, key=scored.get) if scored else "clinical_rule patients"


def run(data: dict, policy: str = LABEL_POLICY) -> pd.DataFrame:
    rows = []
    col = POLICIES[policy]
    for ex in EXERCISES:
        d, sets, models = data[ex]
        main = (d["group"] == "G1A").values
        for p in np.unique(d.loc[main, "subject_key"]):
            fitted = fold(d, sets, models, p, policy)
            test = main & (d["subject_key"] == p).values & d["task"].values
            out = {k: (m.score(sets[cols][test]), thr, auc, getattr(m, "column", ""))
                   for k, (m, thr, auc, cols) in fitted.items()}
            for tag, versions in (("selected", ["patients"]), ("selected+extra", ["patients", "extra"])):
                k = pick(fitted, versions)
                out[tag] = (*out[k][:3], k)
            for name, (s, thr, auc, note) in out.items():
                for r, sc in zip(d[test].itertuples(), s):
                    yt = getattr(r, col)
                    rows.append({"policy": policy, "model": name, "exercise": ex, "key": r.key,
                                 "subject_key": p, "role": "test" if not np.isnan(yt) else "disputed",
                                 "y_true": yt, "eval_A": r.eval_A, "eval_B": r.eval_B, "score": sc, "threshold": thr,
                                 "y_pred": int(sc >= thr), "inner_auc": auc, "note": note})
        print(f"  {ex} done", flush=True)
    return pd.DataFrame(rows)


def fit(settings, X, y_all, d, train, main, patients):
    """(best setting, threshold, inner AUC): inner loop over the training patients, scored on group1A only."""
    best = (settings[0], .5, np.nan)
    for make in settings:
        s = np.full(len(d), np.nan)
        for q in np.unique(patients[train & main]):
            tr = train & (patients != q)
            if len(np.unique(y_all[tr])) == 2:
                te = train & (patients == q)
                s[te] = make().fit(X[tr], y_all[tr].astype(int), weights(d[tr], y_all[tr])).score(X[te])
        ok = ~np.isnan(s) & main
        if len(np.unique(y_all[ok])) < 2:
            continue
        auc = roc_auc_score(y_all[ok], s[ok])
        if np.isnan(best[2]) or auc > best[2] + 1e-9:
            best = (make, weighted_threshold(y_all[ok].astype(int), s[ok], np.ones(ok.sum())), auc)
    return best


MODEL_NAMES = {"clinical_rule": "Clinical rule", "clinical_logreg": "Clinical logistic regression",
               "logreg": "Logistic regression", "svm": "SVM (support vector machine)",
               "random_forest": "Random forest", "boosting": "Gradient boosting"}
MODEL_TEXT = {
    "clinical_rule": "One clinical measurement and one cut-off: on the wrong side of the cut-off the recording is "
                     "called incorrect. The training patients choose the measurement and the cut-off.",
    "clinical_logreg": "Logistic regression on the clinical measurements only (CTK 12, ELK 8, RTK 8): each "
                       "measurement gets a weight, and the weighted sum gives the chance that the recording is correct.",
    "logreg": "The same method on all measurements (CTK 44, ELK 47, RTK 50).",
    "svm": "All measurements; looks for the boundary that separates correct from incorrect recordings with the "
           "widest margin.",
    "random_forest": "300 decision trees on all measurements, each grown on a random part of the training data; "
                     "the trees vote.",
    "boosting": "Small decision trees (depth 3) on all measurements, added one after another, each one correcting "
                "the mistakes of the ones before.",
}
DATA_NAMES = {"patients": "patients only", "extra": "patients + healthy"}


def pretty(m: str) -> str:
    if m == "selected+extra":
        return "**System in use** (`selected+extra`)"
    if m == "selected":
        return "Patients-only version (`selected`)"
    if m == "majority":
        return "Majority baseline"
    kind, data = m.rsplit(" ", 1)
    return f"{MODEL_NAMES[kind]}, {DATA_NAMES[data]}"


def report(P: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """extra_summary.md, written to be read by someone outside the project. Every number comes from scores()
    via summarise(); the layout only arranges them."""
    from cnn import difference
    R, T = summarise(P)
    E = pd.read_csv(RESULTS / "evaluation_results.csv")
    E = E[E["policy"] == LABEL_POLICY]
    old = E[(E["model"] == "selected") & (E["exercise"] == "MACRO")]["bal_acc"].iat[0]
    both = pd.concat([R[R["policy"] == LABEL_POLICY], E[E["model"] == "majority"]], ignore_index=True)
    get = lambda m, ex: both[(both["model"] == m) & (both["exercise"] == ex)].iloc[0]  # noqa: E731
    f = lambda v: f"{v:.2f}"  # noqa: E731
    bal = lambda r: f"{r.bal_acc:.2f} [{r.ci_low:.2f}-{r.ci_high:.2f}]"  # noqa: E731
    exname = lambda ex: "**Average**" if ex == "MACRO" else ex  # noqa: E731
    found = lambda r, ex: "" if ex == "MACRO" else f"{r.caught:.0f} of {r.n_incorrect:.0f}"  # noqa: E731
    alarms = lambda r, ex: "" if ex == "MACRO" else f"{r.false_alarms:.0f} of {r.n_correct:.0f}"  # noqa: E731
    head = ["balanced accuracy [95% range]", "precision", "recall", "F1", "F1 macro"]
    nums = lambda r: [bal(r), f(r.precision_incorrect), f(r.recall_incorrect), f(r.f1_incorrect),  # noqa: E731
                      f(r.f1_macro)]
    n = {ex: get("selected+extra", ex) for ex in EXERCISES}
    singles = [f"{k} {d}" for k in MODEL_NAMES for d in DATA_NAMES]

    L = ["# Results of every model on unseen patients", "",
         "## How to read this", "",
         "- **Test:** each of the 6 patients of group1A is left out in turn. The models learn from the other 5 "
         "patients (and, where it says *patients + healthy*, also from group3 and group2A) and are then tested "
         "on the patient left out. Nothing from the test patient is used for learning or for any choice.",
         "- **Test recordings:** " + ", ".join(f"{ex} {n[ex].n:.0f} ({n[ex].n_incorrect:.0f} incorrect)"
                                                for ex in EXERCISES) + f"; {sum(n[ex].n for ex in EXERCISES):.0f} "
         "in all. Labels: both physicians agree.",
         "- **What the system has to find: the incorrect recordings** (positive class = incorrect).",
         "- **Balanced accuracy** (main score): the mean of *share of incorrect recordings found* and *share of "
         "correct recordings passed*. 0.50 = guessing, 1.00 = perfect. Used because the classes are unbalanced "
         "(e.g. RTK has 7 incorrect out of 45).",
         "- **Precision:** of the recordings the model called incorrect, the share that really are incorrect.",
         "- **Recall:** of the incorrect recordings, the share the model found.",
         "- **F1:** precision and recall combined into one number (for the incorrect class). **F1 macro:** the "
         "mean of the F1 for incorrect and the F1 for correct.",
         "- **[95% range]:** how far the score could move with other patients (drawing patients again). With 6 "
         "patients it is wide.",
         "- **Average:** the mean of the three exercises, so that no exercise counts more than another.",
         "- *patients only* = trained on the 5 training patients; *patients + healthy* = also on group3 (3 healthy "
         "people acting out the errors) and group2A (6 healthy adults rated by the physicians).",
         "- All numbers come from one function, `scores()` in `src/evaluate.py`, for every model.", "",
         "## 1. The system in use", "",
         "In every fold and for every exercise, the 5 training patients choose the model type, its settings, the "
         "decision threshold and whether the healthy people are added (inner cross-validation). The test patient "
         "plays no part in these choices. **This is the result to quote.**", ""]
    L += table(["exercise"] + head + ["incorrect found", "correct called incorrect"],
               [[exname(ex)] + nums(get("selected+extra", ex)) + [found(get("selected+extra", ex), ex),
                                                                  alarms(get("selected+extra", ex), ex)]
                for ex in EXERCISES + ["MACRO"]])
    x, lo, hi = difference(P, "selected+extra", "selected")
    L += ["### Compared with the patients-only version", "",
          f"The same procedure without the healthy people gave {old:.2f}. Average of the three exercises:", ""]
    a, b = get("selected", "MACRO"), get("selected+extra", "MACRO")
    L += table(["", "patients-only version", "system in use"],
               [["balanced accuracy", bal(a), bal(b)]] +
               [[k, f(getattr(a, c)), f(getattr(b, c))] for k, c in
                (("precision", "precision_incorrect"), ("recall", "recall_incorrect"), ("F1", "f1_incorrect"),
                 ("F1 macro", "f1_macro"))])
    L += [f"Difference in balanced accuracy: {x:+.2f}, 95% range {lo:+.2f} to {hi:+.2f} (the same patients drawn "
          "for both). Probably a real gain, but with 6 patients it is not proven.", "",
          "### What the training patients chose (6 folds per exercise)", ""]
    s = P[P["model"] == "selected+extra"].drop_duplicates(["exercise", "subject_key"])
    L += table(["exercise", "chosen model (number of folds)"],
               [[ex, "; ".join(f"{pretty(k)} ({v})" for k, v in g["note"].value_counts().items())]
                for ex, g in s.groupby("exercise")])

    L += ["## 2. All models side by side (average of the three exercises)", "",
          "Each single model was also tested on its own, with its settings and threshold chosen by the training "
          "patients. Some single models score higher than the system in use, but **choosing a model because of "
          "these test scores would make the result look better than it is**, so they are shown for comparison "
          "only. The majority baseline always gives the answer most common in the training data.", ""]
    L += table(["model", "training data"] + head,
               [[pretty(m), "chosen in each fold"] + nums(get(m, "MACRO")) for m in ["selected+extra"]] +
               [[pretty(m), "patients only"] + nums(get(m, "MACRO")) for m in ["selected", "majority"]] +
               [pretty(m).split(", ") + nums(get(m, "MACRO")) for m in singles])

    L += ["## 3. Each model in detail", "",
          "Per exercise and for both kinds of training data. *Incorrect found* = recall as counts; *false alarms* "
          "= correct recordings called incorrect.", ""]
    for k in MODEL_NAMES:
        L += [f"### {MODEL_NAMES[k]}", "", MODEL_TEXT[k], ""]
        L += table(["exercise", "training data"] + head + ["incorrect found", "false alarms"],
                   [[exname(ex), DATA_NAMES[d]] + nums(get(f"{k} {d}", ex)) +
                    [found(get(f"{k} {d}", ex), ex), alarms(get(f"{k} {d}", ex), ex)]
                    for ex in EXERCISES + ["MACRO"] for d in DATA_NAMES])

    acc = T.set_index(["model", "exercise", "subject_key"])["accuracy"]
    L += ["## 4. Each test patient", "",
          "Share of the patient's recordings judged right, system in use / patients-only version.", ""]
    L += table(["patient"] + EXERCISES, [[p] + [f"{acc['selected+extra', ex, p]:.2f} / {acc['selected', ex, p]:.2f}"
                                                for ex in EXERCISES] for p in sorted(s["subject_key"].unique())])
    L += ["Other models: DTW and the patients-only results in `results/evaluation_summary.md`, the CNN in "
          "`results/cnn_summary.md` and `results/sequence_summary.md`, the error messages in "
          "`results/feedback_summary.md`, the three label rules in `results/extra_rules.md`."]
    return "\n".join(L) + "\n", R


RULE_NAMES = {"consensus": "both physicians agree", "strict": "incorrect if either says so",
              "A": "physician A alone"}


def rules_report() -> str:
    """The present system (selected+extra) and the patients-only one under each label rule."""
    P = pd.concat([pd.read_csv(RESULTS / "extra_predictions.csv")]
                  + [pd.read_csv(RESULTS / f"extra_predictions_{r}.csv") for r in POLICIES if r != "consensus"],
                  ignore_index=True).fillna({"note": ""})
    P = P[P["model"].isin(["selected", "selected+extra"])]
    R, _ = summarise(P)
    cell = lambda r: f"{r.bal_acc:.2f} [{r.ci_low:.2f}-{r.ci_high:.2f}]"  # noqa: E731
    rows = []
    for rule in POLICIES:
        r = R[R["policy"] == rule]
        n = P[(P["policy"] == rule) & (P["model"] == "selected") & (P["role"] == "test")]["key"].nunique()
        for m in ("selected+extra", "selected"):
            get = lambda ex: r[(r["model"] == m) & (r["exercise"] == ex)].iloc[0]  # noqa: E731
            rows.append([f"{rule} ({RULE_NAMES[rule]})", n, m] + [cell(get(ex)) for ex in EXERCISES + ["MACRO"]])
    L = ["# The present system under the three label rules", "",
         "Balanced accuracy on unseen group1A patients (0.50 = guessing), 95% interval from drawing patients. "
         "**consensus is the rule in use** (`config.LABEL_POLICY`); the other two only show how much the result "
         "depends on it. `selected+extra` is the present system, `selected` the patients-only one (0.79). "
         "Under each rule the training data, the inner-loop choices and the test labels all follow that rule; "
         "group3 has the same label under every rule (from its file names), group2A follows the rule.", ""]
    L += table(["label rule", "group1A recordings", "model"] + EXERCISES + ["average"], rows)
    for rule in POLICIES:
        from cnn import difference
        x, lo, hi = difference(P[P["policy"] == rule], "selected+extra", "selected")
        L.append(f"- {rule}: selected+extra minus selected {x:+.2f} [{lo:+.2f} to {hi:+.2f}]")
    s = P[(P["policy"] == "consensus") & (P["model"] == "selected+extra")]
    d = s[s["role"] == "disputed"]
    if len(d):
        a = ((d["y_pred"] == 1) == (d["eval_A"] == "Correct")).mean()
        L += ["", f"On the {len(d)} recordings the physicians disagree on (consensus rule, not used for training) "
                  f"the present system sides with physician A in {a:.0%} and with physician B in {1 - a:.0%}."]
    for rule in POLICIES:
        part = metrics_table(R, ["selected+extra", "selected"], rule)
        L += ["", part[0].replace("F1", f"F1: rule {rule} ({RULE_NAMES[rule]})")] + part[1:]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--policy", choices=[r for r in POLICIES if r != LABEL_POLICY],
                    help="test under another label rule (comparison only); writes extra_predictions_<rule>.csv")
    ap.add_argument("--rules-report", action="store_true", help="write extra_rules.md from the three rule runs")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    if args.policy:
        run(load(all_rules=True), args.policy).to_csv(RESULTS / f"extra_predictions_{args.policy}.csv", index=False)
        return
    if args.rules_report:
        text = rules_report()
        (RESULTS / "extra_rules.md").write_text(text, encoding="utf-8")
        print(text)
        return
    if not args.report:
        run(load()).to_csv(RESULTS / "extra_predictions.csv", index=False)
    text, R = report(pd.read_csv(RESULTS / "extra_predictions.csv").fillna({"note": ""}))
    R.round(4).to_csv(RESULTS / "extra_results.csv", index=False)
    (RESULTS / "extra_summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
