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
               "logreg": "Logistic regression", "svm": "SVM", "random_forest": "Random forest",
               "boosting": "Gradient boosting"}
MODEL_TEXT = {
    "clinical_rule": "One measurement and one limit, e.g. \"wrists lower than X = incorrect\".",
    "clinical_logreg": "Weighs together the few measurements a physician would look at (8-12).",
    "logreg": "Weighs together all measurements (44-50).",
    "svm": "Draws the widest possible border between correct and incorrect, using all measurements.",
    "random_forest": "300 decision trees that vote, using all measurements.",
    "boosting": "Many small decision trees, each one fixing the mistakes of the ones before.",
}


def report(P: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """extra_summary.md, written for readers outside the project. Every number comes from scores() via
    summarise(); this function only lays them out."""
    from cnn import difference
    R, T = summarise(P)
    E = pd.read_csv(RESULTS / "evaluation_results.csv")
    E = E[E["policy"] == LABEL_POLICY]
    both = pd.concat([R[R["policy"] == LABEL_POLICY], E[E["model"] == "majority"]], ignore_index=True)
    get = lambda m, ex="MACRO": both[(both["model"] == m) & (both["exercise"] == ex)].iloc[0]  # noqa: E731
    f = lambda v: f"{v:.2f}"  # noqa: E731
    four = lambda r: [f(r.bal_acc), f(r.precision_incorrect), f(r.recall_incorrect), f(r.f1_incorrect)]  # noqa: E731
    head = ["balanced accuracy", "precision", "recall", "F1"]
    me, old = get("selected+extra"), get("selected")
    x, lo, hi = difference(P, "selected+extra", "selected")
    n = {ex: get("selected+extra", ex) for ex in EXERCISES}

    L = ["# Results", "",
         "## In short", "",
         "The system watches a patient doing a low back pain exercise and says **correct** or **incorrect**. "
         "It was tested on 6 real patients; each patient was judged by a model that had never seen that patient.", "",
         f"- It finds **{me.recall_incorrect:.0%}** of the incorrect exercises (recall {f(me.recall_incorrect)}).",
         f"- When it says \"incorrect\", it is right **{me.precision_incorrect:.0%}** of the time "
         f"(precision {f(me.precision_incorrect)}).",
         f"- Balanced accuracy **{f(me.bal_acc)}** (0.50 = guessing, 1.00 = perfect). With only 6 patients the true "
         f"value could be anywhere from {f(me.ci_low)} to {f(me.ci_high)}.", "",
         "All numbers are averages of the three exercises (CTK, ELK, RTK).", "",
         "## The four scores", ""]
    L += table(["score", "question it answers"],
               [["recall", "Of all incorrect exercises, how many did the system find?"],
                ["precision", "When the system said \"incorrect\", how often was that true?"],
                ["F1", "Recall and precision together in one number."],
                ["balanced accuracy", "Average of \"incorrect ones found\" and \"correct ones passed\". "
                                      "The main score, because there are far more of one kind in some exercises."]])
    L += ["## Table 1: the system in use, exercise by exercise", "",
          "For each exercise the system picks one of the models in Tables 2 and 3, using the training patients only.", ""]
    L += table(["exercise", "recordings", "incorrect found", "correct wrongly called incorrect"] + head,
               [[ex, f"{r.n:.0f}", f"{r.caught:.0f} of {r.n_incorrect:.0f}",
                 f"{r.false_alarms:.0f} of {r.n_correct:.0f}"] + four(r) for ex, r in n.items()] +
               [["**Average**", f"{sum(r.n for r in n.values()):.0f}", "", ""] + four(me)])
    L += ["## Table 2: every model, trained on patients and healthy people", "",
          "Training data: the 5 other patients plus healthy people (group3, group2A).", ""]
    L += table(["model"] + head,
               [[MODEL_NAMES[k]] + four(get(f"{k} extra")) for k in MODEL_NAMES])
    L += ["## Table 3: every model, trained on patients only", "",
          "Training data: the 5 other patients only.", ""]
    L += table(["model"] + head,
               [["Earlier version of the system (picks among these)"] + four(old)] +
               [[MODEL_NAMES[k]] + four(get(f"{k} patients")) for k in MODEL_NAMES] +
               [["Majority (always gives the most common answer)"] + four(get("majority"))])
    L += ["## The models in one sentence", ""]
    L += table(["model", "what it does"],
               [["**System in use**", "For each exercise, picks the model below that works best on the "
                                      "training patients, and whether healthy people help."]] +
               [[MODEL_NAMES[k], MODEL_TEXT[k]] for k in MODEL_NAMES])

    L += ["---", "", "# Details (for questions)", "",
          "## Why not take the model with the highest score?", "",
          "Some single models score higher than the system in use (Table 2). But the test patients must not "
          "decide which model is used: that would make the result look better than it really is. The system "
          "chooses using the training patients only.", "",
          "## Did the healthy people help?", "",
          f"Balanced accuracy {f(me.bal_acc)} with them, {f(old.bal_acc)} without: {x:+.2f}. The 95% range of the "
          f"difference is {lo:+.2f} to {hi:+.2f}, so it is probably a real gain, but with 6 patients not proven.", "",
          "## Every model, exercise by exercise", "",
          "*(+ healthy)* = trained on patients and healthy people; *(patients)* = patients only.", ""]
    rows = [("selected+extra", "**System in use**"), ("selected", "Earlier version of the system")] + \
           [(f"{k} {d}", f"{MODEL_NAMES[k]} ({'+ healthy' if d == 'extra' else 'patients'})")
            for k in MODEL_NAMES for d in ("extra", "patients")] + [("majority", "Majority")]
    for ex in EXERCISES:
        L += [f"### {ex} ({n[ex].n:.0f} recordings, {n[ex].n_incorrect:.0f} incorrect)", ""]
        L += table(["model"] + head + ["incorrect found", "false alarms"],
                   [[name] + four(get(m, ex)) + [f"{get(m, ex).caught:.0f} of {get(m, ex).n_incorrect:.0f}",
                                                 f"{get(m, ex).false_alarms:.0f} of {get(m, ex).n_correct:.0f}"]
                    for m, name in rows])
    s = P[P["model"] == "selected+extra"].drop_duplicates(["exercise", "subject_key"])
    pick = lambda k: (f"{MODEL_NAMES[k.rsplit(' ', 1)[0]]} "  # noqa: E731
                      f"({'+ healthy' if k.endswith('extra') else 'patients'})")
    L += ["## Which model the system picked", "", "Each exercise was tested 6 times (once per patient).", ""]
    L += table(["exercise", "picked (times)"],
               [[ex, "; ".join(f"{pick(k)} x{v}" for k, v in g["note"].value_counts().items())]
                for ex, g in s.groupby("exercise")])
    acc = T.set_index(["model", "exercise", "subject_key"])["accuracy"]
    L += ["## Each patient", "", "Share of the patient's recordings the system in use judged right.", ""]
    L += table(["patient"] + EXERCISES, [[p] + [f"{acc['selected+extra', ex, p]:.2f}" for ex in EXERCISES]
                                         for p in sorted(s["subject_key"].unique())])
    L += ["Code names: the system in use is `selected+extra`, the earlier version `selected`. Every score comes from "
          "`scores()` in `src/evaluate.py`. Other models (DTW, CNN) are in `results/evaluation_summary.md` and "
          "`results/cnn_summary.md`."]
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
