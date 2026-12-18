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
from evaluate import (META, POLICIES, ClinicalRule, Sklearn, boosting, forest, logreg, summarise, svm, table)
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


def weights(d: pd.DataFrame) -> np.ndarray:
    """Classes equal inside every group; a group weighs as much as its size, at most as much as group1A."""
    w = np.zeros(len(d))
    n_main = (d["group"] == "G1A").sum()
    for g, part in d.reset_index(drop=True).groupby("group"):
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


def load() -> dict:
    sp = pd.read_csv(PROCESSED / "splits.csv")
    F = pd.read_csv(RESULTS / "features.csv").set_index("key")
    sp = sp[sp["key"].isin(F.index)].copy()
    sp["task"] = ~sp[["eval_A", "eval_B"]].isin(["Incomplete", "Motionless"]).any(axis=1)
    G = sp.join(F.drop(columns=[c for c in META if c in F and c != "key"]), on="key")
    G["group"] = "G1A"
    E = extra_features()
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
def fold(d, sets, models, leave_out: str = "") -> dict:
    """Every candidate trained without the patient `leave_out` ("" = all six patients):
    "<model> <patients|extra>" -> (fitted model, threshold, inner AUC, columns). final_model.py uses this too."""
    y_all = d[POLICIES[LABEL_POLICY]].values
    main = (d["group"] == "G1A").values
    patients = np.where(main, d["subject_key"].values, "")
    usable = d["task"].values & ~np.isnan(y_all) & ~(main & (patients == leave_out))
    out = {}
    for version, allowed in (("patients", main), ("extra", np.ones(len(d), bool))):
        train = usable & allowed
        for name, (cols, settings) in models.items():
            make, thr, auc = fit(settings, sets[cols], y_all, d, train, main, patients)
            m = make().fit(sets[cols][train], y_all[train].astype(int), weights(d[train]))
            out[f"{name} {version}"] = (m, .5 if name == "clinical_rule" else thr, auc, cols)
    return out


def pick(out: dict, versions=("patients", "extra")) -> str:
    """Best inner AUC among the allowed versions; the simplest model if none could be scored."""
    scored = {k: v[2] for k, v in out.items() if k.split()[1] in versions and not np.isnan(v[2])}
    return max(scored, key=scored.get) if scored else "clinical_rule patients"


def run(data: dict) -> pd.DataFrame:
    rows = []
    col = POLICIES[LABEL_POLICY]
    for ex in EXERCISES:
        d, sets, models = data[ex]
        main = (d["group"] == "G1A").values
        for p in np.unique(d.loc[main, "subject_key"]):
            fitted = fold(d, sets, models, p)
            test = main & (d["subject_key"] == p).values & d["task"].values
            out = {k: (m.score(sets[cols][test]), thr, auc, getattr(m, "column", ""))
                   for k, (m, thr, auc, cols) in fitted.items()}
            for tag, versions in (("selected", ["patients"]), ("selected+extra", ["patients", "extra"])):
                k = pick(fitted, versions)
                out[tag] = (*out[k][:3], k)
            for name, (s, thr, auc, note) in out.items():
                for r, sc in zip(d[test].itertuples(), s):
                    yt = getattr(r, col)
                    rows.append({"policy": LABEL_POLICY, "model": name, "exercise": ex, "key": r.key,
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
                s[te] = make().fit(X[tr], y_all[tr].astype(int), weights(d[tr])).score(X[te])
        ok = ~np.isnan(s) & main
        if len(np.unique(y_all[ok])) < 2:
            continue
        auc = roc_auc_score(y_all[ok], s[ok])
        if np.isnan(best[2]) or auc > best[2] + 1e-9:
            best = (make, weighted_threshold(y_all[ok].astype(int), s[ok], np.ones(ok.sum())), auc)
    return best


def report(P: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    from cnn import difference
    R, T = summarise(P)
    get = lambda m, ex: R[(R["model"] == m) & (R["exercise"] == ex)].iloc[0]  # noqa: E731
    E = pd.read_csv(RESULTS / "evaluation_results.csv")
    old = E[(E["policy"] == LABEL_POLICY) & (E["model"] == "selected") & (E["exercise"] == "MACRO")]["bal_acc"].iat[0]
    L = ["# Do group3 and group2A help the present models?", "",
         "Balanced accuracy on unseen group1A patients (0.50 = guessing), 95% interval from drawing patients. "
         f"`selected` must repeat evaluate.py ({old:.2f}). **Quote `selected+extra`**: the training patients "
         "chose between patients only and patients plus the extra people. The other rows only explain it.", ""]
    names = ["selected", "selected+extra"] + sorted(m for m in P["model"].unique() if " " in m)
    L += table(["model"] + EXERCISES + ["average"],
               [[m] + [f"{get(m, ex).bal_acc:.2f} [{get(m, ex).ci_low:.2f}-{get(m, ex).ci_high:.2f}]"
                       for ex in EXERCISES + ["MACRO"]] for m in names])
    x, lo, hi = difference(P, "selected+extra", "selected")
    L += [f"selected+extra minus selected: {x:+.2f} [{lo:+.2f} to {hi:+.2f}] (same patients drawn for both)", "",
          "## What the training patients chose", ""]
    s = P[P["model"] == "selected+extra"].drop_duplicates(["exercise", "subject_key"])
    L += table(["exercise", "folds"], [[ex, ", ".join(f"{k} x{v}" for k, v in g["note"].value_counts().items())]
                                       for ex, g in s.groupby("exercise")])
    acc = T.set_index(["model", "exercise", "subject_key"])["accuracy"]
    L += ["## Accuracy per test patient (selected+extra / selected)", ""]
    L += table(["patient"] + EXERCISES, [[p] + [f"{acc['selected+extra', ex, p]:.2f} / {acc['selected', ex, p]:.2f}"
                                                for ex in EXERCISES] for p in sorted(s["subject_key"].unique())])
    return "\n".join(L), R


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    if not args.report:
        run(load()).to_csv(RESULTS / "extra_predictions.csv", index=False)
    text, R = report(pd.read_csv(RESULTS / "extra_predictions.csv").fillna({"note": ""}))
    R.round(4).to_csv(RESULTS / "extra_results.csv", index=False)
    (RESULTS / "extra_summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
