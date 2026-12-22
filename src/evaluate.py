"""
Phase 3 - Honest comparison of models for correct vs incorrect, tested on unseen patients.

Usage:
    python src/evaluate.py             all label rules (a few minutes)
    python src/evaluate.py --quick     main label rule only
    python src/evaluate.py --report    only rewrite the summary from the saved predictions

Reads splits.csv, skeletons_raw.npz (Step 5) and results/features.csv (features.py).
Writes into the results folder:

  evaluation_predictions.csv   every test prediction, also for the disputed recordings
  evaluation_results.csv       scores per label rule x model x exercise, and the macro average
  evaluation_patients.csv      accuracy per test patient
  evaluation_summary.md        the readable report

Protocol
  - outer loop: leave one patient out, 6 folds. The test patient is used for nothing else.
  - inner loop: leave one patient out among the 5 training patients. It chooses the settings
    (highest AUC of the pooled inner predictions) and then the decision threshold (highest
    balanced accuracy of the same predictions).
  - "selected" is the whole procedure including the choice of model: per fold and exercise it
    uses the feature model with the best inner AUC (dtw_1nn is only a comparison). No model
    is picked by looking at test results. The final model (config.FINAL_MODEL) is made this
    way, so this is its score. A single model's row is somewhat optimistic if it is quoted
    because it came out best.
  - If the inner loop cannot be scored (only one training patient has incorrect recordings),
    the first setting and threshold 0.5 are used; the report counts these cases.
  - scores are calculated per exercise over the pooled 6 test folds, then averaged over the
    three exercises (MACRO).
  - confidence intervals: patients are drawn with replacement (2000 times), because recordings
    of one patient are alike.
"""
import argparse
import warnings
from functools import partial

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import EXERCISES, LABEL_POLICY, PROCESSED, RESULTS, SEED
from config import FINAL_MODEL as _FINAL

# this script tests group1A-only models; with healthy groups (selected+extra) see extra_data.py
FINAL_MODEL = "selected" if _FINAL == "selected+extra" else _FINAL
from features import clinical_columns
from preprocess_skeletons import resample
from train_baselines import dtw_batch, signals

N_BOOT = 2000
POLICIES = {"consensus": "y_consensus", "strict": "y_strict", "A": "y_A"}
POLICY_NAMES = {"consensus": "both physicians agree", "strict": "incorrect if either says so",
                "A": "physician A alone"}
META = ["key", "exercise", "subject_key", "fold", "include", "y", "split_ok"]


# ------------------------------------------------------------------ models
class ClinicalRule:
    """One measurement and one limit. The direction is fixed by the written error definition;
    which measurement and the limit are learned from the training recordings."""

    def __init__(self, better: dict):
        self.better = better

    def fit(self, X: pd.DataFrame, y):
        auc = {c: roc_auc_score(y, d * X[c]) for c, d in self.better.items()}
        self.column = max(auc, key=auc.get)
        self.sign = self.better[self.column]
        v = self.sign * X[self.column].values
        self.limit, self.scale = best_threshold(y, v), v.std() + 1e-9
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """0.5 = at the limit; higher = more like a correct movement."""
        z = (self.sign * X[self.column].values - self.limit) / self.scale
        return 1 / (1 + np.exp(-z))


class Sklearn:
    def __init__(self, make):
        self.model = make()

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def score(self, X) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


class NearestDTW:
    """Distance to the nearest incorrect vs nearest correct training recording. X holds row
    numbers into a ready-made distance matrix (its scaling is fixed, not learned)."""

    def __init__(self, D):
        self.D = D

    def fit(self, X, y):
        self.ids, self.y = X["id"].values, np.asarray(y)
        return self

    def score(self, X):
        d = self.D[np.ix_(X["id"].values, self.ids)]
        dc, di = d[:, self.y == 1].min(1), d[:, self.y == 0].min(1)
        return di / (dc + di + 1e-9)


def logreg(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000,
                                                              random_state=SEED))


def svm(C):
    return make_pipeline(StandardScaler(), SVC(C=C, class_weight="balanced", probability=True, random_state=SEED))


def forest(leaf):
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=leaf, class_weight="balanced",
                                  random_state=SEED, n_jobs=-1)


def boosting(leaf):
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=leaf,
                                          class_weight="balanced", random_state=SEED)


def candidates(exercise: str, D) -> dict:
    """model name -> (which columns, list of settings); simplest model first."""
    better = clinical_columns(exercise)

    def grid(make, values):
        return [partial(Sklearn, partial(make, v)) for v in values]

    return {
        "clinical_rule": ("clinical", [partial(ClinicalRule, better)]),
        "clinical_logreg": ("clinical", grid(logreg, [.1, .01, 1])),
        "logreg": ("all", grid(logreg, [.1, .01, 1])),
        "svm": ("all", grid(svm, [1, .3, 3])),
        "random_forest": ("all", grid(forest, [2, 5])),
        "boosting": ("all", grid(boosting, [5, 10])),
        "dtw_1nn": ("dtw", [partial(NearestDTW, D)]),
    }


# ------------------------------------------------------------------ choosing on training data
def best_threshold(y, score) -> float:
    """Middle of the thresholds with the highest balanced accuracy ("correct" = score >= it)."""
    y, score = np.asarray(y), np.asarray(score)
    u = np.unique(score)
    if len(u) < 2:
        return 0.5
    cuts = (u[1:] + u[:-1]) / 2
    ba = np.array([((score[y == 1] >= c).mean() + (score[y == 0] < c).mean()) / 2 for c in cuts])
    best = np.flatnonzero(ba >= ba.max() - 1e-12)
    return float(cuts[best[len(best) // 2]])


def inner_scores(make, X, y, patients) -> np.ndarray:
    """Score of every training recording from a model that did not see its patient."""
    out = np.full(len(y), np.nan)
    for p in np.unique(patients):
        te = patients == p
        if len(np.unique(y[~te])) == 2:
            out[te] = make().fit(X[~te], y[~te]).score(X[te])
    return out


def choose(settings, X, y, patients) -> tuple:
    """(best setting, threshold, inner AUC) using the training patients only."""
    best = (settings[0], 0.5, np.nan)
    for make in settings:
        s = inner_scores(make, X, y, patients)
        ok = ~np.isnan(s)
        if len(np.unique(y[ok])) < 2:
            continue
        auc = roc_auc_score(y[ok], s[ok])
        if np.isnan(best[2]) or auc > best[2] + 1e-9:
            best = (make, best_threshold(y[ok], s[ok]), auc)
    return best


def fit_models(models: dict, sets: dict, y, patients, train, names=None) -> dict:
    """Fit every candidate on the rows `train`: name -> (fitted model, threshold, inner AUC, columns)."""
    out = {}
    for name in names or models:
        cols, settings = models[name]
        X = sets[cols]
        make, thr, auc = choose(settings, X[train], y, patients)
        # the rule has its own limit, learned from all its training recordings
        out[name] = (make().fit(X[train], y), 0.5 if name == "clinical_rule" else thr, auc, cols)
    return out


def pick_model(fitted: dict) -> str:
    """Best inner AUC; the simplest model if the inner loop could not be scored."""
    scored = {n: f[2] for n, f in fitted.items() if n != "dtw_1nn" and not np.isnan(f[2])}
    return max(scored, key=scored.get) if scored else "clinical_rule"


# ------------------------------------------------------------------ scoring
def scores(y, score, pred) -> dict:
    """Every model's test scores. Positive = incorrect (0): the system's job is to catch incorrect exercises.
    recall_incorrect    of the incorrect recordings, the share called incorrect ("caught")
    precision_incorrect of the recordings called incorrect, the share that really are
    f1_incorrect        combines the two; the same three for correct; f1_macro = mean of both F1
    bal_acc             mean of recall_incorrect and recall_correct (0.50 = guessing): the headline figure
    caught / missed / false_alarms / correct_passed: the counts behind them."""
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    two = len(np.unique(y)) == 2
    kw = {"zero_division": 0}
    out = {"bal_acc": balanced_accuracy_score(y, pred) if two else np.nan,
           "f1_macro": f1_score(y, pred, average="macro", **kw) if two else np.nan,
           "auc": roc_auc_score(y, score) if two else np.nan,
           "accuracy": accuracy_score(y, pred)}
    for name, label in (("incorrect", 0), ("correct", 1)):
        out[f"precision_{name}"] = precision_score(y, pred, pos_label=label, **kw) if two else np.nan
        out[f"recall_{name}"] = recall_score(y, pred, pos_label=label, **kw) if two else np.nan
        out[f"f1_{name}"] = f1_score(y, pred, pos_label=label, **kw) if two else np.nan
    out |= {"caught": int(((y == 0) & (pred == 0)).sum()), "missed": int(((y == 0) & (pred == 1)).sum()),
            "false_alarms": int(((y == 1) & (pred == 0)).sum()),
            "correct_passed": int(((y == 1) & (pred == 1)).sum())}
    return out


RATES = ["bal_acc", "f1_macro", "auc", "accuracy", "precision_incorrect", "recall_incorrect", "f1_incorrect",
         "precision_correct", "recall_correct", "f1_correct"]
COUNTS = ["caught", "missed", "false_alarms", "correct_passed"]


def metrics_table(R: pd.DataFrame, models: list, policy: str = LABEL_POLICY) -> list[str]:
    """Summary section: precision, recall and F1 of each model, per exercise and averaged."""
    R = R[R["policy"] == policy].set_index(["model", "exercise"])
    f = lambda v: f"{v:.2f}"  # noqa: E731
    L = ["## Precision, recall and F1", "",
         "Positive = incorrect. Recall = share of the incorrect recordings caught; precision = share of the "
         "recordings called incorrect that really are; F1 combines the two. Balanced accuracy = mean of the share "
         "of incorrect caught and the share of correct passed (0.50 = guessing). Average = mean of the three "
         "exercises.", ""]
    rows = []
    for m in models:
        for ex in EXERCISES + ["MACRO"]:
            if (m, ex) not in R.index:
                continue
            r = R.loc[(m, ex)]
            counts = "" if ex == "MACRO" else f"{r.caught:.0f} of {r.n_incorrect:.0f}"
            rows.append([m, "average" if ex == "MACRO" else ex, f(r.bal_acc), f(r.precision_incorrect),
                         f(r.recall_incorrect), f(r.f1_incorrect), f(r.f1_macro), counts,
                         "" if ex == "MACRO" else f"{r.false_alarms:.0f}"])
    return L + table(["model", "exercise", "balanced accuracy", "precision", "recall", "F1", "F1 macro",
                      "incorrect caught", "correct called incorrect"], rows)


def same_patient_pairs(g: pd.DataFrame, n_shuffles: int = 2000) -> dict:
    """Of all pairs of one correct and one incorrect recording of the SAME patient, the share in which the
    correct one scores higher (0.5 = guessing). p: how often shuffling the labels inside each patient does
    as well. Patients with one kind of recording say nothing here."""
    groups = [(q["y_true"].values, q["score"].values) for _, q in g.groupby("subject_key")
              if q["y_true"].nunique() == 2]
    if not groups:
        return {"pairs": 0, "patients": 0, "share": np.nan, "p": np.nan}

    def share(labels):
        n = k = 0
        for y, (_, s) in zip(labels, groups):
            a, b = s[y == 1][:, None], s[y == 0]
            n, k = n + a.size * b.size, k + (a > b).sum() + .5 * (a == b).sum()
        return k / n, n

    rng = np.random.default_rng(SEED)
    real, n = share([y for y, _ in groups])
    hits = sum(share([rng.permutation(y) for y, _ in groups])[0] >= real - 1e-12 for _ in range(n_shuffles))
    return {"pairs": n, "patients": len(groups), "share": real, "p": (hits + 1) / (n_shuffles + 1)}


def patient_bootstrap(g: pd.DataFrame) -> dict:
    """95% interval of balanced accuracy per exercise and of their mean, drawing whole patients."""
    rng = np.random.default_rng(SEED)
    pats = np.sort(g["subject_key"].unique())
    cells = {}
    for (ex, p), d in g.groupby(["exercise", "subject_key"]):
        y, ok = d["y_true"].values, (d["y_pred"] == d["y_true"]).values
        cells[ex, p] = [(y == 1).sum(), ok[y == 1].sum(), (y == 0).sum(), ok[y == 0].sum()]
    draws = {ex: [] for ex in EXERCISES}
    for _ in range(N_BOOT):
        pick = rng.choice(pats, len(pats))
        for ex in EXERCISES:
            n1, k1, n0, k0 = np.sum([cells.get((ex, p), [0] * 4) for p in pick], axis=0)
            draws[ex].append((k1 / n1 + k0 / n0) / 2 if n1 and n0 else np.nan)
    M = pd.DataFrame(draws)
    M["MACRO"] = M[EXERCISES].mean(axis=1, skipna=False)
    return {c: np.nanpercentile(M[c], [2.5, 97.5]) for c in M}


def summarise(P: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, pats = [], []
    for (policy, model), g in P[P["role"] == "test"].groupby(["policy", "model"], sort=False):
        ci = patient_bootstrap(g)
        per = []
        for ex in EXERCISES:
            d = g[g["exercise"] == ex]
            acc = d.assign(ok=d["y_pred"] == d["y_true"]).groupby("subject_key")["ok"].mean()
            pats += [{"policy": policy, "model": model, "exercise": ex, "subject_key": p, "accuracy": a,
                      "n_correct": int((d.loc[d["subject_key"] == p, "y_true"] == 1).sum()),
                      "n_incorrect": int((d.loc[d["subject_key"] == p, "y_true"] == 0).sum())}
                     for p, a in acc.items()]
            per.append({"policy": policy, "model": model, "exercise": ex, "n": len(d),
                        "n_correct": int((d["y_true"] == 1).sum()), "n_incorrect": int((d["y_true"] == 0).sum()),
                        **scores(d["y_true"], d["score"], d["y_pred"]),
                        "fold_acc_mean": acc.mean(), "fold_acc_sd": acc.std()})
        macro = {c: np.mean([r[c] for r in per]) for c in RATES + ["fold_acc_mean"]}
        macro |= {c: sum(r[c] for r in per) for c in COUNTS}
        f = pd.DataFrame(pats)
        f = f[(f["policy"] == policy) & (f["model"] == model)].groupby("subject_key")["accuracy"].mean()
        per.append({"policy": policy, "model": model, "exercise": "MACRO", "n": len(g), **macro,
                    "fold_acc_sd": f.std()})
        for r in per:
            r["ci_low"], r["ci_high"] = ci[r["exercise"]]
        rows += per
    return pd.DataFrame(rows), pd.DataFrame(pats)


# ------------------------------------------------------------------ run
def dtw_matrix(keys, raw) -> np.ndarray:
    """Distances between all recordings. Angles / 30 degrees, lengths / 0.3 torso lengths."""
    S = []
    for k in keys:
        sig = signals(resample(raw[k]))
        S.append(np.stack([v / (30 if any(w in n for w in ("angle", "abd", "lean", "tilt", "rotation")) else .3)
                           for n, v in sig.items()], axis=1)[::2])
    S = np.stack(S)
    return np.stack([dtw_batch(q, S) for q in S])


def run_policy(policy: str, data: dict) -> list[dict]:
    rows = []
    for ex in EXERCISES:
        d, sets, models = data[ex]
        y_all = d[POLICIES[policy]].values
        usable = d["task"].values & ~np.isnan(y_all)
        patients = d["subject_key"].values
        for p in np.unique(patients):
            tr, test = usable & (patients != p), patients == p
            y = y_all[tr].astype(int)
            out = {}
            maj = float(np.bincount(y, minlength=2).argmax())
            out["majority"] = (np.full(test.sum(), maj), 0.5, np.nan, "")
            fitted = fit_models(models, sets, y, patients[tr], tr)
            for name, (m, thr, auc, cols) in fitted.items():
                out[name] = (m.score(sets[cols][test]), thr, auc, getattr(m, "column", ""))
            pick = pick_model(fitted)
            out["selected"] = (*out[pick][:3], pick)
            for name, (s, thr, auc, note) in out.items():
                for r, sc in zip(d[test].itertuples(), s):
                    yt = getattr(r, POLICIES[policy])
                    rated = r.task and not np.isnan(yt)
                    role = "test" if rated else "disputed" if r.task and r.disputed else ""
                    if role:
                        rows.append({"policy": policy, "model": name, "exercise": ex, "key": r.key,
                                     "subject_key": p, "fold": r.fold, "role": role,
                                     "y_true": yt if rated else np.nan, "eval_A": r.eval_A, "eval_B": r.eval_B,
                                     "score": sc, "threshold": thr, "y_pred": int(sc >= thr),
                                     "inner_auc": auc, "note": note})
        print(f"  {policy}: {ex} done", flush=True)
    return rows


def load() -> dict:
    sp = pd.read_csv(PROCESSED / "splits.csv")
    raw = np.load(PROCESSED / "skeletons_raw.npz")
    F = pd.read_csv(RESULTS / "features.csv").set_index("key")
    sp = sp[sp["key"].isin(F.index)]
    both = sp[["eval_A", "eval_B"]]
    sp["task"] = ~both.isin(["Incomplete", "Motionless"]).any(axis=1)
    sp["disputed"] = sp["y_consensus"].isna()
    data = {}
    for ex in EXERCISES:
        d = sp[sp["exercise"] == ex].reset_index(drop=True)
        X = F.loc[d["key"]].drop(columns=[c for c in META if c in F]).dropna(axis=1, how="all")
        X = X.reset_index(drop=True)
        D = dtw_matrix(d["key"], raw)
        sets = {"all": X, "clinical": X[list(clinical_columns(ex))], "dtw": pd.DataFrame({"id": np.arange(len(d))})}
        data[ex] = (d, sets, candidates(ex, D))
    return data


def table(head: list, rows: list) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + \
           ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def report(P: pd.DataFrame, R: pd.DataFrame, T: pd.DataFrame) -> str:
    main = R[R["policy"] == LABEL_POLICY]
    order = ["majority", "clinical_rule", "clinical_logreg", "logreg", "svm", "random_forest", "boosting",
             "dtw_1nn", "selected"]
    L = ["# Correct or incorrect: model comparison on unseen patients", "",
         f"Main label rule: {LABEL_POLICY} ({POLICY_NAMES[LABEL_POLICY]}). Leave-one-patient-out, 6 patients. "
         "Balanced accuracy: 0.50 is guessing, 1.00 is perfect. Brackets: 95% interval from drawing patients "
         "with replacement; with 6 patients it is rough.", "",
         f"**Final model: `{FINAL_MODEL}`.** With `selected`, the model type is chosen automatically inside the "
         "training patients, per exercise, and the saved model is made the same way. Quote this row. Single models "
         "can score higher, but choosing one for that reason would be choosing on the test patients.", "",
         "## Balanced accuracy per exercise", ""]
    cell = lambda r: f"{r.bal_acc:.2f} [{r.ci_low:.2f}-{r.ci_high:.2f}]"  # noqa: E731
    get = lambda R, m, ex: next(R[(R["model"] == m) & (R["exercise"] == ex)].itertuples())  # noqa: E731
    n = {ex: get(main, "majority", ex) for ex in EXERCISES}
    L += table(["model"] + [f"{ex} ({n[ex].n_correct:.0f} correct, {n[ex].n_incorrect:.0f} incorrect)"
                            for ex in EXERCISES] + ["macro average"],
               [[m] + [cell(get(main, m, ex)) for ex in EXERCISES + ["MACRO"]] for m in order])
    L += ["## AUC and macro-F1", ""]
    L += table(["model"] + [f"{ex} {s}" for ex in EXERCISES + ["macro"] for s in ("AUC", "F1")],
               [[m] + [f"{getattr(get(main, m, ex), s):.2f}" for ex in EXERCISES + ["MACRO"]
                       for s in ("auc", "f1_macro")] for m in order])
    L += [f"## Accuracy per test patient ({FINAL_MODEL})", "",
          "Correct / incorrect recordings in brackets. Most patients have only one kind per exercise, so a "
          "model can score well or badly on a whole patient at once.", ""]
    t = T[(T["policy"] == LABEL_POLICY) & (T["model"] == FINAL_MODEL)]
    rows = []
    for p in sorted(t["subject_key"].unique()):
        row = [p]
        for ex in EXERCISES:
            c = t[(t["subject_key"] == p) & (t["exercise"] == ex)]
            row.append(f"{c['accuracy'].iat[0]:.2f} ({c['n_correct'].iat[0]}/{c['n_incorrect'].iat[0]})"
                       if len(c) else "-")
        rows.append(row)
    ms = [f"{r.fold_acc_mean:.2f} ± {r.fold_acc_sd:.2f}" for r in (get(main, FINAL_MODEL, ex) for ex in EXERCISES)]
    L += table(["patient"] + EXERCISES, rows + [["mean ± SD over patients"] + ms])

    q = P[(P["policy"] == LABEL_POLICY) & (P["role"] == "test")]
    L += [f"## Good against bad from the same patient ({FINAL_MODEL})", "",
          "The scores above can be high just because patients differ. Here only pairs of one correct and one "
          "incorrect recording of the same patient count: how often does the correct one score higher? "
          "0.50 is guessing; p is the chance of doing as well with shuffled labels.", ""]
    rows = []
    for ex in EXERCISES:
        w = same_patient_pairs(q[(q["model"] == FINAL_MODEL) & (q["exercise"] == ex)])
        rows.append([ex, w["pairs"], w["patients"], f"{w['share']:.2f}", ("below 0.001" if w['p'] < .001 else f"{w['p']:.3f}") if w["pairs"] >= 10 else
                     "too few pairs"])
    L += table(["exercise", "pairs", "patients", "correct one scores higher", "p"], rows)
    L += ["## Which model and measurement were chosen per fold", ""]
    a = q[q["model"] == "selected"].drop_duplicates(["exercise", "subject_key"])
    b = q[q["model"] == "clinical_rule"].drop_duplicates(["exercise", "subject_key"])
    rows = []
    for ex in EXERCISES:
        rows += [[ex, "selected model", ", ".join(f"{k} x{v}" for k, v in
                                                  a[a["exercise"] == ex]["note"].value_counts().items())],
                 [ex, "clinical rule uses", ", ".join(f"{k} x{v}" for k, v in
                                                      b[b["exercise"] == ex]["note"].value_counts().items())]]
    L += table(["exercise", "", "folds"], rows)
    none = a[a["inner_auc"].isna()]
    if len(none):
        L += [f"Folds where the inner loop could not be scored (default settings used): "
              f"{', '.join(none['exercise'] + ' ' + none['subject_key'])}.", ""]

    if R["policy"].nunique() > 1:
        L += ["## Other label rules (balanced accuracy)", ""]
        rows = []
        for pol in POLICIES:
            r = R[R["policy"] == pol]
            rows += [[f"{pol} ({POLICY_NAMES[pol]})", f"{get(r, 'majority', 'MACRO').n:.0f}", m]
                     + [cell(get(r, m, ex)) for ex in EXERCISES + ["MACRO"]] for m in dict.fromkeys((FINAL_MODEL, "selected"))]
        L += table(["label rule", "recordings", "model"] + EXERCISES + ["macro average"], rows)

    L += ["## Recordings the physicians disagree on", "",
          "Not used for training. Share the model calls incorrect, next to the recordings both physicians agree on.",
          ""]
    s = P[(P["policy"] == "consensus") & (P["model"] == FINAL_MODEL)].copy()
    if len(s):
        s["kind"] = np.select([s["role"] == "disputed", s["y_true"] == 1], ["disputed", "both correct"],
                              "both incorrect")
        rows = []
        for ex in EXERCISES:
            g = s[s["exercise"] == ex]
            rows.append([ex] + [f"{(1 - x['y_pred']).mean():.0%} of {len(x)}" if len(x) else "-" for x in
                                (g[g["kind"] == k] for k in ("both correct", "disputed", "both incorrect"))])
        L += table(["exercise", "both say correct", "disputed", "both say incorrect"], rows)
        d = s[s["role"] == "disputed"]
        sayA, sayB = (d["eval_A"] == "Correct").astype(int), (d["eval_B"] == "Correct").astype(int)
        L += [f"On the {len(d)} disputed recordings the model sides with physician A in "
              f"{(d['y_pred'] == sayA).mean():.0%} and with physician B in {(d['y_pred'] == sayB).mean():.0%}.", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare models on unseen patients.")
    ap.add_argument("--quick", action="store_true", help="main label rule only")
    ap.add_argument("--report", action="store_true", help="only rewrite the summary from the saved predictions")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    if args.report:
        P = pd.read_csv(RESULTS / "evaluation_predictions.csv").fillna({"note": ""})
    else:
        data, rows = load(), []
        for policy in ([LABEL_POLICY] if args.quick else POLICIES):
            rows += run_policy(policy, data)
        P = pd.DataFrame(rows)
    R, T = summarise(P)
    P.to_csv(RESULTS / "evaluation_predictions.csv", index=False)
    R.round(4).to_csv(RESULTS / "evaluation_results.csv", index=False)
    T.round(4).to_csv(RESULTS / "evaluation_patients.csv", index=False)
    text = report(P, R, T) + "\n\n" + "\n".join(
        metrics_table(R, [m for m in P["model"].unique() if m != "selected"] + ["selected"]))
    (RESULTS / "evaluation_summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
