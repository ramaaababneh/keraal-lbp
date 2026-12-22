"""
Step 6 - Baseline models for correct vs incorrect, leave-one-patient-out.

Usage:
    python src/train_baselines.py
    python src/train_baselines.py --report   only rewrite results and summary from the saved predictions

Reads skeletons_fixed.npz (Step 5) and results/features.csv (features.py). The feature models
run twice: on simple statistics of the whole recording ("whole") and on the features measured
per execution ("execution"). Writes into the results folder:

  baseline_results.csv         one row per model x features x exercise: the scores of
                               evaluate.scores() (balanced accuracy, precision, recall, F1,
                               macro-F1, ROC-AUC, counts) + 95% bootstrap CI of balanced
                               accuracy; plus the macro average over exercises
  baseline_predictions.csv     every test prediction (for later error analysis)
  feature_importance.csv       which execution features the random forest relies on
  baseline_summary.txt         the same results as readable tables

Protocol (fixed for the whole project):
  - test data  = patients (G1A), one patient per fold, 6 folds
  - training   = every included recording of the other 5 patients
  - one model per exercise
  - predictions from the 6 folds are pooled, then scored per exercise
"""
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import EXERCISES, LABEL_POLICY, PROCESSED, RESULTS, SEED

# BlazePose indices
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 0, 11, 12, 13, 14, 15, 16, 23, 24


# ------------------------------------------------------------------ features
def angle(a, b, c):
    """Angle at b (degrees) for arrays of shape (T, 3)."""
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def signals(s: np.ndarray) -> dict:
    """Clinically meaningful signals over time from one (T, 33, 3) skeleton (x right, y up, z depth)."""
    mid_sh, mid_hip = (s[:, L_SH] + s[:, R_SH]) / 2, (s[:, L_HIP] + s[:, R_HIP]) / 2
    trunk = mid_sh - mid_hip
    sh_vec, hip_vec = s[:, L_SH] - s[:, R_SH], s[:, L_HIP] - s[:, R_HIP]
    rot = np.unwrap(np.arctan2(sh_vec[:, 2], sh_vec[:, 0])) - np.unwrap(np.arctan2(hip_vec[:, 2], hip_vec[:, 0]))
    return {
        "elbow_angle_L": angle(s[:, L_SH], s[:, L_EL], s[:, L_WR]),        # CTK Error3 (elbows at 90 deg)
        "elbow_angle_R": angle(s[:, R_SH], s[:, R_EL], s[:, R_WR]),
        "shoulder_abd_L": angle(s[:, L_HIP], s[:, L_SH], s[:, L_EL]),      # arm raised (Error1 CTK/RTK)
        "shoulder_abd_R": angle(s[:, R_HIP], s[:, R_SH], s[:, R_EL]),
        "wrist_height_L": s[:, L_WR, 1],
        "wrist_height_R": s[:, R_WR, 1],
        "wrist_distance": np.linalg.norm(s[:, L_WR] - s[:, R_WR], axis=-1),
        "elbow_distance": np.linalg.norm(s[:, L_EL] - s[:, R_EL], axis=-1),  # arms opened (CTK Error2)
        "trunk_lean_side": np.degrees(np.arctan2(trunk[:, 0], trunk[:, 1])),  # flank stretch (ELK Error2)
        "trunk_lean_fwd": np.degrees(np.arctan2(trunk[:, 2], trunk[:, 1])),
        "shoulder_tilt": np.degrees(np.arctan2(sh_vec[:, 1], sh_vec[:, 0])),
        "torso_rotation": np.degrees(rot),                                   # RTK Error2
        "hip_height": mid_hip[:, 1],                                         # lifting off chair (Error3)
        "nose_height": s[:, NOSE, 1] - mid_sh[:, 1],
    }


def features(X: np.ndarray) -> pd.DataFrame:
    rows = []
    for s in X:
        f = {}
        for name, v in signals(s).items():
            p10, p90 = np.percentile(v, [10, 90])
            f.update({f"{name}__mean": v.mean(), f"{name}__std": v.std(), f"{name}__min": v.min(),
                      f"{name}__max": v.max(), f"{name}__range": v.max() - v.min(),
                      f"{name}__p10": p10, f"{name}__p90": p90})
        rows.append(f)
    return pd.DataFrame(rows)


def signal_stack(X: np.ndarray, step: int = 2) -> np.ndarray:
    """(N, T/step, n_signals) for DTW."""
    return np.stack([np.stack(list(signals(s).values()), axis=1)[::step] for s in X])


# ------------------------------------------------------------------ DTW nearest neighbour
def dtw_batch(q: np.ndarray, refs: np.ndarray, band: int = 10) -> np.ndarray:
    """DTW distance from one query (T, C) to every reference (N, T, C), Sakoe-Chiba band."""
    N, T, _ = refs.shape
    cost = np.linalg.norm(refs[:, None, :, :] - q[None, :, None, :], axis=-1)  # (N, T_query, T_ref)
    D = np.full((N, T + 1, T + 1), np.inf)
    D[:, 0, 0] = 0
    for i in range(1, T + 1):
        lo, hi = max(1, i - band), min(T, i + band)
        for j in range(lo, hi + 1):
            D[:, i, j] = cost[:, i - 1, j - 1] + np.minimum(np.minimum(D[:, i - 1, j - 1], D[:, i - 1, j]),
                                                            D[:, i, j - 1])
    return D[:, T, T] / (2 * T)


def dtw_scores(S_train, y_train, S_test):
    """Score = probability-like value of 'correct': nearest incorrect / (nearest correct + nearest incorrect)."""
    out = []
    for q in S_test:
        d = dtw_batch(q, S_train)
        dc, di = d[y_train == 1].min(), d[y_train == 0].min()
        out.append(di / (dc + di + 1e-9))
    return np.array(out)


# ------------------------------------------------------------------ evaluation
def metrics(y, score, pred, n_boot=1000):
    from evaluate import scores  # the one scoring function of the project (evaluate imports this file)
    out = {"n": len(y), "n_correct": int((y == 1).sum()), "n_incorrect": int((y == 0).sum())}
    if len(y) == 0:
        return out
    out |= scores(y, score, pred)
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            boots.append(balanced_accuracy_score(y[i], pred[i]))
    out["bal_acc_ci_low"], out["bal_acc_ci_high"] = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
    return out


def models():
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced",
                                                                     C=0.5, random_state=SEED)),
        "random_forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced",
                                                random_state=SEED, n_jobs=-1),
        "hist_gboost": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                                      class_weight="balanced", random_state=SEED),
    }


def main(proc: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(proc / "skeletons_fixed.npz", allow_pickle=True)
    X, y = d["X"], d["y"].astype(int)
    meta = pd.DataFrame({k: d[k] for k in ("fold", "group", "exercise", "subject_key")})
    meta.insert(0, "key", d["keys"])
    meta["fold"] = meta["fold"].astype(int)

    per_exec = pd.read_csv(out / "features.csv").set_index("key").loc[meta["key"]]
    per_exec = per_exec.drop(columns=["exercise", "subject_key", "fold", "include", "y", "split_ok"])
    sets = {"whole": features(X), "execution": per_exec.reset_index(drop=True)}
    S = signal_stack(X)

    preds, importances = [], []
    folds = sorted(meta["fold"].unique())
    for ex in EXERCISES:
        for k in folds:
            te = ((meta["fold"] == k) & (meta["exercise"] == ex)).values
            tr = ((meta["fold"] != k) & (meta["exercise"] == ex)).values
            if te.sum() == 0:
                continue
            y_tr = y[tr]

            def add(model, score, pred, feats="-"):
                for i, sc, p in zip(np.where(te)[0], score, pred):
                    preds.append({"exercise": ex, "fold": k, "model": model, "features": feats, "key": meta["key"].iat[i],
                                  "y_true": y[i], "score": sc, "y_pred": int(p)})

            maj = np.full(te.sum(), np.bincount(y_tr, minlength=2).argmax())
            add("majority", maj.astype(float), maj)
            if len(np.unique(y_tr)) < 2:
                print(f"  skip {ex}/fold{k}: training data has one class only")
                continue
            for (feats, F), (name, m) in product(sets.items(), models().items()):
                F = F.loc[:, F[tr].notna().all()]          # columns that exist for this exercise
                m.fit(F[tr], y_tr)
                p = m.predict_proba(F[te])[:, 1]
                add(name, p, p >= 0.5, feats)
                if name == "random_forest" and feats == "execution":
                    importances.append(pd.Series(m.feature_importances_, index=F.columns, name=f"{ex}_{k}"))

            flat = S[tr].reshape(-1, S.shape[-1])
            mean, std = flat.mean(axis=0), flat.std(axis=0) + 1e-8
            sc = dtw_scores((S[tr] - mean) / std, y_tr, (S[te] - mean) / std)
            add("dtw_1nn", sc, sc >= 0.5)
        print(f"done: {ex}")

    P = pd.DataFrame(preds)
    P.to_csv(out / "baseline_predictions.csv", index=False)
    imp = pd.concat(importances, axis=1)
    fi = pd.DataFrame({ex: imp[[c for c in imp.columns if c.startswith(ex)]].mean(axis=1) for ex in EXERCISES})
    fi.to_csv(out / "feature_importance.csv")
    write_results(P, fi, out, len(folds))


def write_results(P: pd.DataFrame, fi: pd.DataFrame, out: Path, n_folds: int) -> None:
    from evaluate import COUNTS, RATES
    rows = []
    for (model, feats), g in P.groupby(["model", "features"]):
        per_ex = [{"model": model, "features": feats, "exercise": ex,
                   **metrics(gg["y_true"].values, gg["score"].values, gg["y_pred"].values)}
                  for ex, gg in g.groupby("exercise")]
        macro = {c: np.mean([r[c] for r in per_ex]) for c in RATES}
        macro |= {c: sum(r[c] for r in per_ex) for c in COUNTS}
        rows += per_ex + [{"model": model, "features": feats, "exercise": "MACRO", "n": len(g),
                           "n_correct": int((g["y_true"] == 1).sum()),
                           "n_incorrect": int((g["y_true"] == 0).sum()), **macro}]
    R = pd.DataFrame(rows)
    R.to_csv(out / "baseline_results.csv", index=False)

    # ------------------------------------------------ readable summary
    L = ["Patients only (G1A), leave-one-patient-out: each fold trains on the other 5 patients.",
         f"Label policy: {LABEL_POLICY}. Predictions pooled over the {n_folds} folds, scored per exercise.",
         "bal_acc = balanced accuracy (0.5 = chance). CI = 95% bootstrap over recordings",
         "(too narrow: recordings of one patient are correlated; patient-level CI comes in Phase 3).",
         "MACRO = plain mean of the three exercises.",
         "P / R / F1 = precision, recall and F1 with incorrect as positive (catching incorrect exercises).",
         "", "=== 1. All models ==="]
    for ex in EXERCISES + ["MACRO"]:
        tt = R[R["exercise"] == ex]
        n = tt.iloc[0]
        L.append(f"-- {ex}  (n={n.n}: {n.n_correct} correct / {n.n_incorrect} incorrect)")
        for r in tt.sort_values(["model", "features"]).itertuples():
            ci = "" if pd.isna(r.bal_acc_ci_low) else f" [{r.bal_acc_ci_low:.2f}-{r.bal_acc_ci_high:.2f}]"
            L.append(f"   {r.model:14} {r.features:10} {r.bal_acc:.2f}{ci}  F1 {r.f1_macro:.2f}  AUC {r.auc:.2f}"
                     f"  P {r.precision_incorrect:.2f}  R {r.recall_incorrect:.2f}  F1(incorrect) {r.f1_incorrect:.2f}")
    L += ["", "=== 2. Top 8 features per exercise (random forest) ==="]
    for ex in fi.columns:
        top = fi[ex].dropna().sort_values(ascending=False).head(8)
        L.append(f"-- {ex}: " + ", ".join(f"{k} ({v:.3f})" for k, v in top.items()))
    summary = "\n".join(L)
    (out / "baseline_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    if "--report" in sys.argv:
        write_results(pd.read_csv(RESULTS / "baseline_predictions.csv"),
                      pd.read_csv(RESULTS / "feature_importance.csv", index_col=0), RESULTS,
                      pd.read_csv(RESULTS / "baseline_predictions.csv")["fold"].nunique())
    else:
        main(PROCESSED, RESULTS)
