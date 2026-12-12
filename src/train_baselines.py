"""
Step 6 - Baseline models for correct vs incorrect, leave-one-patient-out.

Usage:
    python train_baselines.py "data/processed" "results"

Reads skeletons_fixed.npz (Step 5). Writes into the results folder:

  features.csv                 hand-made features per recording (reusable)
  baseline_results.csv         one row per training-set variant x model x exercise:
                               balanced accuracy (+95% bootstrap CI), macro-F1, ROC-AUC
  baseline_predictions.csv     every test prediction (for later error analysis)
  feature_importance.csv       which features the random forest relies on, per exercise
  baseline_summary.txt         the same results as readable tables

Protocol (fixed for the whole project):
  - test data  = patients (G1A), one patient per fold, 6 folds
  - training   = every included recording NOT from the test patient, filtered by variant:
        all            other patients + healthy (G2A) + simulated errors (G3)
        patients_only  other patients
        healthy_only   G2A + G3 (no patient data at all)
        g3_only        G3
  - one model per exercise
  - predictions from the 6 folds are pooled, then scored per exercise
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0
VARIANTS = {
    "all": {"G1A", "G2A", "G3"},
    "patients_only": {"G1A"},
    "healthy_only": {"G2A", "G3"},
    "g3_only": {"G3"},
}
EXERCISES = ["CTK", "ELK", "RTK"]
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
    out = {"n": len(y), "n_correct": int((y == 1).sum()), "n_incorrect": int((y == 0).sum())}
    if len(y) == 0:
        return out
    out["bal_acc"] = balanced_accuracy_score(y, pred)
    out["f1_macro"] = f1_score(y, pred, average="macro", zero_division=0)
    two = len(np.unique(y)) == 2
    out["auc"] = roc_auc_score(y, score) if two else np.nan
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

    F = features(X)
    pd.concat([meta, pd.Series(y, name="y"), F], axis=1).to_csv(out / "features.csv", index=False)
    S = signal_stack(X)

    preds, importances = [], []
    folds = sorted(f for f in meta["fold"].unique() if f > 0)
    for variant, groups in VARIANTS.items():
        for ex in EXERCISES:
            for k in folds:
                te = (meta["fold"] == k) & (meta["exercise"] == ex)
                tr = (meta["fold"] != k) & (meta["exercise"] == ex) & meta["group"].isin(groups)
                if te.sum() == 0:
                    continue
                y_tr = y[tr]
                base = {"variant": variant, "exercise": ex, "fold": k}
                # majority-class baseline
                maj = int(np.bincount(y_tr, minlength=2).argmax()) if len(y_tr) else 1
                for i in np.where(te)[0]:
                    preds.append({**base, "model": "majority", "key": meta["key"].iat[i], "y_true": y[i],
                                  "score": float(maj), "y_pred": maj})
                if len(np.unique(y_tr)) < 2:
                    print(f"  skip {variant}/{ex}/fold{k}: training data has one class only")
                    continue
                for name, m in models().items():
                    m.fit(F[tr], y_tr)
                    p = m.predict_proba(F[te])[:, 1]

                    for i, sc in zip(np.where(te)[0], p):
                        preds.append({**base, "model": name, "key": meta["key"].iat[i], "y_true": y[i],
                                      "score": sc, "y_pred": int(sc >= 0.5)})

                    if name == "random_forest" and variant == "all":
                        importances.append(
                            pd.Series(m.feature_importances_, index=F.columns, name=f"{ex}_{k}")
                        )

                if variant == "all":
                    mean = S[tr].reshape(-1, S.shape[-1]).mean(axis=0)
                    std = S[tr].reshape(-1, S.shape[-1]).std(axis=0) + 1e-8

                    S_train = (S[tr] - mean) / std
                    S_test = (S[te] - mean) / std

                    sc = dtw_scores(S_train, y_tr, S_test)

                    for i, s_ in zip(np.where(te)[0], sc):
                        preds.append({**base, "model": "dtw_1nn", "key": meta["key"].iat[i], "y_true": y[i],
                                      "score": s_, "y_pred": int(s_ >= 0.5)})
        print(f"done: {variant}")

    P = pd.DataFrame(preds)
    P.to_csv(out / "baseline_predictions.csv", index=False)

    rows = []
    for (variant, model), g in P.groupby(["variant", "model"]):
        for ex, gg in list(g.groupby("exercise")) + [("ALL", g)]:
            rows.append({"variant": variant, "model": model, "exercise": ex,
                         **metrics(gg["y_true"].values, gg["score"].values, gg["y_pred"].values)})
    R = pd.DataFrame(rows)
    R.to_csv(out / "baseline_results.csv", index=False)

    if importances:
        imp = pd.concat(importances, axis=1)
        fi = pd.DataFrame({ex: imp[[c for c in imp.columns if c.startswith(ex)]].mean(axis=1) for ex in EXERCISES
                           if any(c.startswith(ex) for c in imp.columns)})
        fi.to_csv(out / "feature_importance.csv")

    # ------------------------------------------------ readable summary
    L = ["Test set: patients (G1A), leave-one-patient-out, predictions pooled over 6 folds.",
         "bal_acc = balanced accuracy (0.5 = chance). CI = 95% bootstrap interval.", ""]
    def fmt(r: dict) -> str:
        if pd.isna(r.get("bal_acc")):
            return "n/a"
        return (f"{r['bal_acc']:.2f} [{r['bal_acc_ci_low']:.2f}-{r['bal_acc_ci_high']:.2f}]  "
                f"F1 {r['f1_macro']:.2f}  AUC {r['auc']:.2f}")
    L += ["=== 1. All models, training variant 'all' ==="]
    t = R[R.variant == "all"]
    for ex in EXERCISES + ["ALL"]:
        tt = t[t.exercise == ex]
        if len(tt):
            n = tt.iloc[0]
            L.append(f"-- {ex}  (n={n.n}: {n.n_correct} correct / {n.n_incorrect} incorrect)")
            for r in tt.sort_values("model").itertuples():
                L.append(f"   {r.model:14} " + fmt(r._asdict()))
    L += ["", "=== 2. Training-data variants, random forest ==="]
    t = R[R.model == "random_forest"]
    for ex in EXERCISES + ["ALL"]:
        L.append(f"-- {ex}")
        for v in VARIANTS:
            tt = t[(t.exercise == ex) & (t.variant == v)]
            if len(tt):
                L.append(f"   {v:14} " + fmt(tt.iloc[0].to_dict()))
    if importances:
        L += ["", "=== 3. Top 8 features per exercise (random forest, variant 'all') ==="]
        for ex in fi.columns:
            top = fi[ex].sort_values(ascending=False).head(8)
            L.append(f"-- {ex}: " + ", ".join(f"{k} ({v:.3f})" for k, v in top.items()))
    summary = "\n".join(L)
    (out / "baseline_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit('Usage: python train_baselines.py "data/processed" "results"')
    main(Path(sys.argv[1]), Path(sys.argv[2]))
