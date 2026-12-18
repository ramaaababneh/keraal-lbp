"""
Phase 7 - Train and save the models the demo uses.

Usage:
    python src/final_model.py

Reads splits.csv, labels.csv, skeletons_raw.npz and results/features.csv. Writes into models/:

  keraal_final.joblib         trained on all six patients
  without_<patient>.joblib    the same, without one patient; use this to try the demo on a
                              recording of that patient, so the model has never seen them

Each file holds, per exercise: the model chosen by config.FINAL_MODEL with the setting and
threshold found by the inner loop of evaluate.py, and the error rules of feedback.py. With
FINAL_MODEL = "selected" the model type is chosen by the same inner loop, training patients only.
With "selected+extra" every type may also be trained with the healthy groups (extra_data.fold), and the
inner loop chooses among both versions: the saved models are exactly the ones tested in extra_data.py.
"""
import warnings

import joblib
import numpy as np

from config import EXERCISES, FINAL_MODEL, LABEL_POLICY, MODELS, POSE_MODEL_SHA256
from evaluate import POLICIES, candidates, fit_models, pick_model
from evaluate import load as load_evaluation
from feedback import Rules
from feedback import load as load_feedback
import extra_data


def train(data: dict, labels, leave_out: str = "") -> dict:
    out = {"label_rule": LABEL_POLICY, "pose_model": POSE_MODEL_SHA256, "left_out": leave_out,
           "final_model": FINAL_MODEL, "exercises": {}}
    for ex in EXERCISES:
        d, sets, models = data[ex]
        pat, y_all = d["subject_key"].values, d[POLICIES[LABEL_POLICY]].values
        if FINAL_MODEL == "selected+extra":
            fitted = extra_data.fold(d, sets, models, leave_out)
            name = extra_data.pick(fitted)
            model, thr, auc, cols = fitted[name]
            tr = d["task"].values & ~np.isnan(y_all) & ~((d["group"] == "G1A").values & (pat == leave_out))
            if name.endswith(" patients"):
                tr &= (d["group"] == "G1A").values
        else:
            tr = d["task"].values & ~np.isnan(y_all) & (pat != leave_out)
            models = candidates(ex, None)
            names = [n for n in models if n != "dtw_1nn"] if FINAL_MODEL == "selected" else [FINAL_MODEL]
            fitted = fit_models(models, sets, y_all[tr].astype(int), pat[tr], tr, names)
            name = pick_model(fitted) if FINAL_MODEL == "selected" else FINAL_MODEL
            model, thr, auc, cols = fitted[name]
        y = y_all[tr].astype(int)

        F = labels[labels["exercise"] == ex].reset_index(drop=True)
        t = ((F["include"] == 1) & (F["subject_key"] != leave_out)).values
        typ, p = F["type_A"].values, F["subject_key"].values
        part = {"name": name, "model": model, "threshold": thr, "columns": list(sets[cols].columns),
                "inner_auc": auc, "n": int(tr.sum()), "n_correct": int(y.sum()),
                "rules": Rules(ex).fit(F[t], F["y"].values[t].astype(int), typ[t], p[t])}
        out["exercises"][ex] = part
    return out


def main() -> None:
    warnings.filterwarnings("ignore")
    data = extra_data.load() if FINAL_MODEL == "selected+extra" else load_evaluation()
    labels = load_feedback()
    MODELS.mkdir(exist_ok=True)
    for p in [""] + sorted(labels["subject_key"].unique()):
        m = train(data, labels, p)
        path = MODELS / (f"without_{p}.joblib" if p else "keraal_final.joblib")
        joblib.dump(m, path)
        print(path.as_posix() + ": " + ", ".join(
            f"{ex} {e['name']}, {e['n']} recordings, threshold {e['threshold']:.2f}"
            for ex, e in m["exercises"].items()))


if __name__ == "__main__":
    main()
