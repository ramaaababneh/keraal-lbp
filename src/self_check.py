"""
Self-check - does the project still do what it claims? Takes about a minute.

Usage:
    python src/self_check.py

Needs the processed skeletons, results and models (no raw videos). Checks that:
  1. a person's body proportions stay the same between their recordings
  2. measurements do not depend on where the person sits in the picture or how large they appear
  3. measurements do not change when the depth values are replaced (BlazePose depth is unreliable)
  4. a movement to the left and its mirror image give the same measurements
  5. each "without_<patient>" model gives exactly the scores reported for that unseen patient
Prints one line per check and stops with an error code if any fails.
"""
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

from config import EXERCISES, FINAL_MODEL, LABEL_POLICY, MODELS, PROCESSED, RESULTS
from features import CLINICAL, recording_features
from preprocess_skeletons import clean, load_blazepose

PER_CELL = 2                    # recordings per patient and exercise for checks 2 to 4
MAX_SPREAD = .10                # allowed SD / mean of a patient's shoulder width
MIRROR = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9] + [i + 1 if i % 2 else i - 1 for i in range(11, 33)]


def measure(raw: np.ndarray, exercise: str) -> dict:
    f, _, _ = recording_features(clean(raw), exercise)
    return {k: v for k, v in f.items() if k.split("__")[0] in CLINICAL[exercise]}


def largest_change(a: dict, b: dict) -> float:
    """Largest difference, relative to the size of the measurement (at least 0.1)."""
    return max(abs(a[k] - b[k]) / max(abs(a[k]), .1) for k in a)


def main() -> int:
    warnings.filterwarnings("ignore")
    sp = pd.read_csv(PROCESSED / "splits.csv")
    raw = np.load(PROCESSED / "skeletons_raw.npz")
    failed = 0

    def report(ok: bool, text: str) -> None:
        nonlocal failed
        failed += not ok
        print(("ok      " if ok else "FAILED  ") + text)

    # 1. body proportions
    width = pd.Series({k: np.percentile(np.abs(raw[k][:, 11, 0] - raw[k][:, 12, 0]), 90) for k in raw.files})
    g = width.groupby(sp.set_index("key")["subject_key"].reindex(width.index))
    spread = (g.std() / g.mean()).max()
    report(spread < MAX_SPREAD, f"1. shoulder width of one patient varies by at most {spread:.1%} between recordings")

    # 2 to 4. measurements on changed copies of the same recording
    some = sp[sp["key"].isin(raw.files)].groupby(["subject_key", "exercise"]).head(PER_CELL)
    rng, change = np.random.default_rng(0), {"moved": 0., "depth": 0., "mirror": 0.}
    n = 0
    for r in some.itertuples():
        try:
            a = load_blazepose(r.path_skeleton)[0]
        except OSError:
            continue                                    # data/extracted is not in every copy
        n += 1
        base = measure(a, r.exercise)
        b = a.copy()
        b[..., :2] = b[..., :2] * .7 + .1
        change["moved"] = max(change["moved"], largest_change(base, measure(b, r.exercise)))
        b = a.copy()
        b[..., 2] = rng.normal(0, .3, b.shape[:2])
        change["depth"] = max(change["depth"], largest_change(base, measure(b, r.exercise)))
        b = a[:, MIRROR].copy()
        b[..., 0] = 1 - b[..., 0]
        change["mirror"] = max(change["mirror"], largest_change(base, measure(b, r.exercise)))
    if n:
        for i, (k, text) in enumerate({"moved": "person moved and 30% smaller", "depth": "depth replaced by noise",
                                       "mirror": "left and right mirrored"}.items(), 2):
            report(change[k] < .01, f"{i}. {text}: measurements change by at most {change[k]:.2%} ({n} recordings)")
    else:
        print("skipped 2 to 4 (no data/extracted in this copy)")

    # 5. saved models against the reported scores
    extra = FINAL_MODEL == "selected+extra"
    P = pd.read_csv(RESULTS / ("extra_predictions.csv" if extra else "evaluation_predictions.csv"))
    P = P[(P["policy"] == LABEL_POLICY) & (P["model"] == FINAL_MODEL)]
    F = pd.read_csv(RESULTS / "features.csv").set_index("key")
    worst = 0.
    for p in sorted(P["subject_key"].unique()):
        m = joblib.load(MODELS / f"without_{p}.joblib")
        if m["left_out"] != p:
            report(False, f"5. model file for {p} was trained without '{m['left_out']}'")
        for ex in EXERCISES:
            q, e = P[(P["subject_key"] == p) & (P["exercise"] == ex)], m["exercises"][ex]
            if len(q):
                score = e["model"].score(F.loc[q["key"], e["columns"]])
                worst = max(worst, float(np.abs(score - q["score"].values).max()))
    report(worst < 1e-6, f"5. saved models repeat the reported scores of {len(P)} recordings (largest difference {worst:.1e})")

    print("\nAll checks passed." if not failed else f"\n{failed} check(s) failed.")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
