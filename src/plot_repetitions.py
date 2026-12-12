"""
Repetition check: does one recording hold one execution of the exercise or several?

Usage:
    python src/plot_repetitions.py

Reads splits.csv, skeletons_raw.npz and results/skeleton_check.csv (run check_skeletons.py
first). For one recording per patient per exercise (included, BlazePose on the patient, fewest
missing frames) it plots the signal that defines the movement:
  CTK wrist height and wrist distance, ELK trunk side lean, RTK torso rotation.
Writes into results/figures/:

  repetitions_CTK.png, repetitions_ELK.png, repetitions_RTK.png

The raw skeletons are used (original length, before resampling to 100 steps).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import EXERCISES, FIGURES, FPS, PROCESSED, RESULTS
from train_baselines import signals

# exercise -> (title, y label, [(signal name, line label)])
PLOTS = {
    "CTK": ("CTK: wrist height above hips, and distance between wrists", "torso lengths",
            [("wrist_height_L", "left wrist"), ("wrist_height_R", "right wrist"),
             ("wrist_distance", "distance between wrists")]),
    "ELK": ("ELK: trunk side lean", "degrees\n(sign = side)", [("trunk_lean_side", "trunk lean")]),
    "RTK": ("RTK: torso rotation (shoulders relative to hips)", "degrees\n(sign = direction)",
            [("torso_rotation", "rotation")]),
}
COLORS = ["#257de0", "#f47230", "#00b894"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def pick_recordings() -> pd.DataFrame:
    sp = pd.read_csv(PROCESSED / "splits.csv")
    chk = pd.read_csv(RESULTS / "skeleton_check.csv")[["key", "other_position"]]
    sp = sp.merge(chk, on="key")
    sp = sp[(sp["include"] == 1) & (sp["other_position"] == 0)].sort_values(["bp_missing_frames", "key"])
    return sp.groupby(["exercise", "subject_key"]).head(1).sort_values(["exercise", "subject_key"])


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    raw = np.load(PROCESSED / "skeletons_raw.npz")
    chosen = pick_recordings()
    for ex in EXERCISES:
        title, ylabel, lines = PLOTS[ex]
        recs = chosen[chosen["exercise"] == ex]
        fig, axes = plt.subplots(len(recs), 1, figsize=(10, 1.75 * len(recs)), sharex=True, sharey=True)
        for ax, r in zip(axes, recs.itertuples()):
            sig = signals(raw[r.key])
            t = np.arange(len(raw[r.key])) / FPS
            for (name, label), color in zip(lines, COLORS):
                ax.plot(t, sig[name], color=color, lw=1.8, label=label)
            note = f", {r.bp_missing_frames} frames missing" if r.bp_missing_frames else ""
            ax.set_title(f"{r.key}  ({'correct' if r.y == 1 else 'incorrect'}{note})",
                         fontsize=9, loc="left", color=INK)
            ax.set_ylabel(ylabel, fontsize=8, color=MUTED)
            ax.grid(color=GRID, lw=0.7)
            ax.tick_params(labelsize=8, colors=MUTED, length=0)
            ax.spines[:].set_visible(False)
        if len(lines) > 1:
            axes[0].legend(fontsize=8, frameon=False, ncols=3, loc="lower right", bbox_to_anchor=(1, 1))
        axes[-1].set_xlabel(f"seconds (skeleton frames / {FPS})", fontsize=9, color=MUTED)
        fig.suptitle(f"{title}, one recording per patient", fontsize=12, color=INK)
        fig.tight_layout()
        fig.savefig(FIGURES / f"repetitions_{ex}.png", dpi=110)
        plt.close(fig)
        print(f"Saved {(FIGURES / f'repetitions_{ex}.png').as_posix()}")


if __name__ == "__main__":
    main()
