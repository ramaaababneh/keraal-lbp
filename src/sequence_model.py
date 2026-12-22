"""
Phase 6 - A small neural network that reads the movement frame by frame.

Usage:
    python src/sequence_model.py

Same folds, labels and scoring as evaluate.py (run that first). --report only rewrites the summary
from the saved predictions. Writes into results/:

  sequence_predictions.csv   test predictions
  sequence_summary.md        comparison with the feature models

Input: the two executions of a recording, each resampled to STEPS time steps of the signals in
features.execution_signals() (active side first). One small 1D-CNN reads each execution; the two
results are averaged, so it does not matter which came first. With about 60 training recordings
per exercise it is kept tiny (a few thousand weights) and every prediction is the mean of SEEDS
networks. The number of training rounds and the threshold are chosen on the training patients.
"""
import sys
from functools import partial

import numpy as np
import pandas as pd
import torch
from torch import nn

from config import EXERCISES, LABEL_POLICY, PROCESSED, RESULTS, SEED
from evaluate import POLICIES, choose, load, metrics_table, summarise, table
from features import SIGNALS, execution_signals, neutral_pose, split_executions
from preprocess_skeletons import resample

STEPS, SEEDS, WIDTH = 64, 5, 12
EPOCHS = [40, 80]


class Net(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.read = nn.Sequential(nn.Conv1d(channels, WIDTH, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
                                  nn.Conv1d(WIDTH, WIDTH, 5, padding=2), nn.ReLU())
        self.out = nn.Sequential(nn.Dropout(.4), nn.Linear(2 * WIDTH, 1))

    def forward(self, x):                               # x: (N, 2 executions, C, T)
        n, e, c, t = x.shape
        h = self.read(x.reshape(n * e, c, t))
        h = torch.cat([h.mean(2), h.amax(2)], 1).reshape(n, e, -1).mean(1)
        return self.out(h).squeeze(1)


class CNN:
    """fit / score like the other models; X holds row numbers into the signal array A."""

    def __init__(self, A: np.ndarray, epochs: int):
        self.A, self.epochs = A, epochs

    def fit(self, X, y):
        a = self.A[X["id"].values]
        self.mean, self.std = a.mean((0, 1, 3), keepdims=True), a.std((0, 1, 3), keepdims=True) + 1e-6
        x = torch.tensor((a - self.mean) / self.std, dtype=torch.float32)
        t = torch.tensor(np.asarray(y), dtype=torch.float32)
        weight = torch.where(t == 1, len(t) / (2 * t.sum()), len(t) / (2 * (1 - t).sum()))
        self.nets = []
        for seed in range(SEEDS):
            torch.manual_seed(SEED + seed)
            net = Net(x.shape[2])
            opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=1e-2)
            for _ in range(self.epochs):
                for i in torch.randperm(len(t)).split(32):
                    b = x[i] + .1 * torch.randn_like(x[i])
                    b = torch.roll(b, int(torch.randint(-4, 5, (1,))), dims=3)
                    loss = (weight[i] * nn.functional.binary_cross_entropy_with_logits(
                        net(b), t[i], reduction="none")).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            self.nets.append(net.eval())
        return self

    @torch.no_grad()
    def score(self, X):
        x = torch.tensor((self.A[X["id"].values] - self.mean) / self.std, dtype=torch.float32)
        return torch.stack([torch.sigmoid(n(x)) for n in self.nets]).mean(0).numpy()


def signal_array(keys, raw, exercise: str) -> np.ndarray:
    """(N, 2, C, STEPS)"""
    out = []
    for k in keys:
        sp = split_executions(raw[k], exercise)
        neutral = neutral_pose(raw[k], sp["split"])
        out.append([resample(execution_signals(raw[k], part, neutral), STEPS).T for part in sp["parts"]])
    return np.array(out)


def main() -> None:
    if "--report" in sys.argv:
        return write_summary(pd.read_csv(RESULTS / "sequence_predictions.csv"))
    torch.set_num_threads(1)
    raw = np.load(PROCESSED / "skeletons_raw.npz")
    data, rows = load(), []
    for ex in EXERCISES:
        d = data[ex][0]
        A = signal_array(d["key"], raw, ex)
        X = pd.DataFrame({"id": np.arange(len(d))})
        y_all, patients = d[POLICIES[LABEL_POLICY]].values, d["subject_key"].values
        usable = d["task"].values & ~np.isnan(y_all)
        for p in np.unique(patients):
            tr, te = usable & (patients != p), usable & (patients == p)
            y = y_all[tr].astype(int)
            make, thr, auc = choose([partial(CNN, A, e) for e in EPOCHS], X[tr], y, patients[tr])
            s = make().fit(X[tr], y).score(X[te])
            rows += [{"policy": LABEL_POLICY, "model": "cnn", "exercise": ex, "key": k, "subject_key": p,
                      "role": "test", "y_true": yt, "score": v, "threshold": thr, "y_pred": int(v >= thr),
                      "inner_auc": auc} for k, yt, v in zip(d["key"][te], y_all[te], s)]
        print(f"done: {ex}", flush=True)
    P = pd.DataFrame(rows)
    P.to_csv(RESULTS / "sequence_predictions.csv", index=False)
    write_summary(P)


def write_summary(P: pd.DataFrame) -> None:
    R, _ = summarise(P)
    E = pd.read_csv(RESULTS / "evaluation_results.csv")
    R = pd.concat([E[E["policy"] == LABEL_POLICY], R])
    n_weights = sum(w.numel() for w in Net(len(SIGNALS)).parameters())
    L = ["# Neural network compared with the feature models", "",
         f"1D-CNN on {len(SIGNALS)} signals per frame, {n_weights} weights, mean of {SEEDS} networks. "
         "Balanced accuracy on unseen patients, 95% interval from drawing patients.", ""]
    L += table(["model"] + EXERCISES + ["macro average", "macro AUC"],
               [[m] + [f"{r.bal_acc:.2f} [{r.ci_low:.2f}-{r.ci_high:.2f}]" for r in g.itertuples()]
                + [f"{g['auc'].iloc[-1]:.2f}"] for m, g in R.groupby("model", sort=False)])
    L += metrics_table(R, ["majority", "selected", "cnn"])
    text = "\n".join(L)
    (RESULTS / "sequence_summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
