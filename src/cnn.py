"""
Phase 12 - A CNN trained on all Keraal groups, tested on unseen group1A patients.

Usage:
    python src/cnn.py --dev        try the network on the three group3 actors only (never tested people)
    python src/cnn.py              the real test (run evaluate.py first); --workers N, --seed-set K
    python src/cnn.py --report     only rewrite the summary from the saved predictions

Writes into results/: cnn_predictions.csv, cnn_results.csv, cnn_choices.csv, cnn_summary.md

Input   each recording is split into its two executions; each is 19 signals (arms, elbows, lean,
        rotation, hips ...) in 64 time steps, active side first. Resampling takes the length out:
        group3 recordings are shorter, and the network must not learn "short = group3".
        Scaling is fixed and comes from group2B, so no test patient takes part in it.
Network one small CNN shared by the three exercises, with one output per exercise. It reads both
        executions; mean and maximum of the two go to the output. Scores are the mean of 5 networks.
Training data, four versions:
        patients            group1A training patients only
        patients+extra      and group3 and group2A
        pre+patients        first learns to fill gaps in unlabelled movements (group2B, group2A,
                            group3: never group1A), then as "patients"
        pre+patients+extra  both
        Correct and incorrect are drawn equally often inside every group and exercise, so the group
        says nothing about the label. group3 as a whole weighs at most as much as the patients.
Choice  per test patient and exercise, the inner loop (leave one of the 5 training patients out)
        chooses the version, the number of training steps and the threshold, with the rule of
        evaluate.py (best inner AUC). "cnn" is that whole procedure: quote only this row.
        "selected+cnn" is the existing automatic choice with the CNN as one more candidate.
"""
import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from config import EXERCISES, LABEL_POLICY, PROCESSED, RESULTS, SEED
from evaluate import (N_BOOT, POLICIES, SCORE_HEAD, best_threshold, detail_tables, exercise_table, four, getter,
                      in_short, same_patient_pairs, score_words, scores, summarise, table)
from features import (L_EL, L_HIP, L_SH, L_WR, NOSE, R_EL, R_HIP, R_SH, R_WR, SIGNALS, execution_signals,
                      neutral_pose, split_executions, visible_arm)
from preprocess_skeletons import clean, load_blazepose, resample

STEPS, SEEDS = 64, 5
WIDTH, BATCH, LR, DECAY, DROPOUT = 24, 48, 3e-3, 1e-2, .4
CHECKPOINTS = [200, 500]                # training steps the inner loop can choose from
PRE_STEPS = 1500
VERSIONS = ["patients", "patients+extra", "pre+patients", "pre+patients+extra"]   # simplest first
EXTRA = ["active_elbow_height", "other_elbow_height", "active_arm_length", "other_arm_length",
         "elbow_distance", "hip_height", "hip_tilt", "head_shift"]
CHANNELS = SIGNALS + EXTRA
# mirrored picture: active and other side change places, sideways signals change sign
PAIRS = [(c, "other" + c[6:]) for c in CHANNELS if c.startswith("active")]
SIGNED = ["lean", "rotation", "nose", "hip_tilt", "head_shift"]


# ------------------------------------------------------------------ input
def extra_signals(s, part, neutral) -> np.ndarray:
    """(T, len(EXTRA)): what the error definitions need and execution_signals() leaves out."""
    a, b, side = part
    p, sign = s[..., :2], 1 if side != "R" else -1
    act, oth = ((L_SH, L_EL, L_WR), (R_SH, R_EL, R_WR))[::sign]
    mid_hip = (p[:, L_HIP] + p[:, R_HIP]) / 2
    out = [p[:, g[1], 1] - p[:, g[0], 1] for g in (act, oth)] + [visible_arm(s, g[0], g[2]) for g in (act, oth)]
    out += [np.linalg.norm(p[:, L_EL] - p[:, R_EL], axis=1), mid_hip[:, 1] - neutral["hip_y"],
            sign * (p[:, L_HIP, 1] - p[:, R_HIP, 1] - neutral["hip_tilt"]),
            sign * (p[:, NOSE, 0] - mid_hip[:, 0] - neutral["nose_hip"])]
    return np.stack(out, 1)[a:b] / .3


def build_input() -> tuple[pd.DataFrame, np.ndarray]:
    """(recordings, signals (N, 2 executions, channels, STEPS)) of every group with a good skeleton."""
    d = pd.read_csv(PROCESSED / "splits_all.csv", dtype={"error_type": str, "subject_key": str}, low_memory=False)
    d = d[(d["group"] != "G1B") & ~d["exclude_reason"].fillna("").str.startswith("quality")].reset_index(drop=True)
    A = np.empty((len(d), 2, len(CHANNELS), STEPS), np.float32)
    for i, r in enumerate(d.itertuples()):
        s = clean(load_blazepose(r.path_skeleton)[0], r.group)
        sp = split_executions(s, r.exercise)
        n = neutral_pose(s, sp["split"])
        for e, part in enumerate(sp["parts"]):
            x = np.concatenate([execution_signals(s, part, n), extra_signals(s, part, n)], 1)
            A[i, e] = resample(x, STEPS).T
    base = A[(d["group"] == "G2B").values]
    A = (A - base.mean((0, 1, 3), keepdims=True)) / (base.std((0, 1, 3), keepdims=True) + 1e-6)
    d["ex"] = d["exercise"].map(EXERCISES.index)
    d["y"] = d[POLICIES[LABEL_POLICY]]
    d["task"] = ~d[["eval_A", "eval_B"]].isin(["Incomplete", "Motionless"]).any(axis=1)
    d["labelled"] = d["include"] == 1
    return d, np.clip(A, -6, 6)


def mirror(x: torch.Tensor) -> torch.Tensor:
    """The same movement seen in a mirror (only CTK, where both sides do the same)."""
    order = list(range(len(CHANNELS)))
    for a, b in PAIRS:
        i, j = CHANNELS.index(a), CHANNELS.index(b)
        order[i], order[j] = j, i
    x = x[..., order, :].clone()
    k = [CHANNELS.index(c) for c in SIGNED]
    x[..., k, :] = -x[..., k, :]
    return x


# ------------------------------------------------------------------ network
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv1d(len(CHANNELS), WIDTH, 7, padding=3), nn.GroupNorm(4, WIDTH), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(WIDTH, WIDTH, 5, padding=2), nn.GroupNorm(4, WIDTH), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(WIDTH, WIDTH, 5, padding=2), nn.GroupNorm(4, WIDTH), nn.ReLU())
        self.heads = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(4 * WIDTH, len(EXERCISES)))
        self.fill = nn.Conv1d(WIDTH, 4 * len(CHANNELS), 1)          # pre-training only

    def forward(self, x, ex):                                       # x: (N, 2, C, T)
        n, e, c, t = x.shape
        h = self.trunk(x.reshape(n * e, c, t))
        h = torch.cat([h.mean(2), h.amax(2)], 1).reshape(n, e, -1)
        return self.heads(torch.cat([h.mean(1), h.amax(1)], 1)).gather(1, ex[:, None]).squeeze(1)

    def rebuild(self, x):                                           # x: (N, C, T)
        h = self.fill(self.trunk(x))                                # (N, 4C, T/4)
        n, _, t = h.shape
        return h.reshape(n, len(CHANNELS), 4, t).transpose(2, 3).reshape(n, len(CHANNELS), 4 * t)


def augment(x, ex, rng):
    x = torch.roll(x, int(torch.randint(-4, 5, (1,), generator=rng)), dims=3)
    flip = (ex == EXERCISES.index("CTK")) & (torch.rand(len(x), generator=rng) < .5)
    x = torch.where(flip[:, None, None, None], mirror(x), x)
    return x + .1 * torch.randn(x.shape, generator=rng)


def pretrain(A: np.ndarray, seed: int) -> dict:
    """Learn to fill blanked-out stretches of unlabelled movements; returns the trunk weights."""
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    x = torch.tensor(A.reshape(-1, len(CHANNELS), STEPS))
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=DECAY)
    for _ in range(PRE_STEPS):
        b = x[torch.randint(len(x), (64,), generator=rng)]
        starts = torch.randint(0, STEPS - 16, (len(b), len(CHANNELS), 1), generator=rng)
        t = torch.arange(STEPS)
        hide = (t >= starts) & (t < starts + 16) & (torch.rand(len(b), len(CHANNELS), 1, generator=rng) < .5)
        loss = ((net.rebuild(b.masked_fill(hide, 0.)) - b)[hide] ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {k: v.clone() for k, v in net.trunk.state_dict().items()}


def draw_weights(d: pd.DataFrame, main: str) -> np.ndarray:
    """How often each training recording is drawn: classes equal inside every group x exercise;
    a group weighs as much as its size, at most as much as the group `main`."""
    w = np.zeros(len(d))
    for _, g in d.reset_index(drop=True).groupby(["group", "exercise"]):
        size = len(g)
        if g["group"].iat[0] != main:
            size = min(size, ((d["group"] == main) & (d["exercise"] == g["exercise"].iat[0])).sum() or size)
        for _, c in g.groupby("y"):
            w[c.index] = size / 2 / len(c)
    return w / w.sum()


def train(d, A, rows, seed, start=None, main="G1A") -> dict:
    """Train one network on `rows`; returns {steps: function that scores rows}."""
    t = d.iloc[rows]
    w = torch.tensor(draw_weights(t, main))
    x, ex = torch.tensor(A[rows]), torch.tensor(t["ex"].values)
    y = torch.tensor(t["y"].values, dtype=torch.float32)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    net = Net()
    if start:
        net.trunk.load_state_dict(start)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=DECAY)
    out = {}
    for step in range(1, max(CHECKPOINTS) + 1):
        i = torch.multinomial(w, BATCH, replacement=True, generator=rng)
        loss = nn.functional.binary_cross_entropy_with_logits(net(augment(x[i], ex[i], rng), ex[i]), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in CHECKPOINTS:
            out[step] = {k: v.clone() for k, v in net.state_dict().items()}
    return out


@torch.no_grad()
def predict(weights: dict, d, A, rows) -> np.ndarray:
    net = Net()
    net.load_state_dict(weights)
    net.eval()
    return torch.sigmoid(net(torch.tensor(A[rows]), torch.tensor(d["ex"].values[rows]))).numpy()


# ------------------------------------------------------------------ jobs (run in worker processes)
DATA = {}


def init() -> None:
    torch.set_num_threads(1)
    z = np.load(RESULTS / "cnn_input.npz")
    DATA["A"], DATA["d"] = z["A"], pd.read_pickle(RESULTS / "cnn_input.pkl")


def pretrain_job(seed: int):
    return seed, pretrain(DATA["A"][(DATA["d"]["group"] != "G1A").values], seed)


def fit_job(job):
    """Train without the patients in `out`, score all their recordings."""
    out, version, seed, start = job
    d, A = DATA["d"], DATA["A"]
    use = d["labelled"] & ~d["subject_key"].isin(out) & \
        (d["group"].isin(["G1A", "G2A", "G3"]) if "extra" in version else d["group"] == "G1A")
    nets = train(d, A, np.flatnonzero(use), seed, start)
    rows = np.flatnonzero((d["group"] == "G1A") & d["subject_key"].isin(out))
    return out, version, seed, rows, {s: predict(w, d, A, rows) for s, w in nets.items()}


def dev_job(job):
    """group3 only: train on two actors, score the third."""
    person, seed, start = job
    d, A = DATA["d"], DATA["A"]
    g3 = d["labelled"] & (d["group"] == "G3")
    nets = train(d, A, np.flatnonzero(g3 & (d["subject_key"] != person)), seed, start, main="G3")
    rows = np.flatnonzero(g3 & (d["subject_key"] == person))
    return person, seed, bool(start), rows, {s: predict(w, d, A, rows) for s, w in nets.items()}


def run(jobs, work, workers):
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        for i, r in enumerate(pool.map(work, jobs), 1):
            if i % 60 == 0 or i == len(jobs):
                print(f"  {i} of {len(jobs)}", flush=True)
            yield r


def dev(d, workers) -> None:
    # pre-training sees the held-out actor's movements here (no labels): good enough for a trial
    seeds = range(SEEDS)
    pre = dict(run(seeds, pretrain_job, workers))
    people = sorted(d.loc[d["group"] == "G3", "subject_key"].unique())
    S = {}
    for p, _, started, rows, out in run([(p, s, w) for p in people for s in seeds for w in (None, pre[s])],
                                        dev_job, workers):
        for step, v in out.items():
            S.setdefault((started, step), np.zeros(len(d)))[rows] += v / SEEDS
    g = d["labelled"] & (d["group"] == "G3")
    for (started, step), v in sorted(S.items()):
        cells = [f"{ex} {np.mean([roc_auc_score(d['y'][m], v[m]) for p in people for m in [g & (d['exercise'] == ex) & (d['subject_key'] == p)]]):.2f}"
                 for ex in EXERCISES]
        err = []
        for ex in EXERCISES:
            for e in ("Error1", "Error2", "Error3"):
                m = g & (d["exercise"] == ex) & ((d["y"] == 1) | (d["error_type"] == e))
                err.append(f"{ex[0]}{e[-1]} " + f"{np.mean([roc_auc_score(d['y'][q], v[q]) for p in people for q in [m & (d['subject_key'] == p)]]):.2f}")
        print(f"pre-trained {started!s:5} steps {step}: AUC inside the unseen actor: " + ", ".join(cells) + " | " + ", ".join(err))


# ------------------------------------------------------------------ the real test
def evaluate_cnn(d, workers, seed_set) -> tuple[pd.DataFrame, pd.DataFrame]:
    seeds = [SEED + 100 * seed_set + i for i in range(SEEDS)]
    print("pre-training", flush=True)
    pre = dict(run(seeds, pretrain_job, workers))
    patients = sorted(d.loc[d["group"] == "G1A", "subject_key"].unique())
    outs = [(p,) for p in patients] + list(combinations(patients, 2))       # pairs: the inner loop
    jobs = [(o, v, s, pre[s] if v.startswith("pre") else None) for o in outs for v in VERSIONS for s in seeds]
    print("training", flush=True)
    S = {}
    for o, v, _, rows, res in run(jobs, fit_job, workers):
        for step, x in res.items():
            S.setdefault((o, v, step), np.zeros(len(d)))[rows] += x / SEEDS

    rows, choices = [], []
    for ex in EXERCISES:
        here = (d["group"] == "G1A") & (d["exercise"] == ex)
        for p in patients:
            inner = {}
            for v in VERSIONS:
                for step in CHECKPOINTS:
                    y, s = [], []
                    for q in patients:
                        if q == p:
                            continue
                        rest = d[here & d["labelled"] & ~d["subject_key"].isin([p, q])]
                        # without extra data the network needs both kinds among the other patients
                        if "extra" not in v and rest["y"].nunique() < 2:
                            continue
                        m = (here & d["labelled"] & (d["subject_key"] == q)).values
                        y.append(d["y"].values[m])
                        s.append(S[tuple(sorted((p, q))), v, step][m])
                    y, s = np.concatenate(y), np.concatenate(s)
                    ok = len(np.unique(y)) == 2
                    inner[v, step] = (roc_auc_score(y, s), best_threshold(y, s)) if ok else (np.nan, .5)

            def pick(options):
                scored = {k: inner[k][0] for k in options if not np.isnan(inner[k][0])}
                return max(scored, key=scored.get) if scored else options[0]

            names = {f"cnn {v}": pick([(v, c) for c in CHECKPOINTS]) for v in VERSIONS}
            names["cnn"] = pick(list(inner))
            for name, k in names.items():
                auc, thr = inner[k]
                choices.append({"model": name, "exercise": ex, "subject_key": p, "version": k[0], "steps": k[1],
                                "inner_auc": auc, "threshold": thr})
                for i in np.flatnonzero(here & d["task"]):
                    r = d.iloc[i]
                    if r["subject_key"] == p:
                        sc = S[(p,), *k][i]
                        rows.append({"policy": LABEL_POLICY, "model": name, "exercise": ex, "key": r["key"],
                                     "subject_key": p, "role": "test" if r["labelled"] else "disputed",
                                     "y_true": r["y"], "eval_A": r["eval_A"], "eval_B": r["eval_B"], "score": sc,
                                     "threshold": thr, "y_pred": int(sc >= thr), "inner_auc": auc, "note": k[0]})
    return pd.DataFrame(rows), pd.DataFrame(choices)


def add_selected(P: pd.DataFrame, E: pd.DataFrame) -> pd.DataFrame:
    """The existing automatic choice ("selected") with the CNN as one more candidate."""
    parts = []
    for (ex, p), old in E[E["model"] == "selected"].groupby(["exercise", "subject_key"]):
        new = P[(P["model"] == "cnn") & (P["exercise"] == ex) & (P["subject_key"] == p)]
        a, b = old["inner_auc"].iat[0], new["inner_auc"].iat[0]
        parts.append(new.assign(note="cnn") if b > (a if not np.isnan(a) else -1) else old)
    return pd.concat([P, pd.concat(parts).assign(model="selected+cnn")], ignore_index=True)


def difference(P: pd.DataFrame, a: str, b: str) -> tuple[float, float, float]:
    """Macro balanced accuracy of a minus b, with a 95% interval from drawing the same patients for both."""
    rng = np.random.default_rng(SEED)
    P = P[P["role"] == "test"]
    pats = sorted(P["subject_key"].unique())
    cells = np.zeros((2, len(EXERCISES), len(pats), 4))
    for m, name in enumerate((a, b)):
        for (ex, p), g in P[P["model"] == name].groupby(["exercise", "subject_key"]):
            y, ok = g["y_true"].values, (g["y_pred"] == g["y_true"]).values
            cells[m, EXERCISES.index(ex), pats.index(p)] = [(y == 1).sum(), ok[y == 1].sum(), (y == 0).sum(), ok[y == 0].sum()]

    def macro(pick):
        c = cells[:, :, pick].sum(2)
        with np.errstate(invalid="ignore", divide="ignore"):
            return ((c[..., 1] / c[..., 0] + c[..., 3] / c[..., 2]) / 2).mean(1)
    real = macro(np.arange(len(pats)))
    draws = np.array([macro(rng.choice(len(pats), len(pats))) for _ in range(N_BOOT)])
    lo, hi = np.nanpercentile(draws[:, 0] - draws[:, 1], [2.5, 97.5])
    return real[0] - real[1], lo, hi


CNN_NAMES = {"cnn": "**CNN** (version picked by the training patients)",
             "cnn patients": "CNN, patients only",
             "cnn patients+extra": "CNN, patients + healthy",
             "cnn pre+patients": "CNN, pre-trained + patients",
             "cnn pre+patients+extra": "CNN, pre-trained + patients + healthy",
             "old small cnn": "Old small CNN (first try)",
             "selected+cnn": "Earlier version or CNN, whichever the training patients prefer",
             "selected": "Earlier version of the system (patients only)",
             "majority": "Majority (always gives the most common answer)",
             "selected+extra": "System in use"}
CNN_TEXT = [("patients only", "learns from the 5 training patients only"),
            ("patients + healthy", "also from group3 and group2A (healthy people)"),
            ("pre-trained", "first learns what the movements look like from group2B (no labels), then from the "
                            "labelled people"),
            ("version picked", "the training patients pick one of these four, and the training length, for each "
                               "exercise")]


def report(P, C) -> tuple[str, pd.DataFrame]:
    """cnn_summary.md, written for readers outside the project. Every number comes from scores() via
    summarise(); this function only lays them out."""
    E = pd.read_csv(RESULTS / "evaluation_predictions.csv")
    E = E[E["policy"] == LABEL_POLICY]
    P = add_selected(P, E)
    Q = pd.concat([E, P], ignore_index=True)
    old = RESULTS / "sequence_predictions.csv"
    if old.exists():
        Q = pd.concat([Q, pd.read_csv(old).assign(model="old small cnn")], ignore_index=True)
    R, T = summarise(Q)
    get = getter(R)
    show = R
    X = RESULTS / "extra_predictions.csv"
    if X.exists():   # shown for comparison only; not part of cnn_results.csv
        x = pd.read_csv(X).fillna({"note": ""})
        show = pd.concat([R, summarise(x[x["model"] == "selected+extra"])[0]], ignore_index=True)
    sget = getter(show)
    n = sum(w.numel() for k, w in Net().named_parameters() if not k.startswith("fill"))
    me, base = get("cnn"), get("selected")
    L = ["# Results of the CNN (deep learning)", "",
         "## In short", "",
         f"The CNN is a deep-learning network that reads the movement curves of the skeleton directly ({len(CHANNELS)} "
         f"curves, {n} weights, the average of {SEEDS} networks), instead of measurements chosen by us. Each of the "
         "6 patients was tested by networks that had never seen that patient.", ""]
    L += in_short(me, "The CNN")
    sys_txt = (f" The system now in use reaches {sget('selected+extra').bal_acc:.2f} (`results/extra_summary.md`)."
               if X.exists() else "")
    L += [f"**Not adopted:** the earlier version of the system reached {base.bal_acc:.2f} on the same test.{sys_txt} "
          "With only 6 patients a deep network has too little to learn from.", ""]
    L += score_words()
    L += ["## Table 1: the CNN, exercise by exercise", ""]
    L += exercise_table(get, "cnn")
    order = ["cnn"] + [f"cnn {v}" for v in VERSIONS] + ["old small cnn"]
    L += ["## Table 2: every CNN version (average of the three exercises)", ""]
    L += table(["model"] + SCORE_HEAD, [[CNN_NAMES[m]] + four(get(m)) for m in order if (R["model"] == m).any()])
    L += ["## Table 3: compared with the other systems", ""]
    others = (["selected+extra"] if X.exists() else []) + ["cnn", "selected", "selected+cnn", "majority"]
    L += table(["model"] + SCORE_HEAD, [[CNN_NAMES[m]] + four(sget(m)) for m in others])
    L += ["## The CNN versions in one sentence", ""]
    L += table(["version", "what it means"], [[a, b] for a, b in CNN_TEXT])

    L += ["---", "", "# Details (for questions)", "",
          "## Why not take the version with the highest score?", "",
          "Some versions score higher than the picked one (Table 2). But the test patients must not decide which "
          "version is used: that would make the result look better than it really is.", "",
          "## Differences in balanced accuracy", "",
          "The same patients drawn for both; 95% range in brackets. A range that contains 0 means no proven difference.", ""]
    rows = []
    for a, b in (("cnn", "selected"), ("selected+cnn", "selected"), ("cnn patients+extra", "cnn patients"),
                 ("cnn pre+patients", "cnn patients")):
        x_, lo, hi = difference(Q, a, b)
        rows.append([CNN_NAMES[a].replace("**", ""), CNN_NAMES[b], f"{x_:+.2f} [{lo:+.2f} to {hi:+.2f}]"])
    L += table(["", "minus", "difference"], rows)
    L += ["## What the training patients picked", "", "Each exercise was tested 6 times (once per patient).", ""]
    c = C[C["model"] == "cnn"]
    s = P[P["model"] == "selected+cnn"].drop_duplicates(["exercise", "subject_key"])
    L += table(["exercise", "CNN version (times)", "training length in steps (times)", "CNN preferred to the earlier version"],
               [[ex, "; ".join(f"{k} x{v}" for k, v in g["version"].value_counts().items()),
                 "; ".join(f"{k} x{v}" for k, v in g["steps"].value_counts().items()),
                 f"{(s[s['exercise'] == ex]['note'] == 'cnn').sum()} of {len(g)} patients"]
                for ex, g in c.groupby("exercise")])
    L += detail_tables(get, [(m, CNN_NAMES[m]) for m in ["cnn", "selected"] + order[1:] + ["selected+cnn", "majority"]
                             if (R["model"] == m).any()])
    L += ["## Each patient", "", "Share of the patient's recordings judged right: CNN / earlier version.", ""]
    acc = T.set_index(["model", "exercise", "subject_key"])["accuracy"]
    L += table(["patient"] + EXERCISES, [[p] + [f"{acc['cnn', ex, p]:.2f} / {acc['selected', ex, p]:.2f}"
                                                for ex in EXERCISES] for p in sorted(c["subject_key"].unique())])
    L += ["## Does it see the movement, or only tell patients apart?", "",
          "Only pairs of one correct and one incorrect recording of the same patient: how often does the correct "
          "one get the higher score? 0.50 = guessing.", ""]
    rows = []
    for m in ("cnn", "selected"):
        for ex in EXERCISES:
            w = same_patient_pairs(Q[(Q["model"] == m) & (Q["exercise"] == ex) & (Q["role"] == "test")])
            rows.append([CNN_NAMES[m].replace("**", ""), ex, w["pairs"], f"{w['share']:.2f}"])
    L += table(["model", "exercise", "pairs", "correct one scores higher"], rows)
    L += ["## AUC (average of the three exercises)", "",
          "How well the score ranks incorrect above correct, whatever the threshold (0.50 = guessing).", ""]
    L += table(["model", "AUC", "F1 macro"], [[CNN_NAMES[m].replace("**", ""), f"{get(m).auc:.2f}", f"{get(m).f1_macro:.2f}"]
                                              for m in ["cnn", "selected"] + order[1:] + ["selected+cnn", "majority"]
                                              if (R["model"] == m).any()])
    L += ["Code names: `cnn`, `selected` (earlier version), `selected+cnn`, `cnn <version>`. Every score comes "
          "from `scores()` in `src/evaluate.py`."]
    return "\n".join(L) + "\n", R


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true", help="try the network on group3 only")
    ap.add_argument("--report", action="store_true", help="only rewrite the summary")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed-set", type=int, default=0, help="0 is the result; others only test stability")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    tail = f"_seeds{args.seed_set}" if args.seed_set else ""
    files = [RESULTS / f"cnn_{n}{tail}.csv" for n in ("predictions", "choices", "results")]
    if not args.report:
        d, A = build_input()
        np.savez(RESULTS / "cnn_input.npz", A=A)
        d.to_pickle(RESULTS / "cnn_input.pkl")
        print(d.groupby("group")["labelled"].agg(["size", "sum"]).to_string(), flush=True)
        try:
            if args.dev:
                return dev(d, args.workers)
            P, C = evaluate_cnn(d, args.workers, args.seed_set)
        finally:
            (RESULTS / "cnn_input.npz").unlink(missing_ok=True)
            (RESULTS / "cnn_input.pkl").unlink(missing_ok=True)
        P.to_csv(files[0], index=False)
        C.to_csv(files[1], index=False)
    text, R = report(pd.read_csv(files[0]), pd.read_csv(files[1]))
    R.round(4).to_csv(files[2], index=False)
    (RESULTS / f"cnn_summary{tail}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
