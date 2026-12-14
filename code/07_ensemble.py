"""Step 7: ensembles of runs we already scored (no training, CPU only, ~2 min).

Rule: every choice (which models, which weights) is made on dev (= Kaggle public
test). Test (= Kaggle private test) is scored once at the end, like on Kaggle.

Two ways to put different models on one scale before averaging:
- rank:  each model's scores -> rank / n inside the split. The metric only uses
         the order of the scores, so this is the natural choice.
- power: probability (sigmoid of the logit; naive Bayes already gives one) to
         the power 3.5, then the weighted mean. This is the Kaggle 2nd-place blend;
         the power gives more say to a model that is confident a comment is toxic.

Weights: greedy ensemble selection with replacement (Caruana et al., 2004).
Start with the best single model on dev; at each step add the model (repeats
allowed) that raises the dev score most; keep the step with the best dev score.
A model picked 3 times out of 10 gets weight 0.3.

Writes results/07_ensemble.jsonl and results/scores/ensemble_*.parquet (dev + test).

    python -I code/07_ensemble.py
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EVAL_IDENTITIES, KAGGLE_TOP, POWER, RESULTS, evaluate, load, log_result

# Models that can join. Only runs scored on all of dev and test; the few-shot LLM
# runs only scored the 5k subset. Weak 1% runs are left out to keep the search short.
POOL = [
    "deberta_lora_r16_all_aux_lr0.0002_f1_s0_idweight",  # best single run (test 0.942)
    "deberta_lora_r8_f1_s0",
    "deberta_lora_r16_all_aux_lr0.0002_f0.1_s0_idweight", "deberta_lora_r16_all_aux_f0.1_s0_idweight",
    "deberta_lora_r16_all_f0.1_s0", "deberta_lora_r8_aux_f0.1_s0_idweight",
    "deberta_lora_r8_f0.1_s0_idweight", "deberta_lora_r8_aux_f0.1_s0",
    "distilbert_lora_r8_f1_s0",
    "deberta_lora_r8_f0.1_s0",
    "distilbert_full_f0.1_s0", "distilbert_full_f0.1_s1", "distilbert_full_f0.1_s2",
    "distilbert_lora_r16_f0.1_s0",
    "distilbert_lora_r8_f0.1_s1_reweight", "distilbert_lora_r8_f0.1_s2_reweight",
    "distilbert_lora_r8_soft_f0.1_s0",
    "logreg_f1_sq1", "logreg_f1_reweight_sq1",
    "naive_bayes_f1",
    "Qwen2.5-1.5B-Instruct_zeroshot_test",  # test only -> dropped below (no dev scores)
]
P_BLEND = 3.5


class FastScore:
    """The competition score on one split, with the identity masks computed once."""

    def __init__(self, df):
        self.y = df["y"].to_numpy().astype(bool)
        self.sets = []
        for g in EVAL_IDENTITIES:
            m = df[g].fillna(0).to_numpy() >= 0.5
            self.sets.append((np.flatnonzero(m),
                              np.flatnonzero((m & ~self.y) | (~m & self.y)),
                              np.flatnonzero((m & self.y) | (~m & ~self.y))))

    def __call__(self, s):
        auc = lambda idx: roc_auc_score(self.y[idx], s[idx])
        parts = np.array([[auc(a), auc(b), auc(c)] for a, b, c in self.sets])
        pm = (parts ** POWER).mean(axis=0) ** (1 / POWER)
        return 0.25 * roc_auc_score(self.y, s) + 0.25 * pm.sum()


def to_prob(s):
    return s if s.min() >= 0 and s.max() <= 1 else 1 / (1 + np.exp(-s))


def blend(members, weights, kind):
    w = np.asarray(weights, dtype=float) / np.sum(weights)
    if kind == "rank":
        return sum(wi * m["rank"] for wi, m in zip(w, members))
    return sum(wi * m["prob"] ** P_BLEND for wi, m in zip(w, members))


def greedy(cands, kind, score_dev, steps):
    chosen = [max(cands, key=lambda n: cands[n]["dev_final"])]
    history = [(score_dev(blend_split(cands, chosen, kind, "dev")), list(chosen))]
    for _ in range(steps - 1):
        best = max(cands, key=lambda n: score_dev(blend_split(cands, chosen + [n], kind, "dev")))
        chosen.append(best)
        history.append((score_dev(blend_split(cands, chosen, kind, "dev")), list(chosen)))
    return max(history, key=lambda h: h[0])


def blend_split(cands, names, kind, split):
    counts = Counter(names)
    return blend([cands[n][split] for n in counts], list(counts.values()), kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12)
    args = ap.parse_args()
    # Every run rebuilds all ensembles from the current pool, so start a fresh log.
    (RESULTS / "07_ensemble.jsonl").unlink(missing_ok=True)

    dev, test = load("dev", EVAL_IDENTITIES), load("test", EVAL_IDENTITIES)
    score_dev = FastScore(dev)

    cands = {}
    for name in POOL:
        f = RESULTS / "scores" / f"{name}.parquet"
        if not f.exists():
            print(f"skip {name}: no scores yet")
            continue
        sc = pd.read_parquet(f)
        c = {}
        for split, df in (("dev", dev), ("test", test)):
            s = df[["id"]].merge(sc[sc["split"] == split][["id", "score"]], on="id", how="left")["score"]
            if s.isna().any():
                break
            s = s.to_numpy(np.float64)
            c[split] = {"rank": rankdata(s) / len(s), "prob": to_prob(s)}
        else:
            c["dev_final"] = score_dev(c["dev"]["rank"])
            cands[name] = c
            print(f"{name:42s} dev final {c['dev_final']:.4f}", flush=True)
            continue
        print(f"skip {name}: not scored on all of dev and test")

    best_single = max(cands, key=lambda n: cands[n]["dev_final"])
    top3 = sorted(cands, key=lambda n: -cands[n]["dev_final"])[:3]
    plans = {"ensemble_top3_rank": (top3, "rank")}
    for kind in ("rank", "power"):
        dev_score, names = greedy(cands, kind, score_dev, args.steps)
        plans[f"ensemble_greedy_{kind}"] = (names, kind)
        print(f"greedy {kind}: dev {dev_score:.4f} with {dict(Counter(names))}", flush=True)

    for run, (names, kind) in plans.items():
        counts = Counter(names)
        s_dev, s_te = blend_split(cands, names, kind, "dev"), blend_split(cands, names, kind, "test")
        rec = {"run": run, "model": "ensemble", "kind": kind,
               "members": {n: round(k / len(names), 3) for n, k in counts.items()},
               "best_single_on_dev": best_single}
        rec |= evaluate(dev, s_dev, "dev_") | evaluate(test, s_te, "test_")
        rec["gap_to_kaggle_top"] = round(KAGGLE_TOP - rec["test_final"], 5)
        log_result("07_ensemble", rec, scores={
            "id": pd.concat([dev["id"], test["id"]]).to_numpy(),
            "split": ["dev"] * len(dev) + ["test"] * len(test),
            "score": np.concatenate([s_dev, s_te])})


if __name__ == "__main__":
    main()
