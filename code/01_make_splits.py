"""Step 1: fixed subsets and CV folds for the train set, shared by everyone.

- subset_rank: random rank 0..N-1 (seed 0). Rows with rank < f*N form the
  subset for fraction f, so the subsets are nested (1% inside 10% inside 100%).
- fold_r0 .. fold_r4: 10-fold assignment, 5 repeats (guideline A: 10-fold x 5
  = 50 trials). Comments with exactly the same text always share a fold, so a
  duplicate can never be in training and validation at the same time. Folds
  are stratified by the toxic label.

Writes data/processed/splits.parquet and results/01_splits.txt.
Run:  python -I code/01_make_splits.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from common import PROC, RESULTS

N_FOLDS, N_REPEATS = 10, 5
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    lines.append(s)


def main():
    tr = pd.read_parquet(PROC / "train.parquet", columns=["id", "comment_text", "toxicity"])
    text = tr["comment_text"].fillna("")
    y = (tr["toxicity"] >= 0.5).to_numpy()
    out = pd.DataFrame({"id": tr["id"]})
    out["subset_rank"] = np.random.default_rng(0).permutation(len(tr)).astype(np.int32)

    g, _ = pd.factorize(text)
    n_g = g.max() + 1
    g_lab = pd.Series(y).groupby(g).max().to_numpy()
    for r in range(N_REPEATS):
        perm = np.random.default_rng(100 + r).permutation(n_g)
        fold_g = np.empty(n_g, dtype=np.int8)
        for lab in (False, True):
            ids = perm[g_lab[perm] == lab]
            fold_g[ids] = np.arange(len(ids)) % N_FOLDS
        out[f"fold_r{r}"] = fold_g[g]
    out.to_parquet(PROC / "splits.parquet", index=False)

    say(f"train rows {len(tr):,d}, distinct texts {n_g:,d}")
    for f in (0.01, 0.1, 1.0):
        m = out["subset_rank"] < f * len(tr)
        say(f"subset {f:>5.0%}: {m.sum():>9,d} rows, toxic {y[m].mean():.3%}")
    say("\nrepeat 0, per fold: rows / toxic share")
    for k in range(N_FOLDS):
        m = out["fold_r0"].to_numpy() == k
        say(f"  fold {k}: {m.sum():>7,d}  {y[m].mean():.3%}")
    agree = np.mean(out["fold_r0"].to_numpy() == out["fold_r1"].to_numpy())
    say(f"\nshare of rows with the same fold in repeat 0 and 1: {agree:.3f} (about 0.1 expected)")

    train_texts = set(text)
    for name in ("test_public", "test_private"):
        te = pd.read_parquet(PROC / f"{name}.parquet", columns=["comment_text"])
        inside = te["comment_text"].fillna("").isin(train_texts)
        say(f"{name}: {inside.sum():,d} of {len(te):,d} comments ({inside.mean():.2%}) "
            "have an exact copy in train")

    (RESULTS / "01_splits.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
