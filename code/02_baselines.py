"""Step 2: baselines required by the guideline (D): naive Bayes, kNN, logistic regression.

All three use the same TF-IDF features (word 1-2grams, fitted on the training
subset only). kNN works on a 256-dim LSA projection of the TF-IDF (TruncatedSVD),
cosine similarity on the GPU, score = similarity-weighted share of toxic
neighbours.

Modes
  holdout (default): pick each model's hyperparameter on dev with the 10% subset,
           then train at 1% / 10% / 100% and score dev and test.
           -> results/02_baselines.jsonl, test/dev scores in results/scores/
  cv:      10-fold x 5 repeats inside one train subset (default 10%), NB + LR only
           -> results/02_baselines_cv.jsonl

dev = Kaggle public test, test = Kaggle private test (the leaderboard set).
Run:  python -I code/02_baselines.py            (holdout)
      python -I code/02_baselines.py --mode cv  (about 20 min)
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import normalize

from common import IDENTITIES, evaluate, load, log_result, subset

COLS = ["comment_text", *IDENTITIES]
GRID = {"naive_bayes": [0.03, 0.1, 0.3, 1.0],    # alpha (smoothing)
        "logreg": [1.0, 4.0, 16.0],              # C = 1 / regularization strength
        "knn": [30, 100, 300, 1000]}             # k neighbours


def tfidf(texts):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300_000,
                          sublinear_tf=True, strip_accents="unicode", dtype=np.float32)
    return vec, vec.fit_transform(texts.fillna(""))


def fit_predict(model, h, Xtr, ytr, Xs):
    """Train one linear model and return a score array for each matrix in Xs."""
    if model == "naive_bayes":
        clf = MultinomialNB(alpha=h).fit(Xtr, ytr)
        return [clf.predict_proba(X)[:, 1] for X in Xs]
    clf = LogisticRegression(alpha=1.0 / h, max_iter=2000).fit(Xtr, ytr)
    return [clf.decision_function(X) for X in Xs]


def knn_scores(Ztr, ytr, Zq, ks, chunk=256):
    """Cosine kNN on the GPU. Returns {k: scores}. Z rows must be L2-normalised."""
    import torch
    A = torch.from_numpy(Ztr).half().cuda()
    lab = torch.from_numpy(ytr.astype(np.float32)).cuda()
    out = {k: np.zeros(len(Zq), dtype=np.float32) for k in ks}
    with torch.inference_mode():
        for i in range(0, len(Zq), chunk):
            sim = torch.from_numpy(Zq[i:i + chunk]).half().cuda() @ A.T
            v, idx = sim.topk(max(ks), dim=1)
            v, nb = v.float().clamp_min(0), lab[idx]
            for k in ks:
                w = v[:, :k]
                out[k][i:i + chunk] = ((w * nb[:, :k]).sum(1) / (w.sum(1) + 1e-6)).cpu().numpy()
    del A
    torch.cuda.empty_cache()
    return out


def lsa(X, Xs, fit_rows):
    svd = TruncatedSVD(n_components=256, random_state=0).fit(X[fit_rows])
    return [normalize(svd.transform(M)).astype(np.float32) for M in (X, *Xs)]


def run_holdout(args):
    train, dev, test = load("train", COLS), load("dev", COLS), load("test", COLS)
    # 1) choose hyperparameters on dev, 10% subset
    tr = subset(train, 0.1)
    vec, Xtr = tfidf(tr["comment_text"])
    Xdev = vec.transform(dev["comment_text"].fillna(""))
    best = {}
    for model in args.models:
        if model == "knn":
            Ztr, Zdev = lsa(Xtr, [Xdev], np.arange(Xtr.shape[0]))
            sc = knn_scores(Ztr, tr["y"].to_numpy(), Zdev, GRID["knn"])
            tried = {k: evaluate(dev, sc[k])["final"] for k in GRID["knn"]}
        else:
            tried = {h: evaluate(dev, fit_predict(model, h, Xtr, tr["y"], [Xdev])[0])["final"]
                     for h in GRID[model]}
        best[model] = max(tried, key=tried.get)
        print(f"{model}: dev final per setting {tried} -> {best[model]}", flush=True)
        log_result("02_baselines_tuning", {"run": f"tune_{model}", "model": model,
                                           "frac": 0.1, "dev_final_by_setting": tried,
                                           "chosen": best[model]})
    # 2) train at each size with the chosen setting, score dev + test
    for frac in args.fracs:
        tr = subset(train, frac)
        t0 = time.time()
        vec, Xtr = tfidf(tr["comment_text"])
        Xdev = vec.transform(dev["comment_text"].fillna(""))
        Xte = vec.transform(test["comment_text"].fillna(""))
        t_vec = time.time() - t0
        for model in args.models:
            t1 = time.time()
            if model == "knn":
                fit_rows = np.flatnonzero(tr["subset_rank"].to_numpy() < 0.1 * len(train))
                Ztr, Zdev, Zte = lsa(Xtr, [Xdev, Xte], fit_rows)
                k = best["knn"]
                s_dev = knn_scores(Ztr, tr["y"].to_numpy(), Zdev, [k])[k]
                s_te = knn_scores(Ztr, tr["y"].to_numpy(), Zte, [k])[k]
            else:
                s_dev, s_te = fit_predict(model, best[model], Xtr, tr["y"], [Xdev, Xte])
            run = f"{model}_f{frac:g}"
            rec = {"run": run, "model": model, "setting": best[model], "frac": frac,
                   "n_train": len(tr), "n_features": Xtr.shape[1],
                   "tfidf_secs": round(t_vec, 1), "model_secs": round(time.time() - t1, 1)}
            rec |= evaluate(dev, s_dev, "dev_") | evaluate(test, s_te, "test_")
            log_result("02_baselines", rec,
                       scores={"id": pd.concat([dev["id"], test["id"]]).to_numpy(),
                               "split": ["dev"] * len(dev) + ["test"] * len(test),
                               "score": np.concatenate([s_dev, s_te])})


def run_cv(args):
    tr_all = subset(load("train", COLS), args.cv_frac)
    for r in range(args.repeats):
        folds = tr_all[f"fold_r{r}"].to_numpy()
        for k in range(10):
            t0 = time.time()
            fit, val = tr_all[folds != k], tr_all[folds == k]
            vec, Xfit = tfidf(fit["comment_text"])
            Xval = vec.transform(val["comment_text"].fillna(""))
            for model in ["naive_bayes", "logreg"]:
                h = args.nb_alpha if model == "naive_bayes" else args.lr_c
                s = fit_predict(model, h, Xfit, fit["y"], [Xval])[0]
                rec = {"run": f"cv_{model}_f{args.cv_frac:g}_r{r}_k{k}", "model": model,
                       "setting": h, "frac": args.cv_frac, "repeat": r, "fold": k,
                       "n_fit": len(fit), "n_val": len(val), "secs": round(time.time() - t0, 1)}
                log_result("02_baselines_cv", rec | evaluate(val, s, "val_"))
    cv = pd.read_json(Path(__file__).resolve().parents[1] / "results" / "02_baselines_cv.jsonl",
                      lines=True)
    cv = cv[cv["frac"] == args.cv_frac]
    for model, g in cv.groupby("model"):
        print(f"{model}: {len(g)} trials  val final {g['val_final'].mean():.4f} "
              f"+- {g['val_final'].std():.4f}  val auc {g['val_auc'].mean():.4f} "
              f"+- {g['val_auc'].std():.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["holdout", "cv"], default="holdout")
    ap.add_argument("--models", nargs="+", default=["naive_bayes", "logreg", "knn"])
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.01, 0.1, 1.0])
    ap.add_argument("--cv_frac", type=float, default=0.1)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--nb_alpha", type=float, default=0.1)
    ap.add_argument("--lr_c", type=float, default=4.0)
    args = ap.parse_args()
    run_holdout(args) if args.mode == "holdout" else run_cv(args)


if __name__ == "__main__":
    main()
