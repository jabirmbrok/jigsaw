"""Step 5 (SQ1): what signal does TF-IDF + LR use, and do two simple mitigations help?

Trained on 100% of train with the setting chosen in 02_baselines.py (C = 4):
  none      the plain model (same as logreg_f1 in 02_baselines.py)
  mask      identity words replaced by "person" in train, dev, test and templates
  reweight  training weights from common.bpsn_weights (doubles the BPSN pairs)
Each run scores dev, test and the counterfactual templates (split 'cf').
The plain model's weights also give the words that push a comment toward "toxic",
and the rank of every identity word among all 300k features.
-> results/05_identity_lr.jsonl, results/05_lr_top_features.txt, scores in results/scores/
Run:  python -I code/05_identity_lr.py      (about 8 minutes, CPU)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common import (IDENTITIES, IDENTITY_TERMS, RESULTS, bpsn_weights, cf_rows, evaluate,
                    load, log_result, mask_identities)

C = 4.0  # chosen on dev in 02_baselines.py


def tfidf(texts):  # same settings as 02_baselines.py
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300_000,
                          sublinear_tf=True, strip_accents="unicode", dtype=np.float32)
    return vec, vec.fit_transform(texts)


def main():
    cols = ["comment_text", *IDENTITIES]
    train = load("train", ["comment_text"])
    dev, test, cf = load("dev", cols), load("test", cols), cf_rows()
    texts = {"none": [d["comment_text"].fillna("") for d in (train, dev, test, cf)]}
    t0 = time.time()
    texts["mask"] = [mask_identities(t) for t in texts["none"]]
    print(f"masked in {time.time() - t0:.0f}s", flush=True)

    cache = {}
    for mit in ["none", "reweight", "mask"]:
        src = "mask" if mit == "mask" else "none"
        t0 = time.time()
        if src not in cache:
            vec, Xtr = tfidf(texts[src][0])
            cache[src] = (vec, Xtr, [vec.transform(t) for t in texts[src][1:]])
        vec, Xtr, (Xdev, Xte, Xcf) = cache[src]
        t_vec = time.time() - t0
        w = bpsn_weights(texts["none"][0], train["y"]) if mit == "reweight" else None
        t1 = time.time()
        clf = LogisticRegression(alpha=1.0 / C, max_iter=2000).fit(Xtr, train["y"], sample_weight=w)
        s_dev, s_te, s_cf = (clf.decision_function(X) for X in (Xdev, Xte, Xcf))
        run = "logreg_f1" + ("" if mit == "none" else f"_{mit}") + "_sq1"
        rec = {"run": run, "model": "logreg", "mitigate": mit, "setting": C, "frac": 1.0,
               "n_train": len(train), "n_features": Xtr.shape[1], "tfidf_secs": round(t_vec, 1),
               "model_secs": round(time.time() - t1, 1)}
        rec |= evaluate(dev, s_dev, "dev_") | evaluate(test, s_te, "test_")
        log_result("05_identity_lr", rec,
                   scores={"id": np.concatenate([dev["id"], test["id"], cf["id"]]),
                           "split": ["dev"] * len(dev) + ["test"] * len(test) + ["cf"] * len(cf),
                           "score": np.concatenate([s_dev, s_te, s_cf])})
        if mit == "none":
            write_top_features(vec, clf.coef_[0])


def write_top_features(vec, coef):
    names = vec.get_feature_names_out()
    order = np.argsort(-coef)  # rank 1 = strongest push toward "toxic"
    rank = np.empty(len(coef), dtype=int)
    rank[order] = np.arange(1, len(coef) + 1)
    idx = {n: i for i, n in enumerate(names)}
    lines = [f"TF-IDF + LR on 100% of train, {len(coef):,} features. Rank 1 = largest weight "
             "toward toxic.", "", "Top 40 words/bigrams toward toxic:"]
    lines += [f"  {rank[i]:>4}  {coef[i]:+.2f}  {names[i]}" for i in order[:40]]
    lines += ["", "Identity words (unigrams): rank among all features, weight"]
    rows = []
    for g, terms in IDENTITY_TERMS.items():
        for t in terms:
            if t in idx:
                i = idx[t]
                rows.append((rank[i], coef[i], t, g))
    for r, c, t, g in sorted(rows):
        lines.append(f"  {r:>7,}  {c:+.2f}  {t:<14} ({g})")
    pos = sum(c > 0 for _, c, _, _ in rows)
    lines += ["", f"{pos} of {len(rows)} identity words have a positive weight (push toward toxic); "
              f"{sum(r <= 1000 for r, *_ in rows)} are in the top 1,000 features."]
    (RESULTS / "05_lr_top_features.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12] + lines[-12:]), flush=True)


if __name__ == "__main__":
    main()
