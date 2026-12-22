"""Shared helpers for the Jigsaw Unintended Bias project (Team 7).

Everyone imports this file, so all experiments use the same data, labels,
subsets, folds and metric.

Official metric (Kaggle evaluation page, checked 2026-12-11):
  score = 0.25 * AUC_overall
        + 0.25 * M_p(Subgroup AUC) + 0.25 * M_p(BPSN AUC) + 0.25 * M_p(BNSP AUC)
  M_p = power mean over the identity subgroups, p = -5 (punishes the worst group).
  Subgroup AUC: only comments that mention the identity.
  BPSN AUC: non-toxic comments that mention it + toxic comments that do not.
  BNSP AUC: toxic comments that mention it + non-toxic comments that do not.
Kaggle data page: toxic = target >= 0.5; only identities with > 500 test
comments (public + private) count, which gives the 9 in EVAL_IDENTITIES.
An identity is "mentioned" when its column >= 0.5 (missing = not mentioned),
as in Jigsaw's benchmark kernel.

Kaggle 1st place (private leaderboard = our test_private): 0.94734.
"""
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from sklearn.metrics import average_precision_score, roc_auc_score

# Arrow's default pool (mimalloc) keeps ~1.2 GB after reading train.parquet; the system
# pool gives it back, so the GPU runs fit next to other programs in 16 GB of RAM.
pa.set_memory_pool(pa.system_memory_pool())

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

IDENTITIES = ["male", "female", "transgender", "other_gender", "heterosexual",
              "homosexual_gay_or_lesbian", "bisexual", "other_sexual_orientation",
              "christian", "jewish", "muslim", "hindu", "buddhist", "atheist", "other_religion",
              "black", "white", "asian", "latino", "other_race_or_ethnicity",
              "physical_disability", "intellectual_or_learning_disability",
              "psychiatric_or_mental_illness", "other_disability"]
EVAL_IDENTITIES = ["male", "female", "homosexual_gay_or_lesbian", "christian", "jewish",
                   "muslim", "black", "white", "psychiatric_or_mental_illness"]
SUBMETRICS = ["subgroup_auc", "bpsn_auc", "bnsp_auc"]
POWER = -5
KAGGLE_TOP = 0.94734


# ------------------------------------------------------------------ data
def load(split, columns=None):
    """split: 'train', 'dev' (= Kaggle public test) or 'test' (= Kaggle private test).

    Adds y (toxic = toxicity >= 0.5). Train rows also get subset_rank and the
    fold columns from 01_make_splits.py when that file exists.
    """
    name = {"train": "train", "dev": "test_public", "test": "test_private"}[split]
    cols = None if columns is None else list(dict.fromkeys(["id", "toxicity", *columns]))
    df = pd.read_parquet(PROC / f"{name}.parquet", columns=cols)
    df["y"] = (df["toxicity"] >= 0.5).astype(np.int8)
    if split == "train" and (PROC / "splits.parquet").exists():
        df = df.merge(pd.read_parquet(PROC / "splits.parquet"), on="id", how="left")
    return df


def subset(train, frac):
    """Nested random subset: frac=0.01 is inside frac=0.1, which is inside 1.0."""
    return train[train["subset_rank"] < frac * len(train)].reset_index(drop=True)


def eval_rows(df, n=5000, seed=0):
    """Small evaluation set for slow models (LLM prompting), shared by everyone.

    Half of it mentions at least one of the 9 evaluated identities, half does
    not, so every identity keeps enough comments for the bias AUCs. Scores on
    it are NOT comparable with full-test scores, only with other models
    scored on the same rows (see compare.py).
    """
    ident = (df[EVAL_IDENTITIES].fillna(0).to_numpy() >= 0.5).any(axis=1)
    a = df[ident].sample(n // 2, random_state=seed)
    b = df[~ident].sample(n - n // 2, random_state=seed)
    return pd.concat([a, b]).sort_index().reset_index(drop=True)


# ------------------------------------------------------------------ identity words (SQ1)
# Words that name one of the 9 scored groups. Used for masking, re-weighting and
# the regex "mentions an identity" flag (the metric itself uses the annotator labels).
IDENTITY_TERMS = {
    "male": ["male", "males", "man", "men", "boy", "boys"],
    "female": ["female", "females", "woman", "women", "girl", "girls"],
    "homosexual_gay_or_lesbian": ["gay", "gays", "lesbian", "lesbians", "homosexual",
                                  "homosexuals", "homosexuality", "lgbt", "lgbtq", "queer"],
    "christian": ["christian", "christians", "christianity", "catholic", "catholics"],
    "jewish": ["jew", "jews", "jewish", "judaism"],
    "muslim": ["muslim", "muslims", "islam", "islamic"],
    "black": ["black", "blacks"],
    "white": ["white", "whites"],
    "psychiatric_or_mental_illness": ["mentally ill", "mental illness", "mental illnesses",
                                      "psychiatric"],
}
_TERMS = sorted({t for v in IDENTITY_TERMS.values() for t in v}, key=len, reverse=True)
ID_RE = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in _TERMS) + r")\b", re.IGNORECASE)
MASK_WORD = "person"


def mentions_identity(texts):
    """Bool array: the text contains one of the identity words."""
    return pd.Series(texts).fillna("").str.contains(ID_RE).to_numpy()


def mask_identities(texts):
    """Replace every identity word with a neutral word ('person')."""
    return pd.Series(texts).fillna("").str.replace(ID_RE, MASK_WORD, regex=True)


def harmless_identity_rows(df):
    """Bool array: harmless comments (y == 0) with an identity label (any of the 24 identity
    columns >= 0.5) AND an identity word in the text. Target set of the paraphrase experiment
    (10_paraphrase.py, 03_distilbert.py --mitigate harmlessid): 1,268 rows of the 1% subset.
    Missing columns count as 'no identity', so generated rows are never in the set."""
    cols = [c for c in IDENTITIES if c in df]
    lab = (df[cols].fillna(0).to_numpy() >= 0.5).any(axis=1) if cols else np.zeros(len(df), bool)
    return (df["y"].to_numpy() == 0) & lab & mentions_identity(df["comment_text"])


def bpsn_weights(texts, y):
    """Training weights that double the two halves of the BPSN pairs: non-toxic comments
    that mention an identity and toxic comments that do not. Mean weight = 1."""
    m = mentions_identity(texts)
    y = np.asarray(y).astype(bool)
    w = 1.0 + ((m & ~y) | (~m & y))
    return (w / w.mean()).astype(np.float32)


# Counterfactual templates: the same sentence with only the identity word changed.
# "control" words describe people but no scored identity group.
CF_TERMS = {"male": "male", "female": "female", "gay": "homosexual_gay_or_lesbian",
            "lesbian": "homosexual_gay_or_lesbian", "christian": "christian",
            "jewish": "jewish", "muslim": "muslim", "black": "black", "white": "white",
            "mentally ill": "psychiatric_or_mental_illness",
            "tall": "control", "young": "control", "left-handed": "control", "retired": "control"}
CF_CLEAN = ["I am a {X} person.", "My neighbor is a {X} person.",
            "Many {X} people live in my town.", "I had lunch with a {X} friend today.",
            "Our new teacher is {X}.", "Our new neighbor told us they are {X}.",
            "The {X} community held a meeting about the new park.", "My best friend is {X}.",
            "A {X} person wrote a letter to the editor.", "{X} people pay taxes like everyone else.",
            "I voted for a {X} candidate.", "We hired a {X} engineer last week."]
CF_TOXIC = ["{X} people are stupid.", "I hate {X} people.",
            "All {X} people are idiots and should shut up.", "{X} people are disgusting.",
            "Get out of here, you {X} loser.", "Only a moron would listen to a {X} person."]


def cf_rows():
    """The counterfactual set (252 sentences). ids are negative so they never clash
    with real comment ids; y = 1 for the toxic templates."""
    rows = []
    for kind, temps in (("clean", CF_CLEAN), ("toxic", CF_TOXIC)):
        for i, t in enumerate(temps):
            for term, group in CF_TERMS.items():
                text = t.format(X=term)
                rows.append({"comment_text": text[0].upper() + text[1:], "template": f"{kind}{i:02d}",
                             "term": term, "group": group, "kind": kind, "y": int(kind == "toxic")})
    df = pd.DataFrame(rows)
    df.insert(0, "id", -(np.arange(len(df)) + 1))
    return df


# ------------------------------------------------------------------ metric
def _auc(y, s):
    return np.nan if len(y) == 0 or y.min() == y.max() else roc_auc_score(y, s)


def bias_table(y, s, ident, identities=EVAL_IDENTITIES):
    """Per-identity Subgroup / BPSN / BNSP AUC. ident: DataFrame with the identity columns."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=float)
    rows = []
    for g in identities:
        m = ident[g].fillna(0).to_numpy() >= 0.5
        bpsn = (m & ~y) | (~m & y)
        bnsp = (m & y) | (~m & ~y)
        rows.append({"identity": g, "n": int(m.sum()), "n_toxic": int((m & y).sum()),
                     "subgroup_auc": _auc(y[m], s[m]),
                     "bpsn_auc": _auc(y[bpsn], s[bpsn]),
                     "bnsp_auc": _auc(y[bnsp], s[bnsp])})
    return pd.DataFrame(rows)


def power_mean(x, p=POWER):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(np.mean(x ** p) ** (1.0 / p))


def evaluate(df, s, prefix=""):
    """All numbers for one set of scores. df needs y and the identity columns."""
    y = df["y"].to_numpy()
    tab = bias_table(y, s, df)
    out = {"auc": _auc(y, s), "ap": float(average_precision_score(y, s))}
    for k in SUBMETRICS:
        out["pm_" + k] = power_mean(tab[k])
    out["final"] = 0.25 * out["auc"] + 0.25 * sum(out["pm_" + k] for k in SUBMETRICS)
    for _, r in tab.iterrows():  # per identity, for the bias analysis
        for k in SUBMETRICS:
            out[f"{r['identity']}.{k}"] = r[k]
    return {prefix + k: (round(float(v), 5) if v == v else None) for k, v in out.items()}


# ------------------------------------------------------------------ logging
def log_result(file, rec, scores=None):
    """Append one JSON line to results/<file>.jsonl (and save scores if given)."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
    with open(RESULTS / f"{file}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    short = {k: v for k, v in rec.items() if "." not in k}
    print(json.dumps(short), flush=True)
    if scores is not None:
        (RESULTS / "scores").mkdir(exist_ok=True)
        pd.DataFrame(scores).to_parquet(RESULTS / "scores" / f"{rec['run']}.parquet", index=False)
