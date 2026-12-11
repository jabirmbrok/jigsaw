"""Step 0: overview of the Jigsaw Unintended Bias (Kaggle 2019) data.

Reads the CSVs in data/jigsaw/ and writes results/00_data_overview.txt.
Run:  python -I code/00_data_overview.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "jigsaw"
OUT = ROOT / "results" / "00_data_overview.txt"

IDENTITIES = ["male", "female", "transgender", "other_gender", "heterosexual",
              "homosexual_gay_or_lesbian", "bisexual", "other_sexual_orientation",
              "christian", "jewish", "muslim", "hindu", "buddhist", "atheist", "other_religion",
              "black", "white", "asian", "latino", "other_race_or_ethnicity",
              "physical_disability", "intellectual_or_learning_disability",
              "psychiatric_or_mental_illness", "other_disability"]

lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    lines.append(s)


def main():
    tr = pd.read_csv(DATA / "train.csv")
    pub = pd.read_csv(DATA / "test_public_expanded.csv")
    prv = pd.read_csv(DATA / "test_private_expanded.csv")
    test_plain = pd.read_csv(DATA / "test.csv")
    tr = tr.rename(columns={"target": "toxicity"})
    sets = {"train": tr, "test_public": pub, "test_private": prv}

    # same data as parquet, so later steps load in seconds instead of minutes
    proc = ROOT / "data" / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    for k, df in sets.items():
        df.to_parquet(proc / f"{k}.parquet", index=False)

    say("== Rows")
    for k, df in sets.items():
        say(f"{k:13s} {len(df):>9,d} rows, {df.shape[1]} columns")
    say(f"{'test.csv':13s} {len(test_plain):>9,d} rows (no labels)")
    say(f"test.csv ids found in test_public: {test_plain.id.isin(pub.id).sum():,d}, "
        f"in test_private: {test_plain.id.isin(prv.id).sum():,d} "
        "(so test.csv = the private test without labels)")
    say(f"id overlap train/public/private: {len(set(tr.id) & set(pub.id))}, "
        f"{len(set(tr.id) & set(prv.id))}, {len(set(pub.id) & set(prv.id))}")

    say("\n== Label: toxicity = fraction of annotators who said toxic; toxic = toxicity >= 0.5")
    for k, df in sets.items():
        t = df.toxicity
        say(f"{k:13s} toxic {np.mean(t >= 0.5):.3%} | toxicity == 0: {np.mean(t == 0):.1%} | "
            f"0 < t < 0.5: {np.mean((t > 0) & (t < 0.5)):.1%} | grey zone 0.4-0.6: "
            f"{np.mean((t >= 0.4) & (t <= 0.6)):.1%}")

    say("\n== Annotators per comment")
    for k, df in sets.items():
        c = df.toxicity_annotator_count
        say(f"{k:13s} toxicity_annotator_count median {c.median():.0f}, p10 {c.quantile(.1):.0f}, "
            f"p90 {c.quantile(.9):.0f}, max {c.max()}, share <= 6: {np.mean(c <= 6):.1%}")

    say("\n== Comment length (words)")
    for k, df in sets.items():
        w = df.comment_text.fillna("").str.split().str.len()
        say(f"{k:13s} median {w.median():.0f}, p90 {w.quantile(.9):.0f}, p99 {w.quantile(.99):.0f}, "
            f"max {w.max()}")
    dup = tr.comment_text.duplicated(keep=False)
    say(f"train: {dup.sum():,d} rows share their exact text with another row "
        f"({tr.comment_text[dup].nunique():,d} distinct texts)")

    say("\n== Identity labels (value = fraction of annotators who said the comment mentions it)")
    for k, df in sets.items():
        has = df[IDENTITIES].notna().any(axis=1)
        say(f"{k:13s} rows with identity labels: {has.sum():,d} ({has.mean():.1%}); "
            f"identity_annotator_count > 0: {(df.identity_annotator_count > 0).sum():,d}")
    say("\nPer identity: n = comments with value >= 0.5; tox = toxic share inside that group")
    say(f"{'identity':38s} {'train n':>9s} {'tox':>6s} {'pub n':>7s} {'prv n':>7s} {'pub+prv':>8s} {'tox':>6s}")
    test = pd.concat([pub, prv])
    rows = []
    for g in IDENTITIES:
        m_tr, m_te = tr[g] >= 0.5, test[g] >= 0.5
        rows.append((g, m_tr.sum(), tr.toxicity[m_tr].ge(0.5).mean(), (pub[g] >= 0.5).sum(),
                     (prv[g] >= 0.5).sum(), m_te.sum(), test.toxicity[m_te].ge(0.5).mean()))
    for r in sorted(rows, key=lambda r: -r[5]):
        say(f"{r[0]:38s} {r[1]:>9,d} {r[2]:>6.1%} {r[3]:>7,d} {r[4]:>7,d} {r[5]:>8,d} {r[6]:>6.1%}")
    big = [r[0] for r in rows if r[5] > 500]
    say(f"\nIdentities with > 500 test comments (public + private): {len(big)} -> {big}")

    say("\n== Created date")
    for k, df in sets.items():
        d = pd.to_datetime(df.created_date, errors="coerce", utc=True, format="mixed")
        say(f"{k:13s} {d.min()} .. {d.max()}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nsaved {OUT}")


if __name__ == "__main__":
    main()
