"""Score every saved run on the same rows, so slow and fast models can be compared.

Reads results/scores/*.parquet (columns id, split, score), keeps the test rows,
and evaluates each run on
  --rows eval5k  the shared 5k subset from common.eval_rows (default)
  --rows full    the whole test set (only runs that scored all of it)
-> printed table + results/compare_<rows>.csv
Run:  python -I code/compare.py
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd

from common import IDENTITIES, RESULTS, eval_rows, evaluate, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", choices=["eval5k", "full"], default="eval5k")
    args = ap.parse_args()
    test = load("test", ["comment_text", *IDENTITIES])
    rows = eval_rows(test) if args.rows == "eval5k" else test
    out = []
    for f in sorted((RESULTS / "scores").glob("*.parquet")):
        s = pd.read_parquet(f)
        s = s[s["split"] == "test"][["id", "score"]]
        m = rows.merge(s, on="id", how="inner")
        if len(m) < len(rows):
            continue  # this run did not score these rows
        e = evaluate(m, m["score"].to_numpy())
        out.append({"run": f.stem, "n": len(m), "final": e["final"], "auc": e["auc"],
                    "ap": e["ap"], "subgroup": e["pm_subgroup_auc"], "bpsn": e["pm_bpsn_auc"],
                    "bnsp": e["pm_bnsp_auc"]})
    df = pd.DataFrame(out).sort_values("final", ascending=False)
    df.to_csv(RESULTS / f"compare_{args.rows}.csv", index=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
