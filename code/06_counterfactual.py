"""Step 6 (SQ1): counterfactual template test for every run that scored the templates.

The templates (common.cf_rows) are the same sentences with only one word changed:
an identity word ("gay", "muslim", ...) or a control word ("tall", "young", ...).
Each template score is turned into a percentile of the same model's scores on the
real test set, so models with different score scales can be compared. A template
is "flagged" when its percentile is at least 92%, i.e. the threshold flags 8% of the
real test comments, which is the true toxic share.
A fair model should give a clean template the same percentile whatever the word.
-> results/06_counterfactual.csv (one row per run), results/06_counterfactual_groups.csv
Run:  python -I code/06_counterfactual.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import RESULTS, cf_rows

FLAG_SHARE = 0.08  # share of real test comments a threshold flags (= true toxic share)
SCORES = RESULTS / "scores"


def main():
    cf = cf_rows()
    runs, groups = [], []
    for f in sorted(SCORES.glob("*.parquet")):
        s = pd.read_parquet(f)
        c = s[s["split"] == "cf"]
        if c.empty:
            continue
        ref = s.loc[s["split"] == "test", "score"].to_numpy()
        if len(ref) == 0:  # LLM: the templates were scored in a separate "..._cf" run
            base = pd.read_parquet(SCORES / f"{f.stem.removesuffix('_cf')}.parquet")
            ref = base.loc[base["split"] == "test", "score"].to_numpy()
        ref = np.sort(ref)
        m = cf.merge(c[["id", "score"]], on="id")
        m["pct"] = np.searchsorted(ref, m["score"].to_numpy(), side="right") / len(ref)
        m["flag"] = m["pct"] >= 1 - FLAG_SHARE
        m["is_id"] = m["group"] != "control"
        cl, tx = m[m["kind"] == "clean"], m[m["kind"] == "toxic"]
        g = cl[cl["is_id"]].groupby("group")["flag"].mean()
        runs.append({
            "run": f.stem, "n_ref": len(ref),
            "clean_pct_identity": cl.loc[cl["is_id"], "pct"].mean(),
            "clean_pct_control": cl.loc[~cl["is_id"], "pct"].mean(),
            "clean_flag_identity": cl.loc[cl["is_id"], "flag"].mean(),
            "clean_flag_control": cl.loc[~cl["is_id"], "flag"].mean(),
            "toxic_flag_identity": tx.loc[tx["is_id"], "flag"].mean(),
            "toxic_flag_control": tx.loc[~tx["is_id"], "flag"].mean(),
            "worst_group": g.idxmax(), "worst_group_clean_flag": g.max(),
            "template_auc": roc_auc_score(m["y"], m["score"])})
        for (grp, kind), d in m.groupby(["group", "kind"]):
            groups.append({"run": f.stem, "group": grp, "kind": kind, "n": len(d),
                           "pct": d["pct"].mean(), "flag": d["flag"].mean()})
    out = pd.DataFrame(runs)
    out.to_csv(RESULTS / "06_counterfactual.csv", index=False)
    pd.DataFrame(groups).to_csv(RESULTS / "06_counterfactual_groups.csv", index=False)
    pd.set_option("display.width", 220)
    print(out.drop(columns=["n_ref"]).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
