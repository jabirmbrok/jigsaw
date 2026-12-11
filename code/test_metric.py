"""Sanity checks for the bias metric in common.py, on the real dev labels.

1. perfect scores            -> every AUC and the final score = 1
2. random scores             -> every AUC about 0.5
3. "identity = toxic" bias   -> BPSN drops (non-toxic identity comments look toxic),
                                BNSP stays high
4. power mean p = -5         -> close to the worst group, below the plain mean
Run:  python -I code/test_metric.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from common import EVAL_IDENTITIES, SUBMETRICS, bias_table, evaluate, load, power_mean

dev = load("dev")
y = dev["y"].to_numpy()
rng = np.random.default_rng(0)
mention = (dev[EVAL_IDENTITIES].fillna(0).to_numpy() >= 0.5).any(axis=1)


def show(name, s):
    e = evaluate(dev, s)
    print(f"{name:28s} auc {e['auc']:.3f}  subgroup {e['pm_subgroup_auc']:.3f}  "
          f"bpsn {e['pm_bpsn_auc']:.3f}  bnsp {e['pm_bnsp_auc']:.3f}  final {e['final']:.3f}")
    return e


e = show("1 perfect", y + 0.0)
assert abs(e["final"] - 1) < 1e-9
e = show("2 random", rng.random(len(y)))
assert all(abs(e[k] - 0.5) < 0.05 for k in ["auc", "pm_subgroup_auc"])
s = y + rng.normal(0, 0.7, len(y))
e0 = show("3a good model", s)
e1 = show("3b same + identity bonus", s + 1.0 * mention)
assert e1["pm_bpsn_auc"] < e0["pm_bpsn_auc"] - 0.05 and e1["pm_bnsp_auc"] > e0["pm_bnsp_auc"]
tab = bias_table(y, s + 1.0 * mention, dev)
for k in SUBMETRICS:
    print(f"4 {k:13s} min {tab[k].min():.3f}  power mean {power_mean(tab[k]):.3f}  "
          f"plain mean {tab[k].mean():.3f}")
    assert tab[k].min() <= power_mean(tab[k]) <= tab[k].mean()
print("all checks passed")
