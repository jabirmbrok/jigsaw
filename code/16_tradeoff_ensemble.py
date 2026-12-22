"""Ensemble across the BPSN <-> BNSP trade-off (1% subset, no training).

Experiments 10-14 moved the model along one trade-off: Re-weight 2x raises BPSN and lowers BNSP,
Dup-all does the opposite. Does averaging one model from each side beat averaging two baselines?
Each ensemble = rank average of two runs with DIFFERENT seeds (s and s+1 mod 5), so every pair
type gets the same variance-reduction benefit; 5 ensembles per type, paired by s.
  Base+Base (control) | Reweight+Dupall | Para+LLMswap (the two LLM-generated runs)
Weights: equal; also a mixing weight w tuned on DEV (grid 0..1), test scored once.
Rule (dev): a pair type beats Base+Base if the mean paired final-score gain > 2 SE.
-> results/16_tradeoff_ensemble.txt

Run:  python -I code/16_tradeoff_ensemble.py
"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import EVAL_IDENTITIES, RESULTS, evaluate, load

gs = importlib.import_module("15_group_shift")  # FastMetric
RUN = {"base": "distilbert_lora_r8_f0.01_s{}_px", "reweight": "distilbert_lora_r8_f0.01_s{}_harmlessid_px",
       "dupall": "distilbert_lora_r8_dupall1514_f0.01_s{}_px", "para": "distilbert_lora_r8_para1268_f0.01_s{}_px",
       "llmswap": "distilbert_lora_r8_llmswap1514_f0.01_s{}_px"}
PAIRS = {"Base+Base": ("base", "base"), "Reweight+Dupall": ("reweight", "dupall"),
         "Dupall+Reweight": ("dupall", "reweight"), "Para+LLMswap": ("para", "llmswap")}
KEYS = ("final", "auc", "pm_subgroup_auc", "pm_bpsn_auc", "pm_bnsp_auc")
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def main():
    sets = {sp: load(sp, EVAL_IDENTITIES) for sp in ("dev", "test")}
    fast = gs.FastMetric(sets["dev"])
    cache = {}

    def ranks(kind, seed, sp):
        if (kind, seed) not in cache:
            sc = pd.read_parquet(RESULTS / "scores" / f"{RUN[kind].format(seed)}.parquet")
            cache[(kind, seed)] = {s: rankdata(sets[s][["id"]].merge(sc[sc.split == s], on="id")["score"]) / len(sets[s])
                                   for s in sets}
        return cache[(kind, seed)][sp]

    rows = []
    for name, (a, b) in PAIRS.items():
        for s in range(5):
            s2 = (s + 1) % 5
            ra = {sp: ranks(a, s, sp) for sp in sets}
            rb = {sp: ranks(b, s2, sp) for sp in sets}
            grid = np.round(np.arange(0, 1.01, 0.1), 2)
            w = max(grid, key=lambda w: fast(w * ra["dev"] + (1 - w) * rb["dev"]))
            r = {"pair": name, "s": s, "w_dev": w}
            for tag, ww in (("eq", 0.5), ("tuned", w)):
                for sp in sets:
                    ev = evaluate(sets[sp], ww * ra[sp] + (1 - ww) * rb[sp])
                    for k in KEYS:
                        r[f"{sp}_{tag}_{k}"] = ev[k]
            rows.append(r)
    # Reweight+Dupall and Dupall+Reweight differ only in which seed goes with which run type
    df = pd.DataFrame(rows)

    for tag in ("eq", "tuned"):
        for sp in ("dev", "test"):
            say(f"\n== {sp}, {'equal weights' if tag == 'eq' else 'mixing weight tuned on dev'}: mean +- SD over 5 ensembles")
            say(f"{'Pair':18s}" + "".join(f"{k.replace('pm_', '').replace('_auc', ''):>18s}" for k in KEYS))
            for name in PAIRS:
                d = df[df.pair == name]
                say(f"{name:18s}" + "".join(f"{d[f'{sp}_{tag}_{k}'].mean():>11.4f} +-{d[f'{sp}_{tag}_{k}'].std(ddof=1):.4f}"
                                            for k in KEYS))
            base = df[df.pair == "Base+Base"].set_index("s")
            for name in list(PAIRS)[1:]:
                d = df[df.pair == name].set_index("s")
                diff = d[f"{sp}_{tag}_final"] - base[f"{sp}_{tag}_final"]
                se = diff.std(ddof=1) / np.sqrt(len(diff))
                verdict = ("WINS" if diff.mean() > 2 * se else "no win") if sp == "dev" else ""
                say(f"   {name} - Base+Base: final {diff.mean():+.4f} +- {se:.4f} [{int((diff > 0).sum())}/5] {verdict}")
    say("\ndev-tuned mixing weight w (share of the first run): "
        + ", ".join(f"{n} {df[df.pair == n].w_dev.mean():.2f}" for n in PAIRS))

    say("\n== Single runs for reference (test final, mean over 5 seeds)")
    for kind, stem in RUN.items():
        recs = pd.read_json(RESULTS / "03_distilbert.jsonl", lines=True)
        v = recs[recs.run.isin([stem.format(s) for s in range(5)])].drop_duplicates("run", keep="last")
        say(f"  {kind:9s} final {v.test_final.mean():.4f}  BPSN {v.test_pm_bpsn_auc.mean():.4f}  "
            f"BNSP {v.test_pm_bnsp_auc.mean():.4f}")
    (RESULTS / "16_tradeoff_ensemble.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
