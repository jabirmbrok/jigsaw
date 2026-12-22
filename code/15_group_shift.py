"""Per-group score shift: a post-processing fix for identity bias (no training).

Why: in the 1% baseline the scored groups are biased in opposite directions. white, black and
gay comments are over-flagged (low BPSN), christian and mental-illness comments under-flagged
(low BNSP). A global fix (re-weighting, paraphrases, swaps; experiments 10-14) pushes every
identity the same way, so it only trades BPSN for BNSP. Here each group gets its own shift.

Method: a comment that mentions group g by an identity word (common.IDENTITY_TERMS; the text
only, never the identity labels, so it works on new comments) gets score - b_g (logit units; a
comment naming several groups gets the sum). The 9 shifts are tuned on DEV to maximise the
final score (coordinate search: coarse grid, then finer steps); TEST is scored once.
Control: one shared shift b for every identity mention (the score-side version of a global fix).
Only runs whose scores are logits (the transformer runs) are used.
-> results/15_group_shift.csv (one row per run), summary in results/15_group_shift.txt

Run:  python -I code/15_group_shift.py
"""
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import EVAL_IDENTITIES, IDENTITY_TERMS, POWER, RESULTS, evaluate, load

CONFIGS = {  # name: score-file stems (one per seed)
    "DistilBERT LoRA r8, 1%": [f"distilbert_lora_r8_f0.01_s{s}_px" for s in range(5)],
    "DistilBERT LoRA r8, 10%": [f"distilbert_lora_r8_f0.1_s{s}" for s in range(3)],
    "DistilBERT LoRA r8, 100%": ["distilbert_lora_r8_f1_s0"],
    "DeBERTa LoRA r8, 100%": [f"deberta_lora_r8_f1_s{s}" for s in range(3)],
    "DeBERTa best recipe, 10%": [f"deberta_lora_r16_all_aux_lr0.0002_f0.1_s{s}_idweight" for s in range(3)],
    "DeBERTa best recipe, 100%": [f"deberta_lora_r16_all_aux_lr0.0002_f1_s{s}_idweight" for s in range(3)],
}
COARSE = np.round(np.arange(-2.0, 2.01, 0.25), 3)
FINE = np.round(np.arange(-0.3, 0.31, 0.05), 3)
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


class FastMetric:
    """The official final score (common.evaluate) with a rank-based AUC: fast enough for a search."""

    def __init__(self, df):
        self.y = df["y"].to_numpy().astype(bool)
        self.sets = [np.arange(len(df))]
        for g in EVAL_IDENTITIES:
            m = df[g].fillna(0).to_numpy() >= 0.5
            self.sets.append(np.flatnonzero(m))                                  # subgroup
            self.sets.append(np.flatnonzero((m & ~self.y) | (~m & self.y)))     # BPSN
            self.sets.append(np.flatnonzero((m & self.y) | (~m & ~self.y)))     # BNSP

    def auc(self, idx, s):
        y = self.y[idx]
        npos = y.sum()
        r = rankdata(s[idx])
        return (r[y].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos))

    def __call__(self, s):
        a = [self.auc(i, s) for i in self.sets]
        pm = [np.mean(np.array(a[1 + k::3]) ** POWER) ** (1 / POWER) for k in range(3)]
        return 0.25 * (a[0] + sum(pm))


def group_masks(texts):
    """(n, 9) bool: the text names group g by one of its identity words."""
    t = texts.fillna("")
    return np.column_stack([t.str.contains(r"\b(?:" + "|".join(re.escape(w) for w in IDENTITY_TERMS[g]) + r")\b",
                                           case=False, regex=True).to_numpy() for g in EVAL_IDENTITIES])


def search(metric, s, M, b0=None):
    """Coordinate search for the shifts b (one per column of M) that maximise metric(s - M @ b)."""
    b = np.zeros(M.shape[1]) if b0 is None else b0.copy()
    best = metric(s - M @ b)
    for grid in (COARSE, FINE, FINE / 5):
        for _ in range(2):
            improved = False
            for g in range(M.shape[1]):
                cands = grid if grid is COARSE else b[g] + grid
                for v in cands:
                    if v == b[g]:
                        continue
                    trial = b.copy()
                    trial[g] = v
                    f = metric(s - M @ trial)
                    if f > best + 1e-7:
                        best, b, improved = f, trial, True
            if not improved:
                break
    return b, best


G = {}  # per worker process: data, metrics and masks (set by init)


def init():
    cols = ["comment_text", *EVAL_IDENTITIES]
    G["sets"] = {sp: load(sp, cols) for sp in ("dev", "test")}
    G["metric"] = {sp: FastMetric(d) for sp, d in G["sets"].items()}
    G["M"] = {sp: group_masks(d["comment_text"]).astype(float) for sp, d in G["sets"].items()}
    G["A"] = {sp: G["M"][sp].any(axis=1, keepdims=True).astype(float) for sp in G["sets"]}


def run_one(cfg, stem):
    """Tune the global and per-group shifts of one run on dev; score dev and test."""
    sets, metric, M, A = G["sets"], G["metric"], G["M"], G["A"]
    t0 = time.time()
    sc = pd.read_parquet(RESULTS / "scores" / f"{stem}.parquet")
    s = {sp: sets[sp][["id"]].merge(sc[sc.split == sp], on="id", how="left")["score"].to_numpy(float)
         for sp in sets}
    assert not any(np.isnan(v).any() for v in s.values()), f"{stem}: scores missing for some rows"
    off = evaluate(sets["dev"], s["dev"])["final"]  # the fast metric must equal the official one
    assert abs(off - metric["dev"](s["dev"])) < 1e-4, (stem, off, metric["dev"](s["dev"]))
    b_glob, _ = search(metric["dev"], s["dev"], A["dev"])
    b_grp, _ = search(metric["dev"], s["dev"], M["dev"])
    r = {"config": cfg, "run": stem}
    for name, Mx, b in (("none", None, None), ("global", A, b_glob), ("group", M, b_grp)):
        for sp in sets:
            adj = s[sp] if b is None else s[sp] - Mx[sp] @ b
            ev = evaluate(sets[sp], adj)
            for k in ("final", "auc", "pm_subgroup_auc", "pm_bpsn_auc", "pm_bnsp_auc"):
                r[f"{sp}_{name}_{k}"] = ev[k]
    r["b_global"] = round(float(b_glob[0]), 3)
    for i, g in enumerate(EVAL_IDENTITIES):
        r[f"b_{g}"] = round(float(b_grp[i]), 3)
    r["secs"] = round(time.time() - t0)
    return r


def main():
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(c, st) for c, sts in CONFIGS.items() for st in sts
            if (RESULTS / "scores" / f"{st}.parquet").exists()]
    missing = [st for sts in CONFIGS.values() for st in sts if not (RESULTS / "scores" / f"{st}.parquet").exists()]
    if missing:
        say(f"missing score files, skipped: {missing}")
    init()
    M = G["M"]
    say("comments naming a group by an identity word (dev): "
        + ", ".join(f"{g.split('_')[0]} {int(M['dev'][:, i].sum())}" for i, g in enumerate(EVAL_IDENTITIES)))
    rows = []
    with ProcessPoolExecutor(max_workers=9, initializer=init) as ex:
        for r in ex.map(run_one, *zip(*jobs)):
            rows.append(r)
            say(f"{r['run']}: test final {r['test_none_final']:.4f} -> global {r['test_global_final']:.4f}, "
                f"per-group {r['test_group_final']:.4f} | dev {r['dev_none_final']:.4f} -> "
                f"{r['dev_group_final']:.4f} | {r['secs']}s")
            pd.DataFrame(rows).to_csv(RESULTS / "15_group_shift.csv", index=False)

    df = pd.DataFrame(rows)
    say("\n== Test, mean over seeds (gain = paired, same model before/after; [seeds with a gain])")
    say(f"{'Model':28s} {'n':>2s} {'none':>8s} {'global':>8s} {'gain':>16s} {'per-group':>10s} {'gain':>16s}"
        f" {'BPSN none->grp':>16s} {'BNSP none->grp':>16s}")
    for cfg, d in df.groupby("config", sort=False):
        gg, gp = d.test_global_final - d.test_none_final, d.test_group_final - d.test_none_final
        se = lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
        say(f"{cfg:28s} {len(d):>2d} {d.test_none_final.mean():8.4f} {d.test_global_final.mean():8.4f} "
            f"{gg.mean():+8.4f}+-{se(gg):.4f} {d.test_group_final.mean():10.4f} {gp.mean():+8.4f}+-{se(gp):.4f}"
            f"[{int((gp > 0).sum())}/{len(d)}] {d.test_none_pm_bpsn_auc.mean():.4f}->{d.test_group_pm_bpsn_auc.mean():.4f}"
            f" {d.test_none_pm_bnsp_auc.mean():.4f}->{d.test_group_pm_bnsp_auc.mean():.4f}")
    say("\n== Per-group shifts b (mean over seeds; > 0 = scores lowered = the group was over-flagged)")
    say(f"{'Model':28s}" + "".join(f"{g.split('_')[0][:9]:>10s}" for g in EVAL_IDENTITIES) + f"{'global':>10s}")
    for cfg, d in df.groupby("config", sort=False):
        say(f"{cfg:28s}" + "".join(f"{d[f'b_{g}'].mean():>10.2f}" for g in EVAL_IDENTITIES)
            + f"{d['b_global'].mean():>10.2f}")
    (RESULTS / "15_group_shift.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
