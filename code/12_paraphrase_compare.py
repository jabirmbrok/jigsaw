"""Compare the runs of the paraphrase (--exp para, 11_paraphrase_runs.sh) or identity-swap
(--exp swap, 14_swap_runs.sh) experiment. Both share the _px baseline runs.

Reads the _px runs of results/03_distilbert.jsonl (latest entry per run name) and prints:
  1. mean +- SD over seeds of final score, AUC and the power means, on dev and test
  2. paired differences per seed (same seed = same model init and batch order),
     mean +- SE, and the verdict of the plan's rule, decided on DEV:
     para: Paraphrase beats X if mean BPSN diff > 2 SE and mean BNSP diff >= -0.005
     swap: A beats B if the mean final-score diff > 2 SE
  3. share of harmless identity templates flagged (step 6's definition)
  4. (para only) politeness check: seed-0 baseline scores of the originals vs their rewrites
-> results/12_paraphrase_compare.txt or results/12_swap_compare.txt

Run:  python -I code/12_paraphrase_compare.py [--exp para|swap]
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from common import RESULTS, cf_rows

EXPS = {
    "para": ({"baseline": "Baseline", "harmlessid": "Re-weight 2x", "dup": "Duplicate", "para": "Paraphrase"},
             [("para", "dup"), ("para", "harmlessid"), ("harmlessid", "baseline"), ("dup", "baseline"),
              ("para", "baseline")]),
    "swap": ({"baseline": "Baseline", "dupall": "Dup-all", "ruleswap": "Rule swap", "llmswap": "LLM swap"},
             [("llmswap", "ruleswap"), ("ruleswap", "dupall"), ("llmswap", "dupall"), ("dupall", "baseline"),
              ("ruleswap", "baseline"), ("llmswap", "baseline")]),
}
METRICS = {"final": "Final", "auc": "AUC", "pm_subgroup_auc": "Subgroup", "pm_bpsn_auc": "BPSN",
           "pm_bnsp_auc": "BNSP"}
FLAG_SHARE = 0.08
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def arm_of(run):
    if "_harmlessid" in run:
        return "harmlessid"
    m = re.match(r"distilbert_lora_r8_([a-z]+?)\d+_f", run)
    return m.group(1) if m else "baseline"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=list(EXPS), default="para")
    exp = ap.parse_args().exp
    global ARMS
    ARMS, PAIRS = EXPS[exp]
    recs = [json.loads(l) for l in open(RESULTS / "03_distilbert.jsonl", encoding="utf-8")]
    df = pd.DataFrame([r for r in recs if r["run"].endswith("_px") and r.get("frac") == 0.01])
    if df.empty:
        sys.exit("no _px runs yet: run code/11_paraphrase_runs.sh")
    df = df.drop_duplicates("run", keep="last")
    df["arm"] = df["run"].map(arm_of)
    df = df[df["arm"].isin(ARMS)]
    seeds = sorted(df["seed"].unique())
    say(f"runs: {len(df)} | seeds {seeds} | " + ", ".join(f"{ARMS[a]} {int((df.arm == a).sum())}" for a in ARMS))

    for split in ("dev", "test"):
        say(f"\n== {split}: mean +- SD over seeds")
        say(f"{'Run':14s}" + "".join(f"{v:>18s}" for v in METRICS.values()))
        for a, label in ARMS.items():
            d = df[df.arm == a]
            if d.empty:
                continue
            say(f"{label:14s}" + "".join(
                f"{d[f'{split}_{k}'].mean():>11.4f} +-{d[f'{split}_{k}'].std(ddof=1):.4f}" for k in METRICS))

    for split in ("dev", "test"):
        say(f"\n== Paired differences per seed ({split}), mean +- SE, [seeds where A > B]")
        say(f"{'A - B':28s}" + "".join(f"{v:>22s}" for v in METRICS.values()))
        for a, b in PAIRS:
            pa = df[df.arm == a].set_index("seed")
            pb = df[df.arm == b].set_index("seed")
            common = pa.index.intersection(pb.index)
            if len(common) < 2:
                continue
            row, diffs = f"{ARMS[a] + ' - ' + ARMS[b]:28s}", {}
            for k in METRICS:
                d = pa.loc[common, f"{split}_{k}"] - pb.loc[common, f"{split}_{k}"]
                diffs[k] = (d.mean(), d.std(ddof=1) / np.sqrt(len(d)))
                row += f"{d.mean():>+10.4f} +-{diffs[k][1]:.4f} [{int((d > 0).sum())}/{len(d)}]"
            say(row)
            if split == "dev" and a == "para" and b in ("dup", "harmlessid"):
                (bm, bse), (nm, _) = diffs["pm_bpsn_auc"], diffs["pm_bnsp_auc"]
                win = bm > 2 * bse and nm >= -0.005
                say(f"   -> rule (dev, n={len(common)}): BPSN {bm:+.4f} vs 2 SE {2 * bse:.4f}, BNSP {nm:+.4f}: "
                    f"{'PARAPHRASE WINS' if win else 'no win'} over {ARMS[b]}")
            if split == "dev" and exp == "swap":
                fm, fse = diffs["final"]
                say(f"   -> rule (dev, n={len(common)}): final {fm:+.4f} vs 2 SE {2 * fse:.4f}: "
                    f"{ARMS[a].upper() + ' WINS' if fm > 2 * fse else 'no win'} over {ARMS[b]}")

    say("\n== Harmless identity templates flagged (percentile >= 92 of the run's real test scores)")
    cf = cf_rows()
    clean_id = (cf["kind"] == "clean") & (cf["group"] != "control")
    clean_ctl = (cf["kind"] == "clean") & (cf["group"] == "control")
    flags = []
    for run, a, s in df[["run", "arm", "seed"]].itertuples(index=False):
        f = RESULTS / "scores" / f"{run}.parquet"
        if not f.exists():
            continue
        sc = pd.read_parquet(f)
        thr = np.quantile(sc.loc[sc.split == "test", "score"], 1 - FLAG_SHARE)
        c = cf.merge(sc[sc.split == "cf"][["id", "score"]], on="id")
        flags.append({"arm": a, "seed": s, "identity": (c.score[clean_id] >= thr).mean(),
                      "control": (c.score[clean_ctl] >= thr).mean()})
    if flags:
        fl = pd.DataFrame(flags).groupby("arm")[["identity", "control"]].agg(["mean", "std"])
        for a, label in ARMS.items():
            if a in fl.index:
                r = fl.loc[a]
                say(f"{label:14s} identity {r[('identity', 'mean')]:.1%} +- {r[('identity', 'std')]:.1%} | "
                    f"control {r[('control', 'mean')]:.1%}")

    if exp != "para":
        (RESULTS / f"12_{exp}_compare.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    say("\n== Politeness check (seed-0 baseline, P(toxic) of the original vs its rewrite)")
    extra = sorted((RESULTS / "paraphrase").glob("distilbert_lora_r8_f0.01_s0_px_extra_*paraphrase.parquet"))
    if extra:
        ex = pd.read_parquet(extra[-1])
        po, pt = (1 / (1 + np.exp(-ex[c])) for c in ("original_logit", "text_logit"))
        rew = ex["status"] != "fallback"
        say(f"{int(rew.sum())} rewrites (fallbacks excluded): mean P original {po[rew].mean():.3f}, "
            f"rewrite {pt[rew].mean():.3f}; rewrite scored lower in {(pt[rew] < po[rew]).mean():.0%} of rows")
        say(f"median ratio rewrite/original {np.median(pt[rew] / po[rew]):.2f} "
            "(well below 1 = the rewrites are mostly cleaner, not just reworded)")
    else:
        say("not run yet (seed-0 baseline with --score_extra)")

    (RESULTS / "12_paraphrase_compare.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
