"""Figures and LaTeX tables for the report draft, built from the result logs.

Reads results/*.jsonl and results/compare_eval5k.csv (run code/compare.py first),
writes draft/figures/*.pdf (+ .png previews) and draft/tables/*.tex.
Re-run after new experiments so the draft numbers stay in sync with the logs.
Run:  python -I code/make_paper_assets.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import EVAL_IDENTITIES, IDENTITIES, RESULTS, ROOT, eval_rows, load

DRAFT = ROOT / "draft"
FIG, TAB = DRAFT / "figures", DRAFT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

# reference palette (dataviz skill, light mode); colour follows the model family
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.5, "lines.markersize": 4.5, "savefig.dpi": 300,
})
SHORT = {"male": "male", "female": "female", "homosexual_gay_or_lesbian": "gay/lesbian",
         "christian": "christian", "jewish": "jewish", "muslim": "muslim", "black": "black",
         "white": "white", "psychiatric_or_mental_illness": "psychiatric"}


def jl(name):
    return pd.read_json(RESULTS / f"{name}.jsonl", lines=True)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


def f3(x):
    return f"{x:.3f}"


base = jl("02_baselines")
cv = jl("02_baselines_cv")
bert = jl("03_distilbert")
llm = jl("04_llm")
cmp5k = pd.read_csv(RESULTS / "compare_eval5k.csv").set_index("run")

bert = bert[bert["seed"].fillna(0) == 0] if "seed" in bert else bert
bert["cfg"] = np.where(bert["mode"] == "lora", "lora" + bert["r"].fillna(0).astype(int).astype(str),
                       bert["mode"])
CFG = ["head", "lora1", "lora4", "lora8", "lora16", "full"]
CFG_LABEL = {"head": "Head only", "lora1": "LoRA $r{=}1$", "lora4": "LoRA $r{=}4$",
             "lora8": "LoRA $r{=}8$", "lora16": "LoRA $r{=}16$", "full": "Full fine-tune"}
bert = bert.drop_duplicates(["cfg", "frac"], keep="last").set_index(["cfg", "frac"])
bert["gap"] = bert["train_auc"] - bert["test_auc"]


def millions(n):
    return f"{n / 1e6:.2f}M" if n < 1e7 else f"{n / 1e6:.0f}M"


# ---------- Fig: complexity sweep ----------
fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9), constrained_layout=True)
x = np.arange(len(CFG))
ticks = ["head", "r1", "r4", "r8", "r16", "full"]
lr100 = base.set_index("run").loc["logreg_f1", "test_final"]
for ax, col, title in [(axes[0], "test_final", "(a) Test score"),
                       (axes[1], "gap", "(b) Train $-$ test AUC")]:
    for frac, color, marker, lab in [(0.01, BLUE, "o", "1%"), (0.1, ORANGE, "s", "10%")]:
        ys = [bert.loc[(c, frac), col] for c in CFG]
        ax.plot(x, ys, color=color, marker=marker, zorder=3)
        ax.annotate(lab, (x[-1], ys[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7, color=INK)
    ax.set_xticks(x, ticks, fontsize=7)
    ax.set_xlim(-0.3, len(CFG) - 0.2)
    ax.set_title(title, loc="left")
axes[0].axhline(lr100, color=INK2, lw=0.9, ls="--", zorder=2)
axes[0].set_ylabel("Final bias score")
axes[1].set_ylabel("AUC gap")
fig.supxlabel("Trained part of DistilBERT (LoRA rank $r$)", fontsize=7)
save(fig, "fig_complexity")

# ---------- Fig: labels vs score on eval5k ----------
N = {0.01: 18049, 0.1: 180488, 1.0: 1804874}
fig, ax = plt.subplots(figsize=(3.5, 2.05), constrained_layout=True)
series = [
    ("DistilBERT + LoRA $r{=}8$", BLUE, "o", [(N[f], cmp5k.loc[f"distilbert_lora_r8_f{f}_s0", "final"])
                                             for f in (0.01, 0.1)]),
    ("TF-IDF + LR", ORANGE, "s", [(N[f], cmp5k.loc[f"logreg_f{f:g}", "final"]) for f in (0.01, 0.1, 1.0)]),
]
shots = llm[llm["run"].str.contains("fewshot8") & llm["run"].str.contains("eval5k")]["test_final"]
zero = llm.set_index("run").loc["Qwen2.5-1.5B-Instruct_zeroshot_v2_test_eval5k", "test_final"]
series.append(("Qwen2.5-1.5B prompt", AQUA, "^", [(1, zero), (8, shots.mean())]))
series.append(("Naive Bayes", YELLOW, "D", [(N[f], cmp5k.loc[f"naive_bayes_f{f:g}", "final"])
                                             for f in (0.01, 0.1, 1.0)]))
for name, color, marker, pts in series:
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, marker=marker, zorder=3, label=name)
ax.errorbar([8], [shots.mean()], yerr=[shots.std()], color=AQUA, capsize=2, lw=1, zorder=3)
ax.set_xscale("log")
ax.set_xticks([1, 8, 1e2, 1e3, 1e4, 1e5, 1e6], ["0", "8", "100", "1k", "10k", "100k", "1M"])
ax.minorticks_off()
ax.set_xlabel("Labelled training comments")
ax.set_ylabel("Final bias score (eval5k)")
ax.legend(loc="upper left", fontsize=6.5, frameon=False)
save(fig, "fig_labels")

# ---------- Fig: per-identity BPSN on the full test set ----------
rows = {
    "TF-IDF + LR, 100%": (base.set_index("run").loc["logreg_f1"], ORANGE, "s"),
    "LoRA $r{=}8$, 10%": (bert.loc[("lora8", 0.1)], BLUE, "o"),
    "Qwen zero-shot": (llm.set_index("run").loc["Qwen2.5-1.5B-Instruct_zeroshot_test"], AQUA, "^"),
}
order = sorted(EVAL_IDENTITIES, key=lambda g: rows["TF-IDF + LR, 100%"][0][f"test_{g}.bpsn_auc"])
fig, ax = plt.subplots(figsize=(3.5, 2.2), constrained_layout=True)
yy = np.arange(len(order))
for name, (r, color, marker) in rows.items():
    ax.scatter([r[f"test_{g}.bpsn_auc"] for g in order], yy, color=color, marker=marker, s=18,
               zorder=3, label=name, edgecolors="white", linewidths=0.5)
ax.set_yticks(yy, [SHORT[g] for g in order])
ax.set_xlabel("BPSN AUC (higher = fewer false alarms on identity mentions)")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, fontsize=6.5, frameon=False,
          handletextpad=0.2, columnspacing=0.8)
save(fig, "fig_bpsn")

# ---------- Table: main results on the full private test set ----------
def row(name, labels, r):
    return (f"{name} & {labels} & {f3(r['test_auc'])} & {f3(r['test_pm_subgroup_auc'])} & "
            f"{f3(r['test_pm_bpsn_auc'])} & {f3(r['test_pm_bnsp_auc'])} & "
            f"\\textbf{{{f3(r['test_final'])}}} \\\\")


b = base.set_index("run")
lines = []
for model, label in [("naive_bayes", "Naive Bayes"), ("knn", "$k$NN (LSA)"), ("logreg", "TF-IDF + LR")]:
    for f, lab in [(0.01, "18k"), (0.1, "180k"), (1.0, "1.8M")]:
        lines.append(row(label, lab, b.loc[f"{model}_f{f:g}"]))
    lines.append("\\midrule")
for c in ["lora8", "full"]:
    for f, lab in [(0.01, "18k"), (0.1, "180k")]:
        lines.append(row("DistilBERT " + CFG_LABEL[c].replace("Full fine-tune", "full"), lab, bert.loc[(c, f)]))
lines.append("\\midrule")
lines.append(row("Qwen2.5-1.5B zero-shot", "0", llm.set_index("run").loc["Qwen2.5-1.5B-Instruct_zeroshot_test"]))
(TAB / "tab_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------- Table: complexity sweep ----------
lines = []
for c in CFG:
    a, t = bert.loc[(c, 0.01)], bert.loc[(c, 0.1)]
    lines.append(f"{CFG_LABEL[c]} & {millions(a['n_trainable'])} & {f3(a['test_final'])} & "
                 f"{f3(a['test_pm_bpsn_auc'])} & {f3(a['gap'])} & {f3(t['test_final'])} & "
                 f"{f3(t['test_pm_bpsn_auc'])} & {f3(t['gap'])} & {t['train_secs']:.0f} \\\\")
(TAB / "tab_complexity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------- Table: prompting on eval5k ----------
L = llm.set_index("run")
# "says Yes" share on the eval5k rows (the v1 run scored the whole test set)
ids5k = eval_rows(load("test", ["comment_text", *IDENTITIES]))[["id"]]


def says_yes(run):
    sc = pd.read_parquet(RESULTS / "scores" / f"{run}.parquet")
    return (ids5k.merge(sc[sc["split"] == "test"], on="id")["score"] > 0).mean()


p = [("Zero-shot, prompt v1", "0", cmp5k.loc["Qwen2.5-1.5B-Instruct_zeroshot_test"],
      says_yes("Qwen2.5-1.5B-Instruct_zeroshot_test")),
     ("Zero-shot, prompt v2", "0", cmp5k.loc["Qwen2.5-1.5B-Instruct_zeroshot_v2_test_eval5k"],
      says_yes("Qwen2.5-1.5B-Instruct_zeroshot_v2_test_eval5k"))]
fs = [r for r in cmp5k.index if "fewshot8" in r]
lines = [f"{n} & {lab} & {f3(r['auc'])} & {f3(r['bpsn'])} & {f3(r['final'])} & {100 * yes:.0f}\\% \\\\"
         for n, lab, r, yes in p]
m, s = cmp5k.loc[fs].mean(), cmp5k.loc[fs].std()
yes = L.loc[[r for r in L.index if "fewshot8" in r and "eval5k" in r], "says_yes_rate"]
lines.append(f"8-shot v2, 3 draws & 8 & {f3(m['auc'])} & {f3(m['bpsn'])} & "
             f"{f3(m['final'])}$\\pm${s['final']:.3f} & {100 * yes.min():.0f}--{100 * yes.max():.0f}\\% \\\\")
lines.append("\\midrule")
for n, run, lab in [("Naive Bayes", "naive_bayes_f0.01", "18k"),
                    ("DistilBERT LoRA $r{=}8$", "distilbert_lora_r8_f0.01_s0", "18k")]:
    r = cmp5k.loc[run]
    lines.append(f"{n} & {lab} & {f3(r['auc'])} & {f3(r['bpsn'])} & {f3(r['final'])} & -- \\\\")
(TAB / "tab_prompting.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# wrap the row files into complete tabulars (\input inside a tabular breaks \midrule)
HEADS = {'tab_main': '\\begin{tabular}{lrccccc}\n\\toprule\nModel & Labels & AUC & Sub & BPSN & BNSP & Final \\\\\n\\midrule\n', 'tab_complexity': '\\begin{tabular}{lrccc@{\\hspace{0.8em}}cccr}\n\\toprule\n & & \\multicolumn{3}{c}{1\\% (18k labels)} & \\multicolumn{3}{c}{10\\% (180k labels)} & \\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\nTrained & Params & Final & BPSN & Gap & Final & BPSN & Gap & Time \\\\\n\\midrule\n', 'tab_prompting': '\\begin{tabular}{lrcccc}\n\\toprule\nSetting & Labels & AUC & BPSN & Final & Yes \\\\\n\\midrule\n'}
for name, head in HEADS.items():
    f = TAB / f"{name}.tex"
    f.write_text("% generated by code/make_paper_assets.py\n" + head + f.read_text(encoding="utf-8")
                 + "\\bottomrule\n\\end{tabular}\n", encoding="utf-8")

# ---------- numbers quoted in the text ----------
cvs = cv.groupby("model")[["val_final", "val_auc"]].agg(["mean", "std"])
lr, nb = b.loc["logreg_f1"], b.loc["knn_f1"]
print("CV (10% subset, 10-fold x 5):\n", cvs.round(4))
print("LR 100% worst BPSN:", sorted(((round(lr[f'test_{g}.bpsn_auc'], 3), g) for g in EVAL_IDENTITIES))[:4])
print("kNN 100% BPSN white:", round(nb["test_white.bpsn_auc"], 3))
for c in ["lora8", "full"]:
    r = bert.loc[(c, 0.1)]
    print(c, "10% worst BPSN:", sorted(((round(r[f'test_{g}.bpsn_auc'], 3), g) for g in EVAL_IDENTITIES))[:3])
q = L.loc["Qwen2.5-1.5B-Instruct_zeroshot_test"]
print("Qwen full test:", {k: q[k] for k in ["test_final", "test_auc", "says_yes_rate", "recall_at_0",
                                             "false_pos_rate_at_0", "mean_yes_no_mass", "secs"]})
print("written:", sorted(p.name for p in FIG.iterdir()), sorted(p.name for p in TAB.iterdir()))
