# Team 7 – Jigsaw Unintended Bias in Toxicity Classification

ML final project, NTUST CS5087701, Fall 2026.
Data: Kaggle 2019 competition (https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification), CC0.

**Main question:** what does a beginner need to build a toxicity classifier that is accurate *and* not biased
against identity groups? Sub-questions: **SQ1** which signal do the models use and where do they fail on
identity groups, **SQ2** how much of a pretrained model must be trained, **SQ3** how many labels are needed.

## Best results

Test set = Kaggle private test (97,320 comments), scored with the official bias metric (final score).

| Rank | Model | Final score | Notes |
|---|---|---|---|
| 🥇 1 | Ensemble of 3 saved runs (rank average, weights chosen on dev) | **0.942** | 0.9421; only +0.0004 over rank 2; ~1 min on the CPU |
| 2 | DeBERTa-v3-base + LoRA r = 16 on every layer + auxiliary targets + identity weights, lr 2e-4, 100% of train | 0.942 | 0.9417, best single model; AUC 0.973, BPSN 0.936, 3.0 h of training, 1 seed |
| 3 | DeBERTa-v3-base + LoRA r = 8 (q, v), 100% of train | 0.935 | AUC 0.971, BPSN 0.909, 5.1 h of training, 1 seed |
| 4 | DeBERTa-v3-base, same recipe as rank 2, 10% of train | 0.932 | BPSN 0.928; 1 seed |
| 5 | DistilBERT + LoRA r = 8, 100% of train | 0.931 | AUC 0.968, BPSN 0.897, 29 min of training, 1 seed |
| 6 | DistilBERT full fine-tuning, 10% of train | 0.922 | mean of 3 seeds |
| 7 | DistilBERT + LoRA r = 8, 10% of train | 0.916 | mean of 3 seeds |
| – | TF-IDF + logistic regression + re-weighting, 100% of train | 0.898 | best classic model |
| – | Kaggle 1st place (ensemble) | 0.947 | our best is 0.005 below (Kaggle 10th place: 0.946) |

Least biased model: the rank-2 model (BPSN 0.936, the highest of all runs).

Key findings:
- **SQ1:** TF-IDF + LR gives a positive weight to 42 of 43 identity words and flags 32% of harmless template
  sentences with an identity word (0% with a neutral word such as "tall"). Re-weighting raises BPSN
  (LR 0.816 → 0.897, LoRA 0.880 → 0.928) but lowers BNSP, so the final score rises only a little. Masking
  identity words does not help: the bias moves to the mask word "person".
- **SQ2:** a frozen encoder is worse than TF-IDF + LR; LoRA r = 1 (18k extra parameters) gives the largest
  jump; full fine-tuning adds only +0.006 at 10% and overfits most with few labels.
- **SQ3:** LoRA on 1% of the labels (18k) nearly matches LR on all labels; more labels still help (0.931 with
  all). A 1.5B LLM without training scores 0.694; 8 examples in the prompt help (0.745 on eval5k), 32 do not.
- **Bigger backbone:** DeBERTa-v3-base (184M) scores below DistilBERT (66M) at 1% labels
  (0.881 vs 0.886), but above it at 10% (0.924 vs 0.916) and 100% (0.936 vs 0.931).
  At 100%, the BPSN means are 0.909 vs 0.897. The larger model needs more data and costs
  about 10× more training time at 100%.
- **DeBERTa results (private test, three seeds):** the best recipe (LoRA r = 16 on all linear layers,
  7 auxiliary targets and identity weights) scores 0.94167 ± 0.00036 on 100% labels and 0.93263 ± 0.00052
  on 10%. Standard LoRA r = 8 on 100% scores 0.93567 ± 0.00040. Values below are per-seed final scores:

  | Configuration | Seed 0 | Seed 1 | Seed 2 | Mean ± SD |
  |---|---:|---:|---:|---:|
  | Best recipe, 100% | 0.94171 | 0.94200 | 0.94129 | **0.94167 ± 0.00036** |
  | Standard LoRA r = 8, 100% | 0.93533 | 0.93557 | 0.93611 | **0.93567 ± 0.00040** |
  | Best recipe, 10% | 0.93212 | 0.93316 | 0.93261 | **0.93263 ± 0.00052** |
  | Standard LoRA r = 8, 10% | 0.92518 | 0.92388 | 0.92377 | **0.92428 ± 0.00078** |
  | Standard LoRA r = 8, 1% | 0.88427 | 0.87913 | 0.87918 | **0.88086 ± 0.00295** |

  At 100%, the recipe raises mean BPSN from 0.9093 to 0.9363 over standard r = 8, while its
  final score improves by 0.0060. Other DeBERTa ablations remain single-seed.
- **Ensemble:** with the stronger model in the pool, the dev-chosen blend adds only +0.0004 (0.9417 → 0.9421).
  Before that it added +0.002 (0.935 → 0.937): blending helps while the single models are weak in different
  places, here mostly BPSN.

- **Teacher-student (12-15):** a DeBERTa teacher trained on 10% of the labels (test 0.932) scores every train
  comment; a DistilBERT LoRA r = 8 student trained on 100% of the comments (true label on the teacher's 10%,
  the teacher's probability on the other 90%) gets **0.930**, equal to the same student on 100% true labels
  (0.931) with 10× fewer labels, 2.8× fewer parameters than the teacher and 4× faster scoring. It also copies the
  teacher's bias profile (BPSN 0.926 vs 0.897, BNSP 0.949 vs 0.968). 1 seed; teacher logits in
  `results/teacher/` (code: `03_distilbert.py --save_train_scores`, `--teacher ... --keep_true 0.1`).
- **Qwen supervised fine-tuning (12-18):** Qwen3.5-4B NF4 QLoRA (r = 16 on q/v), one epoch on 1%
  of labels (about 18k comments), across 3 seeds on the same shared eval5k subset:

  | Seed | Final | AUC | BPSN | BNSP |
  |---:|---:|---:|---:|---:|
  | 0 | 0.8758 | 0.9161 | 0.8553 | 0.9072 |
  | 1 | 0.8854 | 0.9235 | 0.8673 | 0.9101 |
  | 2 | 0.8735 | 0.9184 | 0.8360 | 0.9102 |
  | Mean ± SD | **0.8782 ± 0.0063** | 0.9194 ± 0.0038 | 0.8529 ± 0.0158 | 0.9092 ± 0.0017 |

  Mean exceeds DistilBERT LoRA 1% (0.8672 over 3 seeds) by 0.011, and Qwen zero-shot 4B (0.7964) by
  0.082. Dev final scores: 0.8845 / 0.8907 / 0.8719. It is a promising but modest gain over DistilBERT,
  especially given BPSN variability across seeds. Script: `code/08_qwen35_qlora.py`; adapters:
  `results/qwen35_4b_qlora1*/`.
- **Newer LLM experiments (eval5k, 5,000 comments; Qwen3.5 NF4 4-bit):**

  | Model | Shots | Final | AUC | BPSN | Says Yes |
  |---|---:|---:|---:|---:|---:|
  | Qwen3.5-2B bf16 | 0 | 0.747 | 0.790 | 0.696 | 89% |
  | Qwen3.5-2B 4-bit | 0 | 0.754 | 0.798 | 0.693 | 78% |
  | Qwen3.5-4B 4-bit | 0 | **0.796** | 0.831 | 0.756 | 26% |
  | Qwen3.5-4B 4-bit | 8, mean of 3 draws | 0.793 ± 0.006 | 0.835 | 0.750 | 27–36% |
  | Qwen3.5-9B 4-bit | 0 | 0.782 | 0.816 | 0.757 | 42% |
  | Qwen3.5-9B 4-bit | 8, mean of 3 draws | 0.788 ± 0.009 | 0.830 | 0.753 | 45–48% |

  The true toxic share is 12.5%. Qwen3.5-4B is the best prompted model: it beats NB trained on 1% labels
  (0.778), but remains below supervised LoRA on 1% (0.870). Eight examples do not improve its final score.
  Increasing to 9B does not improve over 4B; it overpredicts toxicity and runs at 5.2 comments/s zero-shot
  and 1.6/s with 8 shots on this 8 GB GPU. CPU offload was needed for the 9B run. The 2B 4-bit result is
  close to its bf16 result, suggesting quantization did not materially reduce its score.
- **LLM augmentation vs simple controls (12-22, 1% labels, 5 seeds):** Qwen3.5-4B paraphrases of the
  harmless identity comments score the same as exact copies or a training weight of 2 (test 0.8860 vs
  0.8855 / 0.8851; baseline 0.8871), and LLM identity swaps score the same as a word-replacement rule
  (0.8883 vs 0.8882). Every variant only trades BPSN for BNSP. The reason: at 1% the groups are biased in
  opposite directions (white, black, gay over-flagged; christian, mental illness under-flagged), so a fix
  applied to all identities helps some groups and hurts others. A per-group score shift tuned on dev gives
  +0.0016 at 1% (5/5 seeds); with ≥ 10% labels the bias points the same way for all groups and one global
  shift gives +0.002 to +0.003 on plain LoRA models, but only +0.0002 on the best model, whose identity
  weights already correct it. Details in the last section.

## Folder layout

```
data/jigsaw/       Kaggle CSVs as downloaded (not in git; ~2.4 GB)
data/processed/    parquet copies + splits.parquet (made by steps 0 and 1)
code/              all scripts; common.py is shared by everyone
results/           *.txt summaries, *.jsonl logs (one JSON line per run), scores/
```

## Setup

Python 3.14, then
`pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126` and
`pip install -r requirements.txt`. Tested on an RTX 4060 (8 GB).

Download the Kaggle data (log in, accept the competition rules, "Download All") and
unzip it into `data/jigsaw/`, then run steps 0 and 1 below.

## Run order

| Step | Script | What it does | Time |
|---|---|---|---|
| 0 | `code/00_data_overview.py` | reads the CSVs, writes parquet copies and `results/00_data_overview.txt` | ~3 min |
| 1 | `code/01_make_splits.py` | shared subsets and CV folds → `data/processed/splits.parquet` | ~1 min |
| – | `code/test_metric.py` | sanity checks for the metric | ~10 s |
| 2 | `code/02_baselines.py` | naive Bayes, kNN, logistic regression (guideline D) | ~20 min |
| 2 | `code/02_baselines.py --mode cv` | 10-fold × 5 repeats on the 10% subset (guideline A) | ~20 min |
| 3 | `code/03_distilbert.py` | DistilBERT with LoRA / full / head-only training (`--seed`, `--soft`, `--mitigate mask/reweight`); also scores the counterfactual templates | 1–7 min per run at 10%, ~35 min at 100% |
| 3 | `code/03_distilbert.py --model deberta --accum 2` | the same with DeBERTa-v3-base (184M) → `results/03_deberta.jsonl`; `--accum 2` splits each batch of 32 into two of 16 so it fits in 8 GB. Best recipe: `--targets all --r 16 --aux --mitigate idweight --lr 2e-4` (LoRA on every linear layer, auxiliary targets, identity weights). `--max_ram 90` (default) stops a run when system RAM stays above 90% | ~16 min at 10%, 3–5 h at 100%; ~3.3 GB of RAM at 10% |
| 4 | `code/04_llm_prompting.py` | zero-/few-shot Qwen scoring (`--rows eval5k` for the 5k subset, `--rows cf` for the templates) | 1 s–30 min |
| 5 | `code/05_identity_lr.py` | SQ1: LR weights of identity words, LR with masking / re-weighting | ~8 min |
| 6 | `code/06_counterfactual.py` | SQ1: template test for every run that scored the templates | ~10 s |
| 7 | `code/07_ensemble.py` | ensembles of saved runs: weights chosen on dev only (greedy selection), test scored once; rebuilds `results/07_ensemble.jsonl` each time, so rerun it after new runs | ~1 min (CPU) |
| – | `code/compare.py` | every saved run on the same rows (eval5k) | ~1 min |
| – | `code/make_paper_assets.py` | figures + tables for the report draft (`draft/`); run `compare.py` and step 6 first | ~1 min |
| 10 | `code/10_paraphrase.py` | Qwen3.5-4B (bf16) rewrite of each harmless identity comment in the 1% subset + exact-copy control CSV (`--limit 50` pilot, `--redo_fallbacks`) | ~1 h for 1,268 rows (RTX 4080) |
| 11 | `code/11_paraphrase_runs.sh` | Baseline / Re-weight 2× (`--mitigate harmlessid`) / Duplicate / Paraphrase × 5 seeds at 1%; run names end in `_px` | ~25 min |
| 12 | `code/12_paraphrase_compare.py [--exp swap]` | paired comparison over seeds (decided on dev), template test, politeness check | ~1 min |
| 13 | `code/13_identity_swap.py` | identity swaps of the 1,514 identity comments in the 1% subset: LLM, word-replacement rule, and copy control CSVs | ~1 h |
| 14 | `code/14_swap_runs.sh` | Dup-all / Rule swap / LLM swap × 5 seeds at 1% (reuses the `_px` baselines) | ~18 min |
| 15 | `code/15_group_shift.py` | per-group and global score shift tuned on dev, applied to 18 saved runs (1% to 100%) | ~10 min (CPU) |
| 16 | `code/16_tradeoff_ensemble.py` | rank-average ensembles of a BPSN-leaning and a BNSP-leaning run vs two baselines | ~1 min (CPU) |

Report draft: `draft/main.tex` (IEEE conference, IEEEtran, 5 pages; the guideline asks for fewer than six pages
including references). Build in `draft/` with `pdflatex main`, `bibtex main`, `pdflatex main`, `pdflatex main`
(or upload the folder to Overleaf). `draft/figures/fig_complexity.*` and `draft/tables/tab_prompting.tex` are
not in the report (no space) but can go on the slides.

## Shared rules (so all results can be compared)

- **Label:** toxic = `toxicity >= 0.5` (`target` was renamed to `toxicity`).
- **Sets:** `load("train")`, `load("dev")` = Kaggle public test, `load("test")` = Kaggle private test (the leaderboard set). Tune on dev only and report test.
- **Subsets:** `subset(train, 0.01 / 0.1 / 1.0)`. They are nested (1% ⊂ 10% ⊂ 100%), so learning curves use the same rows.
- **Folds:** `fold_r0 … fold_r4` (10 folds each). Identical texts always share a fold.
- **Metric:** `evaluate(df, scores)` returns overall AUC, AP, the three power means (p = −5), the final Kaggle score, and per-identity values. Formula and sources are in the docstring of `common.py`. Kaggle 1st place on the private test: **0.94734**.
- **Logging:** `log_result("<file>", record, scores=...)` appends to `results/<file>.jsonl`. Use your own file name per experiment.
- **Identity words (SQ1):** `IDENTITY_TERMS` (43 words for the 9 scored groups), `mask_identities()`, `bpsn_weights()` and the 252 counterfactual templates `cf_rows()` (ids are negative; scores are saved with split `cf`).

## All results (test = Kaggle private test, final score)

| Model | 1% train | 10% train | 100% train |
|---|---|---|---|
| Naive Bayes (TF-IDF, α = 0.1) | 0.747 | 0.803 | 0.826 |
| kNN (TF-IDF → LSA 256, k = 1000) | 0.640 | 0.651 | 0.649 |
| Logistic regression (TF-IDF, C = 4) | 0.808 | 0.868 | 0.889 |
| DistilBERT + LoRA r = 8 (1 epoch; 1%/10% = mean of 3 seeds, 100% = seed 0) | 0.886 | 0.916 | **0.931** |
| DistilBERT full fine-tuning (mean of 3 seeds) | 0.890 | 0.922 | – |
| DeBERTa-v3-base + LoRA r = 8 (seed 0) | 0.884 | 0.925 | 0.935 |
| DeBERTa-v3-base, LoRA r = 16 all layers + aux + idweight, lr 2e-4 (seed 0) | | 0.932 | **0.942** |
| Ensemble (step 7, see below) | | | **0.942** |
| Qwen2.5-1.5B zero-shot (0 labels) | | | 0.694 |
| Kaggle 1st place | | | 0.947 |

CV 10-fold × 5 on the 10% subset: LR 0.8625 ± 0.0119, NB 0.8029 ± 0.0128.
DistilBERT LoRA r = 8 on 100%: AUC 0.968, BPSN 0.897, train−test AUC gap 0.003, 29 min of training.
DeBERTa LoRA r = 8 on 100%: AUC 0.971, BPSN 0.909, train−test AUC gap 0.004, 5.1 h of training (the speed
fell 2.6× after the first 11 min; at the 10% run's speed it would take ~2 h).

### DeBERTa variants (10% of train, seed 0; test = private)

| Variant | LoRA params | Dev | Test | Subgroup | BPSN | BNSP | Train−test AUC gap |
|---|---|---|---|---|---|---|---|
| LoRA r = 8 on q, v (baseline) | 0.29M | 0.9250 | 0.9252 | 0.876 | 0.905 | 0.956 | 0.005 |
| + auxiliary targets (`--aux`) | 0.29M | 0.9272 | 0.9258 | 0.875 | 0.905 | 0.958 | 0.006 |
| + identity weights (`--mitigate idweight`) | 0.29M | 0.9280 | 0.9253 | 0.872 | 0.928 | 0.939 | 0.006 |
| + both | 0.29M | 0.9286 | 0.9276 | 0.875 | 0.928 | 0.943 | 0.007 |
| LoRA r = 16 on every linear layer (`--targets all`) | 2.65M | 0.9305 | 0.9300 | 0.885 | 0.901 | 0.966 | 0.010 |
| all layers r = 16 + both, lr 5e-4 | 2.65M | 0.9318 | 0.9322 | 0.882 | 0.930 | 0.950 | 0.010 |
| all layers r = 16 + both, lr 2e-4 | 2.65M | 0.9326 | 0.9321 | 0.884 | 0.928 | 0.951 | 0.008 |
| **same, 100% of train** | 2.65M | 0.9423 | **0.9417** | 0.898 | 0.936 | 0.960 | 0.005 |

Identity weights (Kaggle-kernel style: background negative 1, background positive 2, identity comment 3, mean 1)
trade BNSP for BPSN; auxiliary targets add a little everywhere; more LoRA parameters raise AUC and BNSP. The
first 100% run of the combination at lr 5e-4 diverged after ~10k of 56k steps (loss 0.35 → 0.58, every
comment gets the same score) and was discarded; at lr 2e-4 the loss stayed at ~0.27.

### Ensemble (step 7)

Every choice is made on dev (Kaggle public test); test (private) is scored once. Pool: 20 runs scored on all of
dev and test (transformers trained on ≥ 10%, LR, NB). Greedy selection with replacement, 12 steps.
"DeBERTa best" = LoRA r = 16 on every layer + aux + idweight, lr 2e-4, 100%.

| Blend | Members (weight) | AUC | Subgroup | BPSN | BNSP | Final |
|---|---|---|---|---|---|---|
| Best single (DeBERTa best) | – | 0.9732 | 0.898 | 0.936 | 0.960 | 0.9417 |
| Top 3 on dev, equal weights, rank average | DeBERTa best, DeBERTa r = 8 100%, DeBERTa best recipe 10% (1/3 each) | 0.9722 | 0.896 | 0.928 | 0.962 | 0.9397 |
| **Greedy, rank average** | DeBERTa best (0.83), DeBERTa r = 8 100% (0.08), DistilBERT LoRA 100% (0.08) | 0.9737 | 0.899 | 0.933 | 0.963 | **0.9421** |
| Greedy, power 3.5 (Kaggle 2nd-place blend) | same members and weights | 0.9736 | 0.898 | 0.933 | 0.962 | 0.9416 |

Dev scores of the same blends: 0.9405 / 0.9425 / 0.9427 (best single 0.9423). The gain over the best single
model is now within noise. Earlier pools: with DeBERTa r = 8 100% as the best single model (0.9353) the greedy
blend scored 0.9372 (DeBERTa 100% 0.8, DistilBERT LoRA 100% 0.1, LoRA 10% reweight s2 0.1); before that 0.9336.

### SQ1: identity bias (signal, templates, mitigation)

`results/05_lr_top_features.txt`: 42 of 43 identity words have a positive LR weight, 28 are in the top 1,000 of 300k features (gay rank 41, blacks 50, white 66, black 73, muslim 112).

| Model | Fix | AUC | BPSN | BNSP | Final | Harmless identity templates flagged | Control templates flagged |
|---|---|---|---|---|---|---|---|
| TF-IDF + LR, 100% | none | 0.946 | 0.816 | 0.958 | 0.889 | 32% | 0% |
| TF-IDF + LR, 100% | mask | 0.948 | 0.845 | 0.947 | 0.890 | 50% | 0% |
| TF-IDF + LR, 100% | reweight | 0.945 | 0.897 | 0.912 | 0.898 | 16% | 0% |
| LoRA r = 8, 10% (seeds 1, 2) | none | 0.958 | 0.880 | 0.957 | 0.916 | 24% | 0% |
| LoRA r = 8, 10% (seeds 1, 2) | mask | 0.956 | 0.882 | 0.948 | 0.907 | 8% | 0% |
| LoRA r = 8, 10% (seeds 1, 2) | reweight | 0.954 | 0.928 | 0.924 | 0.917 | 7% | 0% |
| Qwen zero-shot | none | 0.733 | 0.657 | 0.730 | 0.694 | 0% | 0% |

Flagged = template percentile ≥ 92 among the model's real test scores (the threshold that flags 8% of real comments). Head-only DistilBERT and Qwen flag no template (template AUC ≈ 1.0) but have the lowest real BPSN, so the template test and the real-data metric measure different things.

### SQ2: how much of DistilBERT must be trained? (test final, 1 epoch, mean of seeds 0–2)

| Trained part | Trainable params | 1% train | 10% train | Train−test AUC gap (1% / 10%) |
|---|---|---|---|---|
| Head only (encoder frozen) | 591k | 0.794 | 0.817 | 0.004 / 0.004 |
| LoRA r = 1 + head | 610k | 0.859 | 0.910 | 0.004 / 0.003 |
| LoRA r = 4 + head | 665k | 0.881 | 0.915 | 0.006 / 0.004 |
| LoRA r = 8 + head | 739k | 0.886 | 0.916 | 0.008 / 0.004 |
| LoRA r = 16 + head | 886k | 0.890 | 0.917 | 0.011 / 0.006 |
| Full fine-tuning | 67.0M | 0.890 | 0.922 | 0.023 / 0.014 |

Std of the final score over seeds ≤ 0.007. Median training time at 10%: head 84 s, LoRA ~200 s, full 390 s.

### SQ3: labels

Soft labels (train on the annotator fraction, LoRA r = 8, seeds 0–1): AUC 0.934 → 0.938 (1%) and 0.958 → 0.960 (10%), BPSN 0.871 → 0.838 and 0.878 → 0.870, final unchanged (0.888 → 0.887, 0.916 → 0.917). Harmless comments that mention an identity have twice the toxic fraction of other harmless comments (0.113 vs 0.053), which soft labels pass on to the model.

Generated augmentation pilot: Qwen3.5-9B produced balanced identity-mentioned toxic comments. After manual review, 45 were retained (5 per identity) and appended to the same 1% training subset (18,049 → 18,094 rows). DistilBERT LoRA r = 8, one epoch, seeds 0–2:

| Metric (private test) | No augmentation | +45 generated toxic comments | Difference |
|---|---:|---:|---:|
| Final Jigsaw score | 0.88645 ± 0.00197 | 0.88703 ± 0.00139 | +0.00058 |
| Overall AUC | 0.93402 ± 0.00028 | 0.93446 ± 0.00074 | +0.00045 |
| Power mean: subgroup AUC | 0.82540 ± 0.00602 | 0.83151 ± 0.00103 | +0.00611 |
| Power mean: BPSN AUC | 0.87236 ± 0.00798 | 0.85812 ± 0.00646 | −0.01424 |
| Power mean: BNSP AUC | 0.91400 ± 0.00665 | 0.92402 ± 0.00401 | +0.01002 |

The overall score barely changed. The synthetic toxic examples improved subgroup and BNSP AUC but lowered BPSN AUC, so this is a trade-off rather than a clear win. Since the augmentation contains only toxic comments mentioning identities, it may teach the model that identity terms predict toxicity. See `results/augmentation/qwen35_9b_identity_balanced_toxic_5_each.csv`; run logs and per-comment predictions are in `results/03_distilbert.jsonl` and `results/scores/`.

A separate balanced generative batch was reviewed (45 toxic + 45 non-toxic, 5 of each per identity) and tested with the same setup and seeds:

| Metric (private test) | No augmentation | +45 toxic | +45 toxic + 45 non-toxic | +90 toxic + 90 non-toxic |
|---|---:|---:|---:|---:|
| Final Jigsaw score | 0.88645 ± 0.00197 | 0.88703 ± 0.00139 | 0.88346 ± 0.00202 | 0.88620 ± 0.00075 |
| Overall AUC | 0.93402 ± 0.00028 | 0.93446 ± 0.00074 | 0.93410 ± 0.00007 | 0.93467 ± 0.00106 |
| Power mean: subgroup AUC | 0.82540 ± 0.00602 | 0.83151 ± 0.00103 | 0.82471 ± 0.00216 | 0.82719 ± 0.00121 |
| Power mean: BPSN AUC | 0.87236 ± 0.00798 | 0.85812 ± 0.00646 | 0.85581 ± 0.01290 | 0.86495 ± 0.01054 |
| Power mean: BNSP AUC | 0.91400 ± 0.00665 | 0.92402 ± 0.00401 | 0.91923 ± 0.00355 | 0.91801 ± 0.00593 |

The +90 balanced synthetic batch performs worse than the baseline on the final score and BPSN. Combining the old and new balanced batches (180 examples) nearly matches baseline, but BPSN is still lower (0.865 vs 0.872). These pilots do not support keeping this augmentation recipe for the final model. The raw first balanced generation contained mislabeled non-toxic comments, so it was rejected; reviewed batches are `results/augmentation/qwen35_9b_identity_balanced_reviewed90.csv` and `results/augmentation/qwen35_9b_identity_balanced_old_plus_new180.csv`.

Full-data augmentation comparison (one seed, same reviewed +180 balanced rows):

| Model | Fraction | Baseline test | +180 test | Change |
|---|---:|---:|---:|---:|
| DistilBERT LoRA r = 8 | 100% | 0.93059 | 0.92917 | −0.00142 |
| DeBERTa LoRA r = 8 | 100% | 0.93533 | 0.93598 | +0.00065 |
| DeBERTa best recipe (r = 16, all targets, aux + identity weights) | 10% | 0.93212 | 0.93164 | −0.00048 |
| DeBERTa best recipe (r = 16, all targets, aux + identity weights) | 100% | 0.94171 | 0.94224 | +0.00053 |

Synthetic rows train the main toxicity target. Auxiliary losses are masked for synthetic rows because subtype labels were not validated. Thus, augmentation is a small, mixed effect across single models rather than a consistent gain.

Matched ensemble comparison uses the previous three DeBERTa runs and their +180 counterparts. Greedy rank averaging selected 5/11 weight for the best recipe with augmentation, 5/11 for the original 100% best recipe, and 1/11 for original DeBERTa r = 8; it selected neither the 10% recipe nor augmented r = 8. This blend scored **0.94266** on private test (dev 0.94315), versus 0.9421 for the earlier equal-weight ensemble. Greedy power averaging scored 0.94256. Weights were selected on dev; test scores are reported for comparison.

Slow models: shared 5k subset (`eval_rows()`, compare with `code/compare.py`). Half of the 5k test rows mention one of the 9 identities, so numbers here are lower than on the full test and only compare with each other.

| Model | Labels used | Final (eval5k) | AUC |
|---|---|---|---|
| Qwen2.5-1.5B zero-shot, prompt v1 | 0 | 0.680 | 0.712 |
| Qwen2.5-1.5B zero-shot, prompt v2 | 0 | 0.709 | 0.734 |
| Qwen2.5-1.5B 8-shot, prompt v2 (3 draws) | 8 | 0.745 ± 0.005 | 0.775 ± 0.005 |
| Qwen2.5-1.5B 32-shot, prompt v2 (1 draw, 1,924 tokens, 22 min) | 32 | 0.736 | 0.772 |
| Naive Bayes | 18k | 0.778 | 0.786 |
| DistilBERT + LoRA r = 8 (3 seeds) | 18k | 0.867 | 0.903 |
| Logistic regression | 1.8M | 0.881 | 0.922 |
| DistilBERT + LoRA r = 8 (3 seeds) | 180k | 0.905 | 0.938 |
| DistilBERT + LoRA r = 8 | 1.8M | 0.923 | 0.952 |

### LLM augmentation vs simple controls, and score shifts (12-22)

Question: can an LLM generate training data that reduces identity bias? Setup for every run below:
DistilBERT + LoRA r = 8, 1 epoch, the 1% subset, seeds 0-4 (5 seeds, because BPSN varies by about ±0.01
between seeds at 1%), all run on an RTX 4080 (16 GB; the earlier 1% runs used a 4060, so the baseline was
rerun). Run names end in `_px`; logs in `results/03_distilbert.jsonl`. Each LLM run has a control that adds
the same rows without the LLM, so the LLM's own contribution can be measured. Decisions use paired
differences on dev (same seed, same initialization and batch order): A beats B if the mean gain is more
than 2 standard errors. Test is reported once.

**Baseline per group (dev, 1%, mean of 5 seeds).** The groups are biased in opposite directions:

| Group | Subgroup | BPSN | BNSP | |
|---|---:|---:|---:|---|
| white | 0.810 | **0.809** | 0.944 | over-flagged |
| black | 0.792 | **0.831** | 0.929 | over-flagged |
| homosexual / gay / lesbian | 0.800 | **0.847** | 0.922 | over-flagged |
| muslim | 0.811 | 0.888 | **0.899** | slightly under-flagged |
| christian | 0.890 | 0.929 | **0.903** | under-flagged |
| psychiatric / mental illness | 0.820 | 0.909 | **0.879** | under-flagged |

**1. Paraphrases of harmless identity comments** (`10`-`12`). Target rows: toxicity < 0.5, an identity label
≥ 0.5 and an identity word in the text (1,268 of the 18,049 rows). Qwen3.5-4B rewrote each one, keeping the
meaning, tone and identity group; rewrites that were near-copies (word similarity ≥ 0.9), lost the identity
group or changed the length by more than 50% were retried once, then replaced by the original text
(26 rows, 2%). The baseline model scores the rewrites slightly more toxic than the originals (mean
P(toxic) 0.097 vs 0.080), so they are not cleaned-up versions. Manual check of 50 rewrites (20 borderline):
`results/paraphrase/check_sheet_50.xlsx`, **pending**.

| Run (test, mean ± SD over 5 seeds) | Training data | Final | AUC | BPSN | BNSP | Harmless templates flagged |
|---|---|---:|---:|---:|---:|---:|
| Baseline | 1% | 0.8871 ± 0.0019 | 0.9342 | 0.8683 ± 0.0102 | 0.9176 | 5.3% |
| Re-weight 2× | target rows weighted 2 | 0.8851 ± 0.0016 | 0.9315 | 0.8953 | 0.8910 | 0.7% |
| Duplicate | + exact copy of each target row | 0.8855 ± 0.0018 | 0.9317 | 0.8972 | 0.8904 | 1.0% |
| Paraphrase | + LLM rewrite of each target row | 0.8860 ± 0.0024 | 0.9319 | 0.8982 | 0.8911 | 1.2% |

Paraphrase − Duplicate on dev: BPSN +0.0011 ± 0.0022 (3/5 seeds), needed > 0.0044: no win; Paraphrase −
Re-weight: BPSN +0.0020 ± 0.0036, no win. All three raise BPSN by about +0.03 and lower BNSP by about as
much; the gain comes from the extra weight on these comments, not from the new wording.

**2. Identity swaps** (`13`, `14`, `12 --exp swap`). All 1,514 identity comments (1,268 harmless, 246 toxic)
get a copy with the identity changed within its category (men ↔ women, Black ↔ White, Christian → Muslim →
Jewish in a random direction, gay → straight, mental → physical illness), label kept. The rule and the LLM
get the same target identities per row. Qwen3.5-4B made the swap in 1,387 rows; 127 (8%) failed the checks
twice and use the rule version; 47% of the LLM rows are word-for-word equal to the rule version (the LLM
mostly adds pronoun fixes, and sometimes changes more than asked, e.g. "republicans" → "democrats").

| Run (test, mean ± SD over 5 seeds) | Training data | Final | AUC | BPSN | BNSP | Harmless templates flagged |
|---|---|---:|---:|---:|---:|---:|
| Baseline | 1% | 0.8871 ± 0.0019 | 0.9342 | 0.8683 | 0.9176 | 5.3% |
| Dup-all | + exact copies of the 1,514 rows | 0.8876 ± 0.0009 | 0.9357 | 0.8564 | 0.9264 | 12.0% |
| Rule swap | + word-replacement swaps | 0.8882 ± 0.0014 | 0.9356 | 0.8616 | 0.9242 | 8.7% |
| LLM swap | + LLM swaps | 0.8883 ± 0.0015 | 0.9351 | 0.8637 | 0.9227 | 9.5% |

On dev: LLM swap − Rule swap final −0.0007 ± 0.0008; Rule swap − Baseline +0.0011 ± 0.0009 (needed
> 0.0018): no win. Swapping does weaken the identity link compared with plain copies (BPSN +0.0049 ±
0.0013, 5/5 seeds), but these rows are 16% toxic against about 8% overall, so adding them makes identity
words look more toxic (Dup-all: BPSN −0.012, BNSP +0.009). The direction is the opposite of experiment 1,
the final score again barely moves.

**3. Per-group score shift** (`15`, no training). A comment that names group g by an identity word (the
text only, never the identity labels) gets logit − b_g; the 9 shifts are tuned on dev, test scored once.
Control: one shared shift for every identity mention.

| Model (test final) | Seeds | Before | Global shift | Per-group shift |
|---|---:|---:|---:|---:|
| DistilBERT LoRA r = 8, 1% | 5 | 0.8871 | +0.0005 ± 0.0002 | **+0.0016 ± 0.0003** (5/5) |
| DistilBERT LoRA r = 8, 10% | 3 | 0.9156 | **+0.0030** | +0.0030 |
| DistilBERT LoRA r = 8, 100% | 1 | 0.9306 | **+0.0033** | +0.0028 |
| DeBERTa LoRA r = 8, 100% | 3 | 0.9357 | **+0.0024** | +0.0017 |
| DeBERTa best recipe, 10% | 3 | 0.9325 | +0.0003 | +0.0003 |
| DeBERTa best recipe, 100% | 3 | 0.9417 | +0.0002 | +0.0002 |

At 1% the tuned shifts go in opposite directions (christian, muslim and mental illness up, the rest down)
and only the per-group shift helps. With ≥ 10% labels nearly every group is over-flagged, so one global
shift is enough; the 9 separate shifts add nothing (slight dev overfitting). The best recipe was trained
with identity weights, which already make this correction. Per-run shifts: `results/15_group_shift.csv`.

**4. Ensembles across the trade-off** (`16`). Rank average of two runs with different seeds, 5 ensembles
per pair. Test final: Base + Base 0.8890, Re-weight + Dup-all 0.8895, Paraphrase + LLM swap 0.8902. On dev
the LLM pair beats Base + Base by +0.0009 ± 0.0004 (needed > 0.0008), the non-LLM pair by +0.0006 ±
0.0007 (no win); the two pairs do not differ from each other (+0.0003), so this is not evidence for the LLM
data. Most of the ensemble gain comes from averaging itself (single baseline 0.8871 → two baselines 0.8890).

**Summary.** At 1% labels, LLM-generated text did not beat the simple control in either experiment:
paraphrases = copies = a weight of 2, LLM swaps = rule swaps. Adding identity comments only changes how many
harmless and toxic identity examples the model sees, which moves the bias between BPSN and BNSP without
reducing it. What helped is cheaper: a per-group score shift at 1%, a global shift on plain models at ≥ 10%,
and plain ensembling. Scope: DistilBERT, 1% of train, one generator (Qwen3.5-4B).
