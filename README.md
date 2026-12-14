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
| 🥇 1 | Ensemble of 3 saved runs (rank average, weights chosen on dev) | **0.937** | BPSN 0.915; no new training, ~1 min on the CPU |
| 2 | DeBERTa-v3-base + LoRA r = 8, 100% of train | 0.935 | best single model; AUC 0.971, BPSN 0.909, 5.1 h of training, 1 seed |
| 3 | DistilBERT + LoRA r = 8, 100% of train | 0.931 | AUC 0.968, BPSN 0.897, 29 min of training, 1 seed |
| 4 | DeBERTa-v3-base + LoRA r = 8, 10% of train | 0.925 | BPSN 0.905; 1 seed |
| 5 | DistilBERT full fine-tuning, 10% of train | 0.922 | mean of 3 seeds |
| 6 | DistilBERT + LoRA r = 8, 10% of train | 0.916 | mean of 3 seeds |
| – | TF-IDF + logistic regression + re-weighting, 100% of train | 0.898 | best classic model |
| – | Kaggle 1st place (ensemble) | 0.947 | our best is 0.010 below |

Least biased model: LoRA r = 8 on 10% + re-weighting (BPSN 0.928, the highest of all runs; final 0.917).

Key findings:
- **SQ1:** TF-IDF + LR gives a positive weight to 42 of 43 identity words and flags 32% of harmless template
  sentences with an identity word (0% with a neutral word such as "tall"). Re-weighting raises BPSN
  (LR 0.816 → 0.897, LoRA 0.880 → 0.928) but lowers BNSP, so the final score rises only a little. Masking
  identity words does not help: the bias moves to the mask word "person".
- **SQ2:** a frozen encoder is worse than TF-IDF + LR; LoRA r = 1 (18k extra parameters) gives the largest
  jump; full fine-tuning adds only +0.006 at 10% and overfits most with few labels.
- **SQ3:** LoRA on 1% of the labels (18k) nearly matches LR on all labels; more labels still help (0.931 with
  all). A 1.5B LLM without training scores 0.694; 8 examples in the prompt help (0.745 on eval5k), 32 do not.
- **Bigger backbone:** DeBERTa-v3-base (184M) is slightly worse than DistilBERT (66M) on 1% (0.884 vs 0.888)
  but better on 10% (0.925 vs 0.914) and 100% (0.935 vs 0.931), mostly through BPSN (0.905 vs 0.875 at 10%,
  0.909 vs 0.897 at 100%). A bigger model needs more data, and costs ~10× the training time at 100%.
- **Ensemble:** the dev-chosen blend adds +0.002 over the best single model, mostly through BPSN
  (0.909 → 0.915). It keeps a re-weighted (SQ1) LoRA model, which is weaker alone, as a small partner.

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
| 3 | `code/03_distilbert.py --model deberta --accum 2` | the same with DeBERTa-v3-base (184M) → `results/03_deberta.jsonl`; `--accum 2` splits each batch of 32 into two of 16 so it fits in 8 GB | ~16 min at 10%, 2–5 h at 100% |
| 4 | `code/04_llm_prompting.py` | zero-/few-shot Qwen scoring (`--rows eval5k` for the 5k subset, `--rows cf` for the templates) | 1 s–30 min |
| 5 | `code/05_identity_lr.py` | SQ1: LR weights of identity words, LR with masking / re-weighting | ~8 min |
| 6 | `code/06_counterfactual.py` | SQ1: template test for every run that scored the templates | ~10 s |
| 7 | `code/07_ensemble.py` | ensembles of saved runs: weights chosen on dev only (greedy selection), test scored once; rebuilds `results/07_ensemble.jsonl` each time, so rerun it after new runs | ~1 min (CPU) |
| – | `code/compare.py` | every saved run on the same rows (eval5k) | ~1 min |
| – | `code/make_paper_assets.py` | figures + tables for the report draft (`draft/`); run `compare.py` and step 6 first | ~1 min |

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
| DeBERTa-v3-base + LoRA r = 8 (seed 0) | 0.884 | 0.925 | **0.935** |
| Ensemble (step 7, see below) | | | **0.937** |
| Qwen2.5-1.5B zero-shot (0 labels) | | | 0.694 |
| Kaggle 1st place | | | 0.947 |

CV 10-fold × 5 on the 10% subset: LR 0.8625 ± 0.0119, NB 0.8029 ± 0.0128.
DistilBERT LoRA r = 8 on 100%: AUC 0.968, BPSN 0.897, train−test AUC gap 0.003, 29 min of training.
DeBERTa LoRA r = 8 on 100%: AUC 0.971, BPSN 0.909, train−test AUC gap 0.004, 5.1 h of training (the speed
fell 2.6× after the first 11 min; at the 10% run's speed it would take ~2 h).

### Ensemble (step 7)

Every choice is made on dev (Kaggle public test); test (private) is scored once. Pool: 13 runs scored on all of
dev and test (transformers trained on ≥ 10%, LR, NB). Greedy selection with replacement, 12 steps.

| Blend | Members (weight) | AUC | Subgroup | BPSN | BNSP | Final |
|---|---|---|---|---|---|---|
| Best single (DeBERTa LoRA r = 8, 100%) | – | 0.9714 | 0.892 | 0.909 | 0.968 | 0.9353 |
| Top 3 on dev, equal weights, rank average | DeBERTa 100%, DistilBERT LoRA 100%, DeBERTa 10% (1/3 each) | 0.9714 | 0.893 | 0.909 | 0.968 | 0.9354 |
| **Greedy, rank average** | DeBERTa 100% (0.8), DistilBERT LoRA 100% (0.1), LoRA 10% reweight s2 (0.1) | 0.9720 | 0.895 | 0.915 | 0.967 | **0.9372** |
| Greedy, power 3.5 (Kaggle 2nd-place blend) | DeBERTa 100% (0.71), DistilBERT LoRA 100% (0.14), LoRA 10% reweight s2 (0.14) | 0.9703 | 0.893 | **0.918** | 0.964 | 0.9364 |

Dev scores of the same blends: 0.9350 / 0.9381 / 0.9380 (best single 0.9370), so the gain is not a dev artefact.
Before DeBERTa 100% joined the pool, the best blend (greedy rank: DistilBERT LoRA 100%, DeBERTa 10% and two
re-weighted runs) scored 0.9336 on test.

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
