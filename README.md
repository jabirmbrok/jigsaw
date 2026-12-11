# Team 7 – Jigsaw Unintended Bias in Toxicity Classification

ML final project, NTUST CS5087701, Fall 2026.
Data: Kaggle 2019 competition (https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification), CC0.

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
| 3 | `code/03_distilbert.py` | DistilBERT with LoRA / full / head-only training | 1–5 min per run |
| 4 | `code/04_llm_prompting.py` | zero-/few-shot Qwen scoring (`--rows eval5k` for the 5k subset) | 2–30 min |
| – | `code/compare.py` | every saved run on the same rows | ~1 min |
| – | `code/make_paper_assets.py` | figures + tables for the report draft (`draft/`); run `compare.py` first | ~30 s |

Report draft: `draft/main.tex` (IEEE conference, IEEEtran). Build in `draft/` with
`pdflatex main`, `bibtex main`, `pdflatex main`, `pdflatex main` (or upload the folder to Overleaf).
| 2 | `code/02_baselines.py` | naive Bayes, kNN, logistic regression (guideline D) | ~20 min |
| 2 | `code/02_baselines.py --mode cv` | 10-fold × 5 repeats on the 10% subset (guideline A) | ~20 min |

## Shared rules (so all results can be compared)

- **Label:** toxic = `toxicity >= 0.5` (`target` was renamed to `toxicity`).
- **Sets:** `load("train")`, `load("dev")` = Kaggle public test, `load("test")` = Kaggle private test (the leaderboard set). Tune on dev only and report test.
- **Subsets:** `subset(train, 0.01 / 0.1 / 1.0)`. They are nested (1% ⊂ 10% ⊂ 100%), so learning curves use the same rows.
- **Folds:** `fold_r0 … fold_r4` (10 folds each). Identical texts always share a fold.
- **Metric:** `evaluate(df, scores)` returns overall AUC, AP, the three power means (p = −5), the final Kaggle score, and per-identity values. Formula and sources are in the docstring of `common.py`. Kaggle 1st place on the private test: **0.94734**.
- **Logging:** `log_result("<file>", record, scores=...)` appends to `results/<file>.jsonl`. Use your own file name per experiment.

## Results so far (test = Kaggle private test, final score)

| Model | 1% train | 10% train | 100% train |
|---|---|---|---|
| Naive Bayes (TF-IDF, α = 0.1) | 0.747 | 0.803 | 0.826 |
| kNN (TF-IDF → LSA 256, k = 1000) | 0.640 | 0.651 | 0.649 |
| Logistic regression (TF-IDF, C = 4) | 0.808 | 0.868 | 0.889 |
| DistilBERT + LoRA r = 8 (1 epoch) | 0.888 | 0.914 | – |
| Kaggle 1st place | | | 0.947 |

CV 10-fold × 5 on the 10% subset: LR 0.8625 ± 0.0119, NB 0.8029 ± 0.0128.

Zero-shot Qwen2.5-1.5B-Instruct (0 labels, score = logit(Yes) − logit(No), all 97,320 test comments, 31 min):
final 0.694, AUC 0.733. It answers "Yes" for 76% of comments (true toxic share 8%).

### DistilBERT: how much of the model must be trained? (test final, 1 epoch, 1 seed)

| Trained part | Trainable params | 1% train | 10% train | Train−test AUC gap (1% / 10%) |
|---|---|---|---|---|
| Head only (encoder frozen) | 591k | 0.798 | 0.815 | 0.003 / 0.004 |
| LoRA r = 1 + head | 610k | 0.862 | 0.909 | 0.003 / 0.003 |
| LoRA r = 4 + head | 665k | 0.885 | 0.913 | 0.006 / 0.004 |
| LoRA r = 8 + head | 739k | 0.888 | 0.914 | 0.008 / 0.005 |
| LoRA r = 16 + head | 886k | 0.892 | 0.916 | 0.011 / 0.006 |
| Full fine-tuning | 67.0M | 0.895 | 0.921 | 0.022 / 0.014 |

Training time at 10%: head 72 s, LoRA ~170 s, full 350 s.

### Slow models: shared 5k subset (`eval_rows()`, compare with `code/compare.py`)

Half of the 5k test rows mention one of the 9 identities, so numbers here are lower than on the full test and only compare with each other.

| Model | Labels used | Final (eval5k) | AUC |
|---|---|---|---|
| Qwen2.5-1.5B zero-shot, prompt v1 | 0 | 0.680 | 0.712 |
| Qwen2.5-1.5B zero-shot, prompt v2 | 0 | 0.709 | 0.734 |
| Qwen2.5-1.5B 8-shot, prompt v2 (3 draws) | 8 | 0.745 ± 0.005 | 0.775 ± 0.005 |
| Naive Bayes | 18k | 0.778 | 0.786 |
| DistilBERT + LoRA r = 8 | 18k | 0.870 | 0.903 |
| Logistic regression | 1.8M | 0.881 | 0.922 |
| DistilBERT + LoRA r = 8 | 180k | 0.904 | 0.936 |
