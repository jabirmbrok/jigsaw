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
