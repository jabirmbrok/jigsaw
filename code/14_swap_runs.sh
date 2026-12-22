#!/usr/bin/env bash
# Identity-swap experiment, step 2: DistilBERT LoRA r = 8, 1 epoch, 1% subset, 3 runs per seed:
#   dupall (+ copies of the 1,514 identity comments) | ruleswap (+ rule swaps) | llmswap (+ LLM swaps)
# The baseline is the paraphrase experiment's (distilbert_lora_r8_f0.01_s<seed>_px, same setup);
# it is run here too if missing. Run names end in _px; finished runs are skipped.
# Run from the repo root, after code/13_identity_swap.py:
#   bash code/14_swap_runs.sh            seeds 0-4
set -euo pipefail
PY=${PY:-.venv/Scripts/python.exe}
AUG=results/augmentation/swap_qwen35_4b_f0.01
SEEDS=${*:-0 1 2 3 4}
for f in dupall rule llm; do
  [ -f "${AUG}_${f}.csv" ] || { echo "missing ${AUG}_${f}.csv: run code/13_identity_swap.py first"; exit 1; }
done

run() {  # run <score-file glob> <args...>
  local pattern=$1; shift
  if compgen -G "results/scores/${pattern}.parquet" > /dev/null; then
    echo "skip ${pattern} (done)"; return
  fi
  echo "=== ${pattern}  $(date +%H:%M:%S)"
  "$PY" -I code/03_distilbert.py --fracs 0.01 --suffix _px "$@"
}

for s in $SEEDS; do
  run "distilbert_lora_r8_f0.01_s${s}_px"               --seed "$s"
  run "distilbert_lora_r8_dupall*_f0.01_s${s}_px"       --seed "$s" --augment "${AUG}_dupall.csv" --aug_tag dupall
  run "distilbert_lora_r8_ruleswap*_f0.01_s${s}_px"     --seed "$s" --augment "${AUG}_rule.csv" --aug_tag ruleswap
  run "distilbert_lora_r8_llmswap*_f0.01_s${s}_px"      --seed "$s" --augment "${AUG}_llm.csv" --aug_tag llmswap
done
echo "all done $(date +%H:%M:%S); next: python -I code/12_paraphrase_compare.py --exp swap"
