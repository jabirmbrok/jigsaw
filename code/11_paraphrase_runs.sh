#!/usr/bin/env bash
# Paraphrase experiment, step 2: DistilBERT LoRA r = 8, 1 epoch, 1% subset, 4 runs per seed:
#   baseline | harmlessid (target rows weighted 2x) | dup (+ exact copies) | para (+ rewrites)
# All run names end in _px. A run whose score file exists is skipped, so the script can be
# restarted. The seed-0 baseline also scores originals vs rewrites (politeness check)
# -> results/paraphrase/.
# Run from the repo root, after code/10_paraphrase.py:
#   bash code/11_paraphrase_runs.sh            seeds 0-4
#   bash code/11_paraphrase_runs.sh 0          seed 0 only
set -euo pipefail
PY=${PY:-.venv/Scripts/python.exe}
AUG=results/augmentation/para_qwen35_4b_f0.01
SEEDS=${*:-0 1 2 3 4}
for f in "${AUG}_duplicate.csv" "${AUG}_paraphrase.csv"; do
  [ -f "$f" ] || { echo "missing $f: run code/10_paraphrase.py first"; exit 1; }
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
  extra=(); [ "$s" = 0 ] && extra=(--score_extra "${AUG}_paraphrase.csv")
  run "distilbert_lora_r8_f0.01_s${s}_px"                --seed "$s" "${extra[@]}"
  run "distilbert_lora_r8_f0.01_s${s}_harmlessid_px"     --seed "$s" --mitigate harmlessid
  run "distilbert_lora_r8_dup*_f0.01_s${s}_px"           --seed "$s" --augment "${AUG}_duplicate.csv" --aug_tag dup
  run "distilbert_lora_r8_para*_f0.01_s${s}_px"          --seed "$s" --augment "${AUG}_paraphrase.csv" --aug_tag para
done
echo "all done $(date +%H:%M:%S); next: python -I code/12_paraphrase_compare.py"
