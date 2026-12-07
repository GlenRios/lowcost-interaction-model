#!/usr/bin/env bash
# Level 4: train Qwen3-1.7B with all knowledge pairs + rewordings (levels 1-4) and evaluate.
# The teacher must be STOPPED (pkill llama-server). Run from experiments/:
#   nohup bash scripts/run_l4_train.sh > data/eval/l4_train.log 2>&1 &
cd "$(dirname "$0")/.."
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
echo "GPU memory in use at start: ${used} MiB"
if [ "$used" -gt 4000 ]; then
  echo "ERROR: GPU is busy (is llama-server still running?). Aborting."; exit 1
fi
B17=models/base/Qwen3-1.7B
AUG="data/eval/paraphrases_verified.jsonl data/eval/paraphrases_L4_verified.jsonl"
ERR="Error|error|Traceback|out of memory"

train() {  # name epochs
  python scripts/train_lora.py --base "$B17" --max-level 4 --augment $AUG --epochs "$2" \
    --n-samples 0 --out "adapters/ww2/knowledge/$1" 2>&1 \
    | grep -E "original pairs|examples:|trainable|epoch |Adapter saved|$ERR"
}
evalm() {  # name [adapter]
  if [ -n "${2:-}" ]; then
    python scripts/eval_adapter.py --base "$B17" --name "$1" --adapter "$2" \
      --paraphrases $AUG 2>&1 | grep -E "^===|^orig|^para|^general|^ww2|^  ¿|$ERR"
  else
    python scripts/eval_adapter.py --base "$B17" --name "$1" \
      --paraphrases $AUG 2>&1 | grep -E "^===|^orig|^para|^general|^ww2|^  ¿|$ERR"
  fi
}

for e in 3 5; do echo "##### TRAIN 1.7B level 4, aug e$e"; train "aug_1.7b_L4_e$e" "$e"; done
echo "##### EVAL 1.7B base (levels 1-3 and 4)";            evalm base17_ml
echo "##### EVAL 1.7B adapter level 3 (5 ep) -> L4 = unseen facts"; evalm aug17_L3_e5_ml adapters/ww2/knowledge/aug_1.7b_L3_e5
for e in 3 5; do echo "##### EVAL 1.7B level 4, aug e$e"; evalm "aug17_L4_e$e" "adapters/ww2/knowledge/aug_1.7b_L4_e$e"; done
echo "##### ALL DONE"
